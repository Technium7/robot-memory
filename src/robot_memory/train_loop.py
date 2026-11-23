"""Train a frozen-feature KV compressor with the action-DTW contrastive loss."""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from robot_memory.compressors import compressor_input
from robot_memory.contrastive import action_contrastive_loss, single_positive_infonce_loss
from robot_memory.dtw import dtw_between, pairwise_dtw


@dataclass
class Window:
    episode_id: str
    timestep: int
    feature_row: int


@dataclass
class SplitTensors:
    """Pooled features and the future action chunk that starts at the same row."""

    features: Tensor  # (n, layers, dim) float32
    actions: Tensor  # (n, horizon, action_dim) float32
    episode_ids: list[str]
    timesteps: list[int]
    tasks: list[str] | None = None


@dataclass
class TrainConfig:
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 100
    early_stopping_patience: int = 15
    embedding_dim: int = 64
    seed: int = 42
    tau_a: float = 1.0
    tau_z: float = 0.1
    min_timestep_gap: int = 16
    device: str = "cpu"
    distance_fn: object | None = None
    transform_module: nn.Module | None = None
    lambda_transform: float = 1.0
    action_mean: Tensor | None = None
    action_std: Tensor | None = None
    sweep_epochs: int = 5
    tau_z_grid: tuple[float, ...] = (0.05, 0.1, 0.2, 0.5)
    loss_name: str = "soft"
    cross_episode: bool = False
    balance_tasks: bool = False
    hierarchical_batches: bool = False
    tasks_per_batch: int = 4
    windows_per_task: int = 16
    same_task_loss: bool = False
    per_task_validation: bool = False
    validation_queries: int = 32
    validation_references: int = 128
    correction_mode: str | None = None
    center_embeddings: bool = False
    ema_centered: bool = False
    ema_momentum: float = 0.99
    # Select the checkpoint by the mean validation score of the last N epochs (1 = the epoch alone).
    selection_window: int = 1
    # Never stop early before this many epochs.
    min_epochs: int = 0
    # When set, the full training state is written here after every epoch.
    resume_state_path: str | None = None
    # Continue from ``resume_state_path`` when that file exists.
    resume: bool = False


def _save_resume_state(path: str, state: dict) -> None:
    """Write the resume file atomically, so a kill mid-write keeps the previous epoch."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, target)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_batches(
    episode_ids: list[str],
    timesteps: list[int],
    batch_size: int,
    rng: np.random.Generator,
    min_timestep_gap: int,
) -> list[list[int]]:
    """Shuffle windows into batches that are not adjacent slices of one trajectory."""
    order = list(range(len(episode_ids)))
    rng.shuffle(order)
    deferred: list[int] = []
    batches: list[list[int]] = []
    current: list[int] = []

    def conflicts(batch: list[int], index: int) -> bool:
        for other in batch:
            if episode_ids[other] != episode_ids[index]:
                continue
            if abs(int(timesteps[other]) - int(timesteps[index])) < min_timestep_gap:
                return True
        return False

    pool = order
    spins = 0
    while pool or deferred:
        if not pool:
            if len(current) >= 2:
                batches.append(current)
            current = []
            pool = deferred
            deferred = []
            rng.shuffle(pool)
            spins += 1
            if spins > 8:
                break
            continue
        index = pool.pop()
        if conflicts(current, index):
            deferred.append(index)
            continue
        current.append(index)
        if len(current) == batch_size:
            batches.append(current)
            current = []
    if len(current) >= 2:
        batches.append(current)
    return batches


def make_task_balanced_batches(
    episode_ids: list[str],
    timesteps: list[int],
    tasks: list[str],
    batch_size: int,
    rng: np.random.Generator,
    min_timestep_gap: int,
) -> list[list[int]]:
    """Each batch draws the same number of windows from every task.

    Longer demonstrations are subsampled down to the shortest task for this
    epoch, so a task does not contribute more gradient steps only because it
    produced more action windows. The draw is redone every epoch.
    """
    if len(tasks) != len(episode_ids):
        raise ValueError("task labels and windows have different lengths")
    names = sorted(set(tasks))
    if len(names) < 2:
        return make_batches(episode_ids, timesteps, batch_size, rng, min_timestep_gap)
    per_task = batch_size // len(names)
    if per_task < 1:
        raise ValueError(f"batch size {batch_size} is smaller than the task count {len(names)}")
    groups: dict[str, list[int]] = {name: [] for name in names}
    for index, task in enumerate(tasks):
        groups[task].append(index)
    quota = min(len(groups[name]) for name in names)
    n_batches = quota // per_task
    if n_batches < 1:
        raise ValueError(f"shortest task has {quota} windows, which is below {per_task} per batch")
    pools: dict[str, list[int]] = {}
    for name in names:
        order = groups[name][:]
        rng.shuffle(order)
        pools[name] = order[: n_batches * per_task]
    batches: list[list[int]] = []
    for batch_index in range(n_batches):
        batch: list[int] = []
        for name in names:
            start = batch_index * per_task
            placed = []
            for offset in range(per_task):
                slot = start + offset
                index = pools[name][slot]
                if _window_conflicts(batch + placed, index, episode_ids, timesteps, min_timestep_gap):
                    replacement_at = _replacement_index(
                        pools[name],
                        start + per_task,
                        batch + placed,
                        episode_ids,
                        timesteps,
                        min_timestep_gap,
                    )
                    if replacement_at is None:
                        continue
                    pools[name][slot], pools[name][replacement_at] = pools[name][replacement_at], pools[name][slot]
                    index = pools[name][slot]
                placed.append(index)
            batch.extend(placed)
        if len(batch) >= 2:
            batches.append(batch)
    if not batches:
        raise ValueError("task-balanced sampling produced no batches")
    return batches


def make_hierarchical_task_batches(
    episode_ids: list[str],
    timesteps: list[int],
    tasks: list[str],
    rng: np.random.Generator,
    min_timestep_gap: int,
    *,
    tasks_per_batch: int = 4,
    windows_per_task: int = 16,
    rotation: int = 0,
) -> list[list[int]]:
    """Draw a few tasks per batch, with several windows from each.

    A batch of 64 is 4 tasks and 16 windows each. Windows from one task prefer
    different episodes and keep the timestep gap. Task groups rotate so every
    task is drawn the same number of times in the epoch. ``rotation`` shifts
    that grouping across epochs.
    """
    if tasks_per_batch < 1 or windows_per_task < 2:
        raise ValueError("a hierarchical batch needs at least one task and two windows per task")
    if len(tasks) != len(episode_ids) or len(tasks) != len(timesteps):
        raise ValueError("task labels, episode ids, and timesteps have different lengths")
    groups: dict[str, list[int]] = {}
    for index, task in enumerate(tasks):
        groups.setdefault(str(task), []).append(index)
    names = sorted(groups)
    if len(names) < tasks_per_batch:
        raise ValueError(
            f"hierarchical sampling needs at least {tasks_per_batch} tasks, found {len(names)}"
        )
    usable = min(len(groups[name]) // windows_per_task for name in names)
    draws = usable
    while draws > 0 and (len(names) * draws) % tasks_per_batch != 0:
        draws -= 1
    if draws < 1:
        raise ValueError(
            f"shortest task cannot fill {windows_per_task} windows often enough for equal exposure"
        )
    pools: dict[str, list[int]] = {}
    for name in names:
        order = groups[name][:]
        rng.shuffle(order)
        pools[name] = order
    order = names[:]
    rng.shuffle(order)
    shift = int(rotation) % len(order)
    order = order[shift:] + order[:shift]
    sequence = order * draws

    def take(name: str, count: int, batch: list[int]) -> list[int] | None:
        pool = pools[name]
        selected: list[int] = []
        deferred: list[int] = []
        used_episodes: set[str] = set()
        while pool and len(selected) < count:
            index = pool.pop()
            episode = episode_ids[index]
            if episode in used_episodes or _window_conflicts(
                batch + selected, index, episode_ids, timesteps, min_timestep_gap
            ):
                deferred.append(index)
                continue
            selected.append(index)
            used_episodes.add(episode)
        still: list[int] = []
        for index in deferred:
            if len(selected) >= count:
                still.append(index)
                continue
            if _window_conflicts(batch + selected, index, episode_ids, timesteps, min_timestep_gap):
                still.append(index)
                continue
            selected.append(index)
        pools[name] = still + pool
        if len(selected) < count:
            return None
        return selected

    batches: list[list[int]] = []
    for start in range(0, len(sequence), tasks_per_batch):
        chosen = sequence[start : start + tasks_per_batch]
        batch: list[int] = []
        picked: dict[str, list[int]] = {}
        for name in chosen:
            windows = take(name, windows_per_task, batch)
            if windows is None:
                raise ValueError(f"{name} could not supply {windows_per_task} separated windows")
            picked[name] = windows
            batch.extend(windows)
        batches.append(batch)
    if not batches:
        raise ValueError("hierarchical sampling produced no batches")
    return batches


def _window_conflicts(
    batch: list[int],
    index: int,
    episode_ids: list[str],
    timesteps: list[int],
    min_timestep_gap: int,
) -> bool:
    for other in batch:
        if episode_ids[other] != episode_ids[index]:
            continue
        if abs(int(timesteps[other]) - int(timesteps[index])) < min_timestep_gap:
            return True
    return False


def _replacement_index(
    pool: list[int],
    start: int,
    batch: list[int],
    episode_ids: list[str],
    timesteps: list[int],
    min_timestep_gap: int,
) -> int | None:
    for cursor in range(start, len(pool)):
        if not _window_conflicts(batch, pool[cursor], episode_ids, timesteps, min_timestep_gap):
            return cursor
    return None


def _correction_mask(indexes: list[int], split: SplitTensors, count: int, device: str) -> Tensor:
    """Same-task, off-diagonal pairs. Without task labels, every off-diagonal pair."""
    eye = torch.eye(count, dtype=torch.bool, device=device)
    if not split.tasks:
        return ~eye
    tasks = [split.tasks[index] for index in indexes]
    same = torch.tensor(
        [[left == right for right in tasks] for left in tasks],
        dtype=torch.bool,
        device=device,
    )
    return same & ~eye


def _move_batch(split: SplitTensors, indexes: list[int], encoder: str, device: str) -> tuple[Tensor, Tensor]:
    rows = torch.tensor(indexes, dtype=torch.long)
    features = compressor_input(split.features[rows], encoder).to(device)
    actions = split.actions[rows].to(device)
    return features, actions


def evaluate_retrieval(embeddings: Tensor, actions: Tensor, episode_ids: list[str], precomputed_dtw: Tensor) -> dict[str, float]:
    """Nearest-neighbor retrieval inside a split, excluding the same episode."""
    cosine = embeddings @ embeddings.transpose(0, 1)
    ids = np.asarray(episode_ids)
    same_np = ids[:, None] == ids[None, :]
    same = torch.tensor(same_np, device=embeddings.device)
    similarity = cosine.masked_fill(same, float("-inf"))
    retrieved = similarity.argmax(dim=-1)
    dtw = precomputed_dtw.masked_fill(same, float("inf"))
    truth = dtw.argmin(dim=-1)
    index = torch.arange(embeddings.shape[0])
    mean_dtw = float(precomputed_dtw[index, retrieved].mean().item())
    recall_at_1 = float((retrieved == truth).float().mean().item())
    top5 = similarity.topk(min(5, max(similarity.shape[1], 1)), dim=-1).indices
    recall_at_5 = float((top5 == truth[:, None]).any(dim=-1).float().mean().item())
    off = ~torch.eye(embeddings.shape[0], dtype=torch.bool, device=embeddings.device)
    return {
        "val_mean_dtw": mean_dtw,
        "val_recall_at_1": recall_at_1,
        "val_recall_at_5": recall_at_5,
        "offdiag_cosine_mean": float(cosine[off].mean().item()) if bool(off.any()) else 0.0,
    }


def split_query_reference(
    indexes: list[int],
    episode_ids: list[str],
    timesteps: list[int],
    max_queries: int,
    max_references: int,
) -> tuple[list[int], list[int]]:
    """Deterministic disjoint-episode query and reference rows, each list capped."""
    if max_queries < 1 or max_references < 1:
        raise ValueError("validation caps must be positive")
    ordered = sorted(indexes, key=lambda index: (str(episode_ids[index]), int(timesteps[index]), index))
    by_episode: dict[str, list[int]] = {}
    for index in ordered:
        by_episode.setdefault(str(episode_ids[index]), []).append(index)
    episodes = list(by_episode)
    if len(episodes) < 2:
        return [], []
    n_query_episodes = max(1, len(episodes) // 5)
    if n_query_episodes >= len(episodes):
        n_query_episodes = len(episodes) - 1
    query_episodes = episodes[-n_query_episodes:]
    reference_episodes = episodes[:-n_query_episodes]
    queries = [index for episode in query_episodes for index in by_episode[episode]][:max_queries]
    references = [index for episode in reference_episodes for index in by_episode[episode]][:max_references]
    return queries, references


def evaluate_retrieval_per_task(
    embeddings: Tensor,
    actions: Tensor,
    episode_ids: list[str],
    timesteps: list[int],
    tasks: list[str],
    *,
    max_queries: int = 32,
    max_references: int = 128,
) -> dict[str, float | dict]:
    """Macro-average retrieval DTW without a cross-task pairwise matrix.

    Each task uses a capped query set and a disjoint capped reference set.
    DTW runs only for that task's retrieved pairs and its capped oracle
    candidates. Checkpoint selection reads the macro ``val_mean_dtw``.
    """
    from robot_memory.dtw import dtw_between, paired_dtw

    if not (len(tasks) == len(episode_ids) == len(timesteps) == embeddings.shape[0] == actions.shape[0]):
        raise ValueError("validation rows are not aligned")
    per_task: dict[str, dict[str, float]] = {}
    cosine_means: list[float] = []
    for task in sorted(set(tasks)):
        indexes = [index for index, name in enumerate(tasks) if name == task]
        queries, references = split_query_reference(
            indexes, episode_ids, timesteps, max_queries, max_references
        )
        if len(queries) < 1 or len(references) < 1:
            continue
        query_episodes = {episode_ids[index] for index in queries}
        reference_episodes = {episode_ids[index] for index in references}
        if query_episodes & reference_episodes:
            raise AssertionError(f"{task} validation queries and references share an episode")
        query_index = torch.tensor(queries, dtype=torch.long)
        reference_index = torch.tensor(references, dtype=torch.long)
        query_emb = embeddings.index_select(0, query_index).float().cpu()
        reference_emb = embeddings.index_select(0, reference_index).float().cpu()
        similarity = query_emb @ reference_emb.transpose(0, 1)
        cosine_means.append(float(similarity.mean().item()))
        retrieved = similarity.argmax(dim=-1)
        query_actions = actions.index_select(0, query_index).float().cpu()
        reference_actions = actions.index_select(0, reference_index).float().cpu()
        retrieved_actions = reference_actions.index_select(0, retrieved)
        retrieved_dtw = paired_dtw(query_actions, retrieved_actions)
        oracle = dtw_between(query_actions, reference_actions)
        truth = oracle.argmin(dim=-1)
        top_k = min(5, reference_actions.shape[0])
        top = similarity.topk(top_k, dim=-1).indices
        per_task[task] = {
            "val_mean_dtw": float(retrieved_dtw.mean().item()),
            "val_recall_at_1": float((retrieved == truth).float().mean().item()),
            "val_recall_at_5": float((top == truth[:, None]).any(dim=-1).float().mean().item()),
            "n_queries": float(query_actions.shape[0]),
            "n_references": float(reference_actions.shape[0]),
        }
    if not per_task:
        raise ValueError("per-task validation produced no task with disjoint query and reference episodes")
    names = sorted(per_task)
    return {
        "val_mean_dtw": float(sum(per_task[name]["val_mean_dtw"] for name in names) / len(names)),
        "val_recall_at_1": float(sum(per_task[name]["val_recall_at_1"] for name in names) / len(names)),
        "val_recall_at_5": float(sum(per_task[name]["val_recall_at_5"] for name in names) / len(names)),
        "offdiag_cosine_mean": float(sum(cosine_means) / len(cosine_means)),
        "per_task": per_task,
    }


def train_compressor(
    module: nn.Module,
    encoder: str,
    train: SplitTensors,
    val: SplitTensors,
    config: TrainConfig,
) -> dict:
    """Train ``module`` on ``train`` and keep the weights with the best validation DTW.

    The compressor is optimized. When ``config.transform_module`` is set, that
    network is optimized too and the checkpoint is chosen by retrieval DTW
    after its predicted scale and rotation. Validation never reads a test split.
    """
    if train.features.shape[0] < 2 or val.features.shape[0] < 2:
        raise ValueError("train and val each need at least two windows")
    if config.center_embeddings and config.ema_centered:
        raise ValueError("center_embeddings and ema_centered are separate training modes")
    set_seed(config.seed)
    device = config.device
    module.to(device)
    module.train()
    parameters = list(module.parameters())
    if config.transform_module is not None:
        config.transform_module.to(device)
        config.transform_module.train()
        parameters.extend(config.transform_module.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate, weight_decay=config.weight_decay)
    trainable = [parameter for parameter in parameters if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("compressor has no trainable parameters")
    use_per_task = bool(config.per_task_validation or config.hierarchical_batches) and bool(val.tasks)
    if use_per_task:
        val_dtw = None
    else:
        val_dtw = pairwise_dtw(val.actions.to(device))
    ema = None
    if config.ema_centered:
        from robot_memory.embedding_geometry import EmaEmbeddingCenter

        ema = EmaEmbeddingCenter(
            _initialize_ema_mean(module, encoder, train, device),
            momentum=config.ema_momentum,
        )
    best_score = math.inf
    best_state = {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}
    best_transform = _transform_state(config.transform_module)
    best_ema_mean = None if ema is None else ema.mean.detach().cpu().clone()
    best_epoch = -1
    patience = 0
    history: list[dict] = []
    rng = np.random.default_rng(config.seed)
    start_epoch = 0
    if config.resume and config.resume_state_path and Path(config.resume_state_path).exists():
        state = torch.load(config.resume_state_path, map_location="cpu", weights_only=False)
        for key in ("tau_a", "tau_z", "seed"):
            if not math.isclose(float(state[key]), float(getattr(config, key)), rel_tol=1e-6):
                raise ValueError(f"{config.resume_state_path} has {key}={state[key]}, this run has {getattr(config, key)}")
        module.load_state_dict(state["module"])
        optimizer.load_state_dict(state["optimizer"])
        if config.transform_module is not None and state.get("transform") is not None:
            config.transform_module.load_state_dict(state["transform"])
        if ema is not None:
            if state.get("ema_mean") is None:
                raise ValueError(f"{config.resume_state_path} has no EMA mean, but this run is EMA-centered")
            ema.mean.copy_(state["ema_mean"].to(ema.mean.device))
        best_score = float(state["best_score"])
        best_state = state["best_state"]
        best_transform = state.get("best_transform")
        best_ema_mean = state.get("best_ema_mean")
        best_epoch = int(state["best_epoch"])
        history = list(state["history"])
        rng.bit_generator.state = state["numpy_rng"]
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if torch.cuda.is_available() and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        start_epoch = int(state["epoch"]) + 1
        # A run that stopped early gets a fresh patience window, so resuming extends it.
        patience = 0 if state.get("stopped_early") else int(state["patience"])
        print(
            f"resumed from {config.resume_state_path}: next epoch {start_epoch}, best epoch {best_epoch} "
            f"(val {best_score:.4f}), patience {patience}/{config.early_stopping_patience}",
            flush=True,
        )

    for epoch in range(start_epoch, config.max_epochs):
        module.train()
        if config.transform_module is not None:
            config.transform_module.train()
        if config.hierarchical_batches:
            if not train.tasks:
                raise ValueError("hierarchical sampling requires a task label on every window")
            batches = make_hierarchical_task_batches(
                train.episode_ids,
                train.timesteps,
                list(train.tasks),
                rng,
                config.min_timestep_gap,
                tasks_per_batch=config.tasks_per_batch,
                windows_per_task=config.windows_per_task,
                rotation=epoch,
            )
        elif config.balance_tasks:
            if not train.tasks:
                raise ValueError("task-balanced sampling requires a task label on every window")
            batches = make_task_balanced_batches(
                train.episode_ids,
                train.timesteps,
                list(train.tasks),
                config.batch_size,
                rng,
                config.min_timestep_gap,
            )
        else:
            batches = make_batches(
                train.episode_ids, train.timesteps, config.batch_size, rng, config.min_timestep_gap
            )
        losses = []
        transform_losses = []
        grad_norms = []
        embed_norms = []
        cosines = []
        for indexes in batches:
            features, actions = _move_batch(train, indexes, encoder, device)
            raw_embeddings = module(features)
            embeddings = raw_embeddings
            if ema is not None:
                embeddings = ema.center(raw_embeddings)
            elif config.center_embeddings:
                from robot_memory.embedding_geometry import batch_center

                embeddings = batch_center(embeddings)
            distances, scale_star, theta_star = _unpack_distance(config.distance_fn, actions)
            if config.loss_name == "infonce":
                loss, _distances = single_positive_infonce_loss(
                    embeddings, actions, tau_z=config.tau_z, distances=distances
                )
            elif config.loss_name == "soft":
                batch_episodes = [train.episode_ids[index] for index in indexes] if config.cross_episode else None
                batch_tasks = None
                if (config.same_task_loss or config.hierarchical_batches) and train.tasks:
                    batch_tasks = [train.tasks[index] for index in indexes]
                try:
                    loss, _distances = action_contrastive_loss(
                        embeddings,
                        actions,
                        tau_z=config.tau_z,
                        tau_a=config.tau_a,
                        distances=distances,
                        episode_ids=batch_episodes,
                        task_ids=batch_tasks,
                    )
                except ValueError as exc:
                    message = str(exc)
                    if "no cross-episode pairs" not in message and "no same-task pairs" not in message:
                        raise
                    continue
            else:
                raise ValueError(f"loss_name must be 'soft' or 'infonce', got {config.loss_name!r}")
            transform_value = None
            if config.correction_mode:
                from robot_memory.command_correction import best_command_correction, correction_regression_loss

                if config.action_mean is None or config.action_std is None:
                    raise ValueError("command correction needs the action mean and std")
                raw_actions = actions * config.action_std.to(actions.device) + config.action_mean.to(actions.device)
                target_c, target_theta, target_scale = best_command_correction(
                    raw_actions.detach(),
                    with_scale=config.correction_mode == "similarity",
                )
                predicted_c, predicted_theta, predicted_scale = config.transform_module(
                    embeddings[:, None, :].expand(-1, embeddings.shape[0], -1),
                    embeddings[None, :, :].expand(embeddings.shape[0], -1, -1),
                )
                mask = _correction_mask(indexes, train, embeddings.shape[0], embeddings.device)
                if bool(mask.any()):
                    transform_value = correction_regression_loss(
                        predicted_c,
                        predicted_theta,
                        predicted_scale,
                        target_c,
                        target_theta,
                        target_scale,
                        mask,
                    )
                    loss = loss + config.lambda_transform * transform_value
            elif config.transform_module is not None:
                from robot_memory.action_invariant import transformation_loss

                predicted_scale, predicted_theta = config.transform_module(
                    embeddings[:, None, :].expand(-1, embeddings.shape[0], -1),
                    embeddings[None, :, :].expand(embeddings.shape[0], -1, -1),
                )
                transform_value = transformation_loss(predicted_scale, predicted_theta, scale_star, theta_star)
                loss = loss + config.lambda_transform * transform_value
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, max_norm=float("inf"))
            optimizer.step()
            if ema is not None and _optimizer_step_succeeded(loss, trainable):
                ema.update(raw_embeddings)
            losses.append(float(loss.item()))
            if transform_value is not None:
                transform_losses.append(float(transform_value.detach().item()))
            grad_norms.append(float(grad_norm))
            embed_norms.append(float(embeddings.detach().norm(dim=-1).mean().item()))
            with torch.no_grad():
                sim = embeddings @ embeddings.transpose(0, 1)
                eye = torch.eye(sim.shape[0], dtype=torch.bool, device=sim.device)
                cosines.append(float(sim[~eye].mean().item()))
        module.eval()
        with torch.no_grad():
            if use_per_task and ema is None and not config.center_embeddings:
                val_embeddings = _embed_split(module, encoder, val, device)
            else:
                val_embeddings = module(compressor_input(val.features.to(device), encoder))
            if ema is not None:
                val_embeddings = ema.center(val_embeddings)
            elif config.center_embeddings:
                from robot_memory.embedding_geometry import apply_mean_center

                train_mean = _split_embedding_mean(module, encoder, train, device)
                val_embeddings = apply_mean_center(val_embeddings, train_mean)
            if use_per_task:
                if not val.tasks:
                    raise ValueError("per-task validation requires a task label on every window")
                metrics = evaluate_retrieval_per_task(
                    val_embeddings.cpu(),
                    val.actions.cpu(),
                    val.episode_ids,
                    val.timesteps,
                    list(val.tasks),
                    max_queries=config.validation_queries,
                    max_references=config.validation_references,
                )
            else:
                metrics = evaluate_retrieval(val_embeddings, val.actions.to(device), val.episode_ids, val_dtw)
            if config.transform_module is not None and not config.correction_mode:
                metrics["val_transformed_dtw"] = _transformed_val_dtw(
                    val_embeddings, val.actions.to(device), val.episode_ids, config
                )
        row = {
            "epoch": epoch,
            "loss": float(np.mean(losses)) if losses else None,
            "transform_loss": float(np.mean(transform_losses)) if transform_losses else None,
            "grad_norm": float(np.mean(grad_norms)) if grad_norms else None,
            "embedding_norm": float(np.mean(embed_norms)) if embed_norms else None,
            "batch_offdiag_cosine": float(np.mean(cosines)) if cosines else None,
            **metrics,
        }
        weights = module.layer_weights() if hasattr(module, "layer_weights") else None
        if weights is not None:
            row["layer_weights"] = [float(value) for value in weights.detach().cpu().tolist()]
        if ema is not None:
            row["ema_mean"] = [float(value) for value in ema.mean.detach().cpu().tolist()]
            row["ema_mean_norm"] = float(ema.mean.detach().norm().item())
        history.append(row)
        ema_note = "" if ema is None else f" ema_norm {row['ema_mean_norm']:.3f}"
        print(
            f"epoch {epoch} loss {row['loss']:.4f} val_dtw {row['val_mean_dtw']:.4f} "
            f"offdiag_cosine {row['offdiag_cosine_mean']:.3f}{ema_note}",
            flush=True,
        )
        window = history[-max(1, int(config.selection_window)):]
        score = float(np.mean([r.get("val_transformed_dtw", r["val_mean_dtw"]) for r in window]))
        history[-1]["selection_score"] = score
        stop = False
        if score + 1e-6 < best_score:
            best_score = score
            best_epoch = epoch
            patience = 0
            best_state = {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}
            best_transform = _transform_state(config.transform_module)
            if ema is not None:
                best_ema_mean = ema.mean.detach().cpu().clone()
        else:
            patience += 1
            stop = patience >= config.early_stopping_patience and epoch + 1 >= config.min_epochs
        if config.resume_state_path:
            _save_resume_state(
                config.resume_state_path,
                {
                    "epoch": epoch,
                    "stopped_early": stop,
                    "module": {key: value.detach().cpu().clone() for key, value in module.state_dict().items()},
                    "optimizer": optimizer.state_dict(),
                    "transform": _transform_state(config.transform_module),
                    "ema_mean": None if ema is None else ema.mean.detach().cpu().clone(),
                    "best_score": best_score,
                    "best_state": best_state,
                    "best_transform": best_transform,
                    "best_ema_mean": best_ema_mean,
                    "best_epoch": best_epoch,
                    "patience": patience,
                    "history": history,
                    "numpy_rng": rng.bit_generator.state,
                    "python_rng": random.getstate(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "tau_a": config.tau_a,
                    "tau_z": config.tau_z,
                    "seed": config.seed,
                },
            )
        if stop:
            break

    module.load_state_dict(best_state)
    module.to(device)
    module.eval()
    if best_transform is not None and config.transform_module is not None:
        config.transform_module.load_state_dict(best_transform)
        config.transform_module.to(device)
        config.transform_module.eval()
    if ema is not None and best_ema_mean is not None:
        ema.mean.copy_(best_ema_mean)
    center_mean = None
    if config.center_embeddings:
        center_mean = [float(value) for value in _split_embedding_mean(module, encoder, train, device).cpu().tolist()]
    ema_mean = None if best_ema_mean is None else [float(value) for value in best_ema_mean.tolist()]
    return {
        "best_epoch": best_epoch,
        "best_val_mean_dtw": best_score,
        "history": history,
        "state_dict": best_state,
        "transform_state_dict": best_transform,
        "tau_a": config.tau_a,
        "tau_z": config.tau_z,
        "seed": config.seed,
        "center_mean": center_mean,
        "ema_centered": bool(config.ema_centered),
        "ema_momentum": float(config.ema_momentum) if config.ema_centered else None,
        "ema_mean": ema_mean,
    }


@torch.no_grad()
def _embed_split(module: nn.Module, encoder: str, split: SplitTensors, device: str, batch_size: int = 256) -> Tensor:
    """Embed a split in small batches and return CPU embeddings."""
    module.eval()
    features = compressor_input(split.features, encoder)
    rows = []
    for start in range(0, features.shape[0], batch_size):
        rows.append(module(features[start : start + batch_size].to(device)).detach().cpu())
    if not rows:
        raise ValueError("validation split has no windows")
    return torch.cat(rows, dim=0)


@torch.no_grad()
def _split_embedding_mean(module: nn.Module, encoder: str, split: SplitTensors, device: str) -> Tensor:
    """Mean of the normalized embeddings on one split. Used to center val and retrieval."""
    module.eval()
    features = compressor_input(split.features, encoder)
    total = None
    seen = 0
    for start in range(0, features.shape[0], 256):
        batch = module(features[start : start + 256].to(device))
        unit = torch.nn.functional.normalize(batch.float(), dim=-1)
        summed = unit.sum(dim=0).cpu()
        total = summed if total is None else total + summed
        seen += int(unit.shape[0])
    if seen < 1:
        raise ValueError("centering mean needs at least one embedding")
    return total / seen


def representative_train_indexes(split: SplitTensors) -> list[int]:
    """Deterministic init sample. Multi-task runs take the same count from each task.

    Windows are ordered by episode id and timestep. Each task then contributes
    evenly spaced rows, limited by the shortest task, so the sample is balanced
    and does not depend on the training shuffle.
    """
    count = len(split.episode_ids)
    if count < 1:
        raise ValueError("EMA initialization needs at least one training window")
    if split.tasks is None:
        groups = {"": list(range(count))}
    else:
        if len(split.tasks) != count:
            raise ValueError("task labels and windows have different lengths")
        groups = {}
        for index, task in enumerate(split.tasks):
            groups.setdefault(str(task), []).append(index)
    ordered = {
        name: sorted(
            indexes,
            key=lambda index: (split.episode_ids[index], int(split.timesteps[index]), index),
        )
        for name, indexes in groups.items()
    }
    quota = min(len(indexes) for indexes in ordered.values())
    if quota < 1:
        raise ValueError("EMA initialization needs at least one window per task")
    chosen: list[int] = []
    for name in sorted(ordered):
        chosen.extend(_evenly_spaced(ordered[name], quota))
    return chosen


def _evenly_spaced(indexes: list[int], quota: int) -> list[int]:
    count = len(indexes)
    if quota == count:
        return list(indexes)
    if quota < 1 or quota > count:
        raise ValueError(f"quota must be in 1..{count}, got {quota}")
    return [indexes[int(index * count / quota)] for index in range(quota)]


@torch.no_grad()
def _initialize_ema_mean(module: nn.Module, encoder: str, split: SplitTensors, device: str) -> Tensor:
    """Mean of normalized embeddings on the deterministic training sample."""
    module.eval()
    indexes = representative_train_indexes(split)
    features = compressor_input(split.features, encoder)
    total = None
    seen = 0
    for start in range(0, len(indexes), 256):
        rows = torch.tensor(indexes[start : start + 256], dtype=torch.long)
        batch = module(features[rows].to(device))
        unit = torch.nn.functional.normalize(batch.float(), dim=-1, eps=1e-6)
        summed = unit.sum(dim=0).detach().cpu()
        total = summed if total is None else total + summed
        seen += int(unit.shape[0])
    if seen < 1 or total is None:
        raise ValueError("EMA initialization needs at least one embedding")
    return total / seen


def _optimizer_step_succeeded(loss: Tensor, parameters: list[nn.Parameter]) -> bool:
    if not bool(torch.isfinite(loss.detach())):
        return False
    return all(bool(torch.isfinite(parameter.detach()).all()) for parameter in parameters)


def _transform_state(module: nn.Module | None) -> dict | None:
    if module is None:
        return None
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def _unpack_distance(distance_fn, actions: Tensor) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    if distance_fn is None:
        return None, None, None
    produced = distance_fn(actions)
    if isinstance(produced, tuple):
        distances, scale, theta = produced
        return distances, scale, theta
    return produced, None, None


def _transformed_val_dtw(embeddings: Tensor, actions: Tensor, episode_ids: list[str], config: TrainConfig) -> float:
    """DTW after applying the predicted scale and rotation to the retrieved chunk."""
    from robot_memory.action_invariant import apply_normalized_transform
    from robot_memory.dtw import paired_dtw

    cosine = embeddings @ embeddings.transpose(0, 1)
    ids = np.asarray(episode_ids)
    same = torch.tensor(ids[:, None] == ids[None, :], device=embeddings.device)
    retrieved = cosine.masked_fill(same, float("-inf")).argmax(dim=-1)
    scale, theta = config.transform_module(embeddings, embeddings[retrieved])
    neighbor = apply_normalized_transform(
        actions[retrieved],
        scale,
        theta,
        config.action_mean.to(actions.device),
        config.action_std.to(actions.device),
    )
    return float(paired_dtw(actions, neighbor).mean().item())


def within_task_median_dtw(
    actions: Tensor,
    tasks: list[str],
    sample_per_task: int,
    seed: int,
) -> tuple[float, dict[str, float]]:
    """Median of per-task median DTWs. Cross-task pairs are not included."""
    if len(tasks) != actions.shape[0]:
        raise ValueError("task labels and action rows have different lengths")
    per_task: dict[str, float] = {}
    for task in sorted(set(tasks)):
        indexes = [index for index, name in enumerate(tasks) if name == task]
        if len(indexes) < 2:
            continue
        rows = torch.tensor(indexes, dtype=torch.long)
        per_task[task] = median_dtw(actions.index_select(0, rows), sample_per_task, seed)
    if not per_task:
        raise ValueError("within-task DTW needs a task with at least two windows")
    values = torch.tensor([per_task[task] for task in sorted(per_task)], dtype=torch.float32)
    return float(values.median().item()), per_task


def median_dtw(actions: Tensor, sample: int, seed: int) -> float:
    """Median off-diagonal DTW on a training subsample. This sets ``tau_a``."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    count = actions.shape[0]
    take = min(sample, count)
    choice = torch.randperm(count, generator=generator)[:take]
    distances = pairwise_dtw(actions[choice].cpu())
    eye = torch.eye(take, dtype=torch.bool)
    values = distances[~eye]
    return float(values.median().item())


@torch.no_grad()
def retrieval_dtw_against_bank(
    query_embeddings: Tensor,
    query_actions: Tensor,
    bank_embeddings: Tensor,
    bank_actions: Tensor,
) -> dict[str, float]:
    """Cosine retrieval of bank actions, scored by DTW and by DTW-neighbor recall."""
    query = torch.nn.functional.normalize(query_embeddings.float(), dim=-1)
    bank = torch.nn.functional.normalize(bank_embeddings.float(), dim=-1)
    similarity = query @ bank.transpose(0, 1)
    retrieved = similarity.argmax(dim=-1)
    distances = dtw_between(query_actions.float(), bank_actions.float())
    truth = distances.argmin(dim=-1)
    index = torch.arange(query.shape[0])
    top_k = min(5, bank.shape[0])
    top = similarity.topk(top_k, dim=-1).indices
    return {
        "mean_dtw": float(distances[index, retrieved].mean().item()),
        "recall_at_1": float((retrieved == truth).float().mean().item()),
        "recall_at_5": float((top == truth[:, None]).any(dim=-1).float().mean().item()),
        "n_queries": int(query.shape[0]),
        "n_memory": int(bank.shape[0]),
    }
