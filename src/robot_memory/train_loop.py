"""Train a frozen-feature KV compressor with the action-DTW contrastive loss."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from robot_memory.compressors import compressor_input
from robot_memory.contrastive import action_contrastive_loss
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
    sweep_epochs: int = 5
    tau_z_grid: tuple[float, ...] = (0.05, 0.1, 0.2, 0.5)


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


def train_compressor(
    module: nn.Module,
    encoder: str,
    train: SplitTensors,
    val: SplitTensors,
    config: TrainConfig,
) -> dict:
    """Train ``module`` on ``train`` and keep the weights with the best validation DTW.

    ``module`` is the only optimized network. Validation retrieval never reads
    a test split; the caller passes ``compressor_val`` tensors.
    """
    if train.features.shape[0] < 2 or val.features.shape[0] < 2:
        raise ValueError("train and val each need at least two windows")
    set_seed(config.seed)
    device = config.device
    module.to(device)
    module.train()
    optimizer = torch.optim.AdamW(module.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    trainable = [parameter for parameter in module.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("compressor has no trainable parameters")
    val_dtw = pairwise_dtw(val.actions.to(device))
    best_score = math.inf
    best_state = {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}
    best_epoch = -1
    patience = 0
    history: list[dict] = []
    rng = np.random.default_rng(config.seed)

    for epoch in range(config.max_epochs):
        module.train()
        batches = make_batches(
            train.episode_ids, train.timesteps, config.batch_size, rng, config.min_timestep_gap
        )
        losses = []
        grad_norms = []
        embed_norms = []
        cosines = []
        for indexes in batches:
            features, actions = _move_batch(train, indexes, encoder, device)
            embeddings = module(features)
            loss, _distances = action_contrastive_loss(
                embeddings, actions, tau_z=config.tau_z, tau_a=config.tau_a
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, max_norm=float("inf"))
            optimizer.step()
            losses.append(float(loss.item()))
            grad_norms.append(float(grad_norm))
            embed_norms.append(float(embeddings.detach().norm(dim=-1).mean().item()))
            with torch.no_grad():
                sim = embeddings @ embeddings.transpose(0, 1)
                eye = torch.eye(sim.shape[0], dtype=torch.bool, device=sim.device)
                cosines.append(float(sim[~eye].mean().item()))
        module.eval()
        with torch.no_grad():
            val_embeddings = module(compressor_input(val.features.to(device), encoder))
            metrics = evaluate_retrieval(val_embeddings, val.actions.to(device), val.episode_ids, val_dtw)
        row = {
            "epoch": epoch,
            "loss": float(np.mean(losses)) if losses else None,
            "grad_norm": float(np.mean(grad_norms)) if grad_norms else None,
            "embedding_norm": float(np.mean(embed_norms)) if embed_norms else None,
            "batch_offdiag_cosine": float(np.mean(cosines)) if cosines else None,
            **metrics,
        }
        weights = module.layer_weights() if hasattr(module, "layer_weights") else None
        if weights is not None:
            row["layer_weights"] = [float(value) for value in weights.detach().cpu().tolist()]
        history.append(row)
        score = metrics["val_mean_dtw"]
        if score + 1e-6 < best_score:
            best_score = score
            best_epoch = epoch
            patience = 0
            best_state = {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}
        else:
            patience += 1
            if patience >= config.early_stopping_patience:
                break

    module.load_state_dict(best_state)
    module.to(device)
    module.eval()
    return {
        "best_epoch": best_epoch,
        "best_val_mean_dtw": best_score,
        "history": history,
        "state_dict": best_state,
        "tau_a": config.tau_a,
        "tau_z": config.tau_z,
        "seed": config.seed,
    }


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
