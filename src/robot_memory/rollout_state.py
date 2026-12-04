"""Rollout-state queries for the frozen shortlist selector.

The published selector saw expert demonstration states and a cached full
prediction. This module keeps that scorer, that loss, and that memory bank,
and changes only the query distribution. Diagnostic tasks stay out of the
queries and the candidate pool. The fifteen easy tasks have demonstrations
but no rows in the frozen bank, so their queries use a live compressor
embedding against the same bank.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from robot_memory.heldout import DIAGNOSTIC_TASKS
from robot_memory.task_roster import ALL_TASKS

INTENTION_STEPS = 16
LABEL_STEPS = 5
SHORTLIST = 50
QUERIES_PER_TASK = 24
VAL_WINDOWS = 16
ROLLOUT_EPISODES = 20
VAL_EPISODES = 4
HELD_OUT_PER_TASK = 10
RECOVER_STEPS = 40
SATURATION = 0.999
SELECTOR_SEEDS = (0, 1, 2)
# The published selector was trained with these SmolVLA action statistics.
SELECTOR_MEAN = (0.2547329068183899, 0.509698212146759, -0.12689979374408722, 0.37601399421691895)
SELECTOR_STD = (2.026134490966797, 2.0074992179870605, 3.3881943225860596, 0.7099483609199524)


def executed_prefix_lengths(
    n_steps: int,
    n_replans: int,
    *,
    replan: int = 20,
    stored: int = INTENTION_STEPS,
) -> list[int]:
    """How many saved chunk steps the environment actually consumed.

    Collection stored the first ``stored`` steps of each generated chunk and
    sent ``replan`` of them. Steps after ``n_steps`` were generated and never
    executed. A five-step memory keeps a replan only when this length is at
    least five.
    """
    if int(n_steps) < 0 or int(n_replans) < 0:
        raise ValueError(f"episode length and replan count must be non-negative, got {n_steps}, {n_replans}")
    if int(replan) < 1 or int(stored) < 1:
        raise ValueError(f"replan and stored horizon must be positive, got {replan}, {stored}")
    lengths = []
    for index in range(int(n_replans)):
        remaining = int(n_steps) - index * int(replan)
        lengths.append(0 if remaining <= 0 else min(int(stored), int(replan), remaining))
    return lengths


def source_tasks() -> list[str]:
    """Fifty Meta-World tasks minus the eight diagnostic tasks."""
    blocked = set(DIAGNOSTIC_TASKS)
    tasks = [task for task in ALL_TASKS if task not in blocked]
    if len(tasks) != 42 or blocked.intersection(tasks):
        raise RuntimeError(f"expected 42 source tasks, got {len(tasks)}")
    return tasks


def rollout_plan(episode_ids: Sequence[str], *, episodes: int = ROLLOUT_EPISODES, val_episodes: int = VAL_EPISODES) -> list[dict[str, Any]]:
    """First ``episodes`` ids, with the last ``val_episodes`` held out by episode."""
    if episodes < 2 or val_episodes < 1 or val_episodes >= episodes:
        raise ValueError(f"need a non-empty train split, got {episodes} episodes and {val_episodes} val")
    chosen = [str(episode_id) for episode_id in episode_ids]
    if len(chosen) < episodes:
        raise ValueError(f"need {episodes} episodes, got {len(chosen)}")
    if len(set(chosen[:episodes])) != episodes:
        raise ValueError("rollout episode ids are not unique")
    train_count = episodes - val_episodes
    plan = []
    for index, episode_id in enumerate(chosen[:episodes]):
        plan.append(
            {
                "episode_id": episode_id,
                "split": "train" if index < train_count else "val",
                "index": index,
            }
        )
    return plan


def phase_name(index: int, count: int) -> str:
    """Early, middle, or late position inside one episode."""
    if count < 1 or index < 0 or index >= count:
        raise ValueError(f"phase index {index} is outside {count} replans")
    if count == 1:
        return "early"
    fraction = index / count
    if fraction < 1.0 / 3.0:
        return "early"
    if fraction < 2.0 / 3.0:
        return "middle"
    return "late"


def label_flags(raw: np.ndarray, *, complete: bool, terminated: bool, finite: bool) -> dict[str, Any]:
    """Confidence for one five-step expert label.

    Incomplete or non-finite labels are invalid and stay out of the loss.
    A complete label that saturates the position box, or whose fifth step
    ends the episode, is low confidence and is kept for the all-valid run.
    """
    values = np.asarray(raw, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 4:
        raise ValueError(f"expert commands must be (steps, 4+), got {values.shape}")
    position = values[:, :3]
    saturated = bool(position.size and np.max(np.abs(position)) >= SATURATION)
    magnitude = float(np.linalg.norm(position, axis=-1).mean()) if position.size else 0.0
    long_enough = int(values.shape[0]) >= LABEL_STEPS
    if (not complete) or (not finite) or (not long_enough):
        confidence = "invalid"
    elif saturated or terminated:
        confidence = "low"
    else:
        confidence = "high"
    return {
        "saturated": saturated,
        "magnitude": magnitude,
        "confidence": confidence,
        "complete": bool(complete and long_enough),
        "finite": bool(finite),
        "terminated": bool(terminated),
    }


def stratified_take(rows: Sequence[dict[str, Any]], count: int, rng: np.random.Generator) -> list[dict[str, Any]]:
    """Round-robin across success, phase, confidence, and stationary buckets.

    Invalid labels are omitted. The draw is by episode window, not by mixing
    windows from a held-out episode into training; the caller already split
    episodes.
    """
    if count < 1:
        raise ValueError(f"count must be positive, got {count}")
    valid = [row for row in rows if row.get("confidence") != "invalid"]
    if len(valid) <= count:
        return list(valid)
    buckets: dict[tuple, list[dict[str, Any]]] = {}
    for row in valid:
        key = (
            bool(row["success"]),
            str(row["phase"]),
            str(row["confidence"]),
            bool(row.get("stationary", False)),
        )
        buckets.setdefault(key, []).append(row)
    keys = sorted(buckets)
    for key in keys:
        rng.shuffle(buckets[key])
    chosen: list[dict[str, Any]] = []
    while len(chosen) < count and any(buckets[key] for key in keys):
        for key in keys:
            if not buckets[key]:
                continue
            chosen.append(buckets[key].pop())
            if len(chosen) == count:
                break
    return chosen


def bank_selector_indices(task_ids: Sequence[str], episode_ids: Sequence[str]) -> list[dict[str, Any]]:
    """The published selector's train and validation row indices.

    The random draws match ``scripts/train_oracle_selector.py`` so a one-shot
    intention can replace the cached prediction on the same windows.
    """
    if len(task_ids) != len(episode_ids):
        raise ValueError("task and episode lists differ in length")
    diagnostic = set(DIAGNOSTIC_TASKS)
    by_task: dict[str, list[str]] = {}
    for task, episode in zip(task_ids, episode_ids, strict=True):
        if task in diagnostic:
            continue
        by_task.setdefault(str(task), [])
        if episode not in by_task[str(task)]:
            by_task[str(task)].append(str(episode))
    generator = np.random.default_rng(0)
    held_out: set[str] = set()
    for task, episodes in sorted(by_task.items()):
        ordered = sorted(episodes)
        count = min(HELD_OUT_PER_TASK, max(1, len(ordered) // 5))
        chosen = generator.choice(len(ordered), size=count, replace=False)
        held_out.update(ordered[int(index)] for index in chosen)
    train = [
        index
        for index, (task, episode) in enumerate(zip(task_ids, episode_ids, strict=True))
        if task not in diagnostic and episode not in held_out
    ]
    val_all = [
        index
        for index, (task, episode) in enumerate(zip(task_ids, episode_ids, strict=True))
        if task not in diagnostic and episode in held_out
    ]
    per_task: dict[str, list[int]] = {}
    for index in val_all:
        per_task.setdefault(str(task_ids[index]), []).append(index)
    queries: list[int] = []
    query_rng = np.random.default_rng(1)
    for task, indices in sorted(per_task.items()):
        take = min(VAL_WINDOWS, len(indices))
        picked = query_rng.choice(len(indices), size=take, replace=False)
        queries.extend(int(indices[int(item)]) for item in picked)
    if len(by_task) < 4 or len(train) < 64 or len(queries) < 8:
        raise ValueError("source split is too small to train")
    val_ids = set(queries)
    by_train: dict[str, list[int]] = {}
    for index in train:
        by_train.setdefault(str(task_ids[index]), []).append(index)
    chosen_queries = list(queries)
    train_rng = np.random.default_rng(3)
    for task, indices in sorted(by_train.items()):
        take = min(QUERIES_PER_TASK, len(indices))
        picked = train_rng.choice(len(indices), size=take, replace=False)
        chosen_queries.extend(int(indices[int(item)]) for item in picked)
    return [
        {
            "row_index": int(index),
            "task": str(task_ids[index]),
            "episode_id": str(episode_ids[index]),
            "split": "val" if index in val_ids else "train",
        }
        for index in chosen_queries
    ]


def demo_windows(
    episode_lengths: Sequence[tuple[str, str, int]],
    *,
    train_count: int,
    val_count: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Spread expert-demo windows across early, middle, and late timesteps.

    ``episode_lengths`` is ``(episode_id, split, n_actions)`` for one task.
    A window needs five future expert commands.
    """
    if train_count < 1 or val_count < 1:
        raise ValueError("train and val counts must be positive")
    rng = np.random.default_rng(seed)
    chosen: list[dict[str, Any]] = []
    for split, count in (("train", train_count), ("val", val_count)):
        pool = []
        for episode_id, episode_split, length in episode_lengths:
            if episode_split != split:
                continue
            last = int(length) - LABEL_STEPS
            if last < 0:
                continue
            for timestep in range(last + 1):
                pool.append((str(episode_id), int(timestep), int(length)))
        if not pool:
            continue
        buckets: dict[str, list[tuple[str, int, int]]] = {"early": [], "middle": [], "late": []}
        for episode_id, timestep, length in pool:
            buckets[phase_name(timestep, length)].append((episode_id, timestep, length))
        take = min(count, len(pool))
        picks: list[tuple[str, int, int]] = []
        keys = ("early", "middle", "late")
        for key in keys:
            rng.shuffle(buckets[key])
        while len(picks) < take and any(buckets[key] for key in keys):
            for key in keys:
                if buckets[key]:
                    picks.append(buckets[key].pop())
                if len(picks) == take:
                    break
        for episode_id, timestep, length in picks:
            chosen.append(
                {
                    "row_index": -1,
                    "episode_id": episode_id,
                    "timestep": timestep,
                    "split": split,
                    "phase": phase_name(timestep, length),
                }
            )
    return chosen


def spearman(left: np.ndarray, right: np.ndarray) -> float:
    """Spearman correlation. A constant vector has correlation zero."""
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    if a.shape != b.shape or a.size < 2:
        raise ValueError("spearman inputs must be the same length and at least 2")
    a_rank = _ranks(a)
    b_rank = _ranks(b)
    a_rank = a_rank - a_rank.mean()
    b_rank = b_rank - b_rank.mean()
    denom = float(np.sqrt(np.sum(a_rank**2) * np.sum(b_rank**2)))
    if denom < 1e-12:
        return 0.0
    return float(np.sum(a_rank * b_rank) / denom)


def _ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.shape[0], dtype=np.float64)
    ranks[order] = np.arange(values.shape[0], dtype=np.float64)
    return ranks


def ranking_metrics(scores: np.ndarray, distances: np.ndarray) -> dict[str, float]:
    """One shortlist: selected distance, oracle gap, exact match, rank correlation."""
    from robot_memory.intent_retrieval import is_near_oracle

    score = np.asarray(scores, dtype=np.float64).reshape(-1)
    distance = np.asarray(distances, dtype=np.float64).reshape(-1)
    if score.shape != distance.shape or score.size < 1:
        raise ValueError("scores and distances must be the same non-empty length")
    if not np.isfinite(score).all() or not np.isfinite(distance).all():
        raise ValueError("scores and distances must be finite")
    pick = int(np.argmax(score))
    oracle = int(np.argmin(distance))
    selected = float(distance[pick])
    best = float(distance[oracle])
    return {
        "selected_dtw": selected,
        "oracle_dtw": best,
        "excess_dtw": selected - best,
        "exact_oracle": float(pick == oracle),
        "near_oracle": float(is_near_oracle(selected, best)),
        "spearman": spearman(score, -distance) if score.size > 1 else 1.0,
    }


def aggregate_metrics(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        raise ValueError("no shortlist metrics to aggregate")
    keys = rows[0].keys()
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    found = set()
    for line in path.read_text().splitlines():
        if line.strip():
            found.add(str(json.loads(line)["episode_id"]))
    return found


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
        handle.flush()


def atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def snapshot_rng(device: Any) -> dict[str, Any]:
    import torch

    snap: dict[str, Any] = {
        "cpu": torch.get_rng_state().clone(),
        "numpy": np.random.get_state(),
    }
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        snap["cuda"] = torch.cuda.get_rng_state(device).clone()
        snap["cuda_device"] = device
    return snap


def restore_rng(snap: dict[str, Any]) -> None:
    import torch

    torch.set_rng_state(snap["cpu"])
    np.random.set_state(snap["numpy"])
    if "cuda" in snap:
        torch.cuda.set_rng_state(snap["cuda"], snap["cuda_device"])


def _step_outcome(result: Any) -> tuple[bool, bool]:
    if not isinstance(result, tuple):
        return False, False
    info: Any = {}
    terminated = False
    if len(result) == 5:
        _obs, _reward, term, trunc, info = result
        terminated = bool(np.asarray(term).reshape(-1)[0] or np.asarray(trunc).reshape(-1)[0])
    elif len(result) == 4:
        _obs, _reward, done, info = result
        terminated = bool(np.asarray(done).reshape(-1)[0])
    success = False
    if isinstance(info, dict):
        success = bool(info.get("success") or info.get("is_success"))
    return terminated, success


def label_expert_prefix(raw_env: Any, expert: Any, *, n_steps: int = LABEL_STEPS, recover_steps: int = 0) -> dict[str, Any]:
    """Five scripted commands from the current state, then the state is restored.

    The simulator steps the clipped command, which is what Meta-World executes.
    The raw command is kept as the training target because the memory bank
    stored raw expert commands. A longer recoverability rollout is optional
    and is restored as well.
    """
    from robot_memory.action_clip import clip_environment_commands
    from robot_memory.sim_state import capture_env_state, restore_env_state

    if n_steps < 1:
        raise ValueError(f"n_steps must be positive, got {n_steps}")
    token = capture_env_state(raw_env)
    raws: list[np.ndarray] = []
    clipped: list[np.ndarray] = []
    terminated = False
    success = False
    error = None
    start_ee = _endeffector(raw_env)
    try:
        for _step in range(int(n_steps)):
            observation = np.asarray(raw_env._get_obs(), dtype=np.float64)
            action = np.asarray(expert.get_action(observation), dtype=np.float32).reshape(-1)
            if action.shape[0] < 4:
                raise RuntimeError(f"expert action has shape {action.shape}")
            raw = np.array(action[:4], dtype=np.float32, copy=True)
            bounded = np.array(clip_environment_commands(raw), dtype=np.float32, copy=True)
            raws.append(raw)
            clipped.append(bounded)
            outcome = raw_env.step(np.array(bounded, dtype=np.float32, copy=True))
            step_done, step_success = _step_outcome(outcome)
            success = success or step_success
            terminated = terminated or step_done
            if step_done:
                break
    except Exception as exc:  # noqa: BLE001 - keep the rollout alive and drop the label
        error = f"{type(exc).__name__}: {exc}"
    end_ee = _endeffector(raw_env)
    progress = None if start_ee is None or end_ee is None else float(np.linalg.norm(end_ee - start_ee))
    raw_array = np.stack(raws, axis=0) if raws else np.zeros((0, 4), dtype=np.float32)
    clip_array = np.stack(clipped, axis=0) if clipped else np.zeros((0, 4), dtype=np.float32)
    finite = bool(raw_array.size and np.isfinite(raw_array).all() and np.isfinite(clip_array).all())
    complete = error is None and raw_array.shape[0] == int(n_steps)
    flags = label_flags(
        raw_array if raw_array.size else np.zeros((0, 4), dtype=np.float32),
        complete=complete,
        terminated=terminated,
        finite=finite,
    )
    restore_env_state(raw_env, token)
    recover_success = -1
    if recover_steps > 0 and error is None:
        recover_success = _recover(raw_env, expert, int(recover_steps))
        restore_env_state(raw_env, token)
    return {
        "raw_env": _pad_commands(raw_array),
        "clipped_env": _pad_commands(clip_array),
        "error": error,
        "expert_success": success,
        "progress_m": progress,
        "recover_success": int(recover_success),
        **flags,
    }


def _pad_commands(actions: np.ndarray) -> np.ndarray:
    values = np.zeros((LABEL_STEPS, 4), dtype=np.float32)
    if actions.size:
        count = min(LABEL_STEPS, int(actions.shape[0]))
        values[:count] = np.asarray(actions[:count, :4], dtype=np.float32)
        if count < LABEL_STEPS:
            values[count:] = np.nan
    else:
        values[:] = np.nan
    return values


def _endeffector(raw_env: Any) -> np.ndarray | None:
    getter = getattr(raw_env, "get_endeff_pos", None)
    if getter is None:
        return None
    try:
        return np.asarray(getter(), dtype=np.float64).reshape(-1)[:3]
    except Exception:  # noqa: BLE001 - progress is diagnostic, not a training input
        return None


def _recover(raw_env: Any, expert: Any, n_steps: int) -> int:
    from robot_memory.action_clip import clip_environment_commands

    success = 0
    try:
        for _step in range(int(n_steps)):
            observation = np.asarray(raw_env._get_obs(), dtype=np.float64)
            action = np.asarray(expert.get_action(observation), dtype=np.float32).reshape(-1)[:4]
            bounded = clip_environment_commands(action)
            outcome = raw_env.step(np.array(bounded, dtype=np.float32, copy=True))
            _done, step_success = _step_outcome(outcome)
            if step_success:
                success = 1
                break
    except Exception:  # noqa: BLE001
        return -1
    return success


def capture_intention(model: Any, sample) -> tuple[Any, dict[str, Any]]:
    """Call ``sample`` and keep the first denoising velocity.

    The deployment one-shot is ``x_1 - v_theta(x_1, 1)``. The returned action
    chunk is whatever ``sample`` executed, including a steered chunk.
    """
    captured: dict[str, Any] = {}
    original = model.denoise_step

    def denoise_step(*args, **kwargs):
        velocity = original(*args, **kwargs)
        if "velocity" not in captured:
            captured["x"] = kwargs["x_t"].detach()
            captured["velocity"] = velocity.detach()
            timestep = kwargs.get("timestep")
            captured["time"] = None if timestep is None else float(timestep.detach().flatten()[0].item())
        return velocity

    model.denoise_step = denoise_step
    try:
        actions = sample()
    finally:
        model.denoise_step = original
    if "velocity" not in captured:
        raise RuntimeError("the policy returned actions without a denoising step")
    return actions, captured


def intention_arrays(captured: dict[str, Any], actions: Any) -> dict[str, np.ndarray]:
    """First 16 normalized command dimensions of the one-shot and the executed chunk."""
    import torch

    noise = captured["x"]
    velocity = captured["velocity"]
    one_shot = (noise - velocity).detach().float().cpu()
    executed = actions.detach().float().cpu()
    if one_shot.ndim != 3 or executed.ndim != 3:
        raise RuntimeError(f"expected batched chunks, got {tuple(one_shot.shape)} and {tuple(executed.shape)}")
    one = one_shot[0, :INTENTION_STEPS, :4].numpy().astype(np.float32)
    chunk = executed[0, :INTENTION_STEPS, :4].numpy().astype(np.float32)
    first_velocity = velocity.detach().float().cpu()[0, 0, :4].numpy().astype(np.float32)
    if not np.isfinite(one).all() or not np.isfinite(chunk).all():
        raise RuntimeError("the one-shot or executed chunk is not finite")
    del torch
    return {"one_shot": one, "executed": chunk, "velocity0": first_velocity}


class RolloutQueryTap:
    """Record a deployment one-shot and a restored expert label at every replan."""

    def __init__(
        self,
        policy,
        env,
        expert,
        normalizer,
        module,
        *,
        label: bool = True,
        embed: bool = True,
        recover_steps: int = RECOVER_STEPS,
    ) -> None:
        self.policy = policy
        self.env = env
        self.expert = expert
        self.normalizer = normalizer
        self.module = module
        self.label = bool(label)
        self.embed = bool(embed)
        self.recover_steps = int(recover_steps)
        self.records: list[dict[str, Any]] = []
        self._installed = False
        self._sample = None
        self._reset = None

    def install(self) -> None:
        if self._installed:
            return
        model = self.policy.model
        self._sample = model.sample_actions
        self._reset = self.policy.reset
        model.sample_actions = self._sample_actions
        self.policy.reset = self._reset_policy
        self._installed = True

    def uninstall(self) -> None:
        if not self._installed:
            return
        self.policy.model.sample_actions = self._sample
        self.policy.reset = self._reset
        self._installed = False

    def _reset_policy(self, *args, **kwargs):
        self.records.clear()
        return self._reset(*args, **kwargs)

    def _sample_actions(self, images, img_masks, lang_tokens, lang_masks, state, noise=None, **kwargs):
        import torch

        from robot_memory.flow_steering import normalize_env_actions
        from robot_memory.sim_state import live_raw_env

        device = state.device
        label = self._empty_label()
        if self.label:
            snap = snapshot_rng(device)
            try:
                raw_env = live_raw_env(self.env)
                recover = self.recover_steps if len(self.records) == 0 else 0
                label = label_expert_prefix(raw_env, self.expert, recover_steps=recover)
                if label["complete"] and label["finite"]:
                    raw_norm = normalize_env_actions(torch.as_tensor(label["raw_env"]), self.normalizer)
                    clip_norm = normalize_env_actions(torch.as_tensor(label["clipped_env"]), self.normalizer)
                    label["raw_norm"] = raw_norm.detach().float().cpu().numpy().astype(np.float32)[:, :4]
                    label["clipped_norm"] = clip_norm.detach().float().cpu().numpy().astype(np.float32)[:, :4]
            finally:
                restore_rng(snap)
        actions, captured = capture_intention(
            self.policy.model,
            lambda: self._sample(images, img_masks, lang_tokens, lang_masks, state, noise=noise, **kwargs),
        )
        arrays = intention_arrays(captured, actions)
        hidden = np.zeros(0, dtype=np.float16)
        embedding = np.zeros(0, dtype=np.float16)
        if self.embed:
            snap = snapshot_rng(device)
            try:
                hidden, embedding = self._embed(images, img_masks, lang_tokens, lang_masks, state)
            finally:
                restore_rng(snap)
        proprio = state.detach().float().cpu().numpy()[0].astype(np.float32)
        self.records.append(
            {
                **arrays,
                "h": hidden,
                "z": embedding,
                "proprio": proprio,
                "flow_time": -1.0 if captured["time"] is None else float(captured["time"]),
                "raw_env": label["raw_env"],
                "clipped_env": label["clipped_env"],
                "raw_norm": label.get("raw_norm", np.full((LABEL_STEPS, 4), np.nan, dtype=np.float32)),
                "clipped_norm": label.get("clipped_norm", np.full((LABEL_STEPS, 4), np.nan, dtype=np.float32)),
                "confidence": label["confidence"],
                "complete": label["complete"],
                "finite": label["finite"],
                "saturated": label["saturated"],
                "terminated": label["terminated"],
                "magnitude": label["magnitude"],
                "expert_success": label["expert_success"],
                "progress_m": -1.0 if label["progress_m"] is None else float(label["progress_m"]),
                "recover_success": int(label["recover_success"]),
                "error": label["error"],
            }
        )
        return actions

    def _embed(self, images, img_masks, lang_tokens, lang_masks, state):
        from robot_memory.compressors import compressor_input
        from robot_memory.kv_cache import pooled_prefix_output

        _cache, _mask, pooled = pooled_prefix_output(
            self.policy.model, images, img_masks, lang_tokens, lang_masks, state
        )
        embedding = self.module(compressor_input(pooled.unsqueeze(1), "last_h"))
        hidden = pooled[0].detach().float().cpu().numpy().astype(np.float16)
        vector = embedding[0].detach().float().cpu().numpy().astype(np.float16)
        return hidden, vector

    def _empty_label(self) -> dict[str, Any]:
        blank = np.full((LABEL_STEPS, 4), np.nan, dtype=np.float32)
        flags = label_flags(np.zeros((LABEL_STEPS, 4), dtype=np.float32), complete=False, terminated=False, finite=False)
        return {
            "raw_env": blank,
            "clipped_env": blank,
            "error": None,
            "expert_success": False,
            "progress_m": None,
            "recover_success": -1,
            **flags,
        }

    def stacked(self) -> dict[str, np.ndarray]:
        if not self.records:
            raise RuntimeError("the rollout produced no replans")
        keys = (
            "one_shot",
            "executed",
            "velocity0",
            "h",
            "z",
            "proprio",
            "raw_env",
            "clipped_env",
            "raw_norm",
            "clipped_norm",
        )
        payload = {key: np.stack([row[key] for row in self.records], axis=0) for key in keys}
        payload["flow_time"] = np.asarray([row["flow_time"] for row in self.records], dtype=np.float32)
        payload["magnitude"] = np.asarray([row["magnitude"] for row in self.records], dtype=np.float32)
        payload["progress_m"] = np.asarray([row["progress_m"] for row in self.records], dtype=np.float32)
        payload["recover_success"] = np.asarray([row["recover_success"] for row in self.records], dtype=np.int8)
        for key in ("complete", "finite", "saturated", "terminated", "expert_success"):
            payload[key] = np.asarray([bool(row[key]) for row in self.records], dtype=np.bool_)
        payload["confidence"] = np.asarray([row["confidence"] for row in self.records])
        return payload


def normalize_match(mean: Sequence[float], std: Sequence[float]) -> dict[str, float]:
    """How far a runtime normalizer is from the published selector statistics."""
    mean_error = float(np.max(np.abs(np.asarray(mean[:4]) - np.asarray(SELECTOR_MEAN))))
    std_error = float(np.max(np.abs(np.asarray(std[:4]) - np.asarray(SELECTOR_STD))))
    return {"mean_max_abs": mean_error, "std_max_abs": std_error}


def intention_stationary(one_shot: np.ndarray, mean: Sequence[float], std: Sequence[float]) -> bool:
    import torch

    from robot_memory.action_metrics import unnormalize_commands
    from robot_memory.intent_retrieval import STATIONARY_COMMAND_EPS

    commands = unnormalize_commands(
        torch.as_tensor(one_shot[:LABEL_STEPS], dtype=torch.float32),
        torch.as_tensor(mean, dtype=torch.float32),
        torch.as_tensor(std, dtype=torch.float32),
    )
    displacement = commands[:, :3].sum(dim=0)
    return bool(float(displacement.norm().item()) < STATIONARY_COMMAND_EPS)
