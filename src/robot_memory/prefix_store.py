"""Save VLM prefix features and action windows without the camera frames.

Offline collection and ``extract_last_h.py`` both pool through
``pooled_prefix_output``. The feature file stores the pooled prefix and the
action windows. Camera images are optional and are not required after that
file exists.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def window_times(n_actions: int, action_horizon: int, sample_stride: int) -> list[int]:
    if action_horizon < 1 or sample_stride < 1:
        raise ValueError("action horizon and stride must be positive")
    return list(range(0, int(n_actions) - int(action_horizon) + 1, int(sample_stride)))


def pool_windows(runtime, images, agent_pos, times, task_description: str, batch_size: int) -> np.ndarray:
    """Masked-mean VLM prefix output at the requested timesteps.

    The returned array is float16 with shape ``(windows, 1, hidden)``.
    """
    import torch

    from robot_memory.kv_cache import pooled_prefix_output
    from robot_memory.policy_runtime import prefix_inputs_from_batch, prepare_policy_batch

    if batch_size < 1:
        raise ValueError("batch size must be positive")
    frame_times = [int(step) for step in times]
    if not frame_times:
        raise ValueError("no prefix windows")
    rows = []
    frames = np.asarray(images)
    state = np.asarray(agent_pos)
    for start in range(0, len(frame_times), batch_size):
        batch_times = frame_times[start : start + batch_size]
        batch_images = np.stack([np.array(frames[step], copy=True) for step in batch_times], axis=0)
        batch_state = np.stack([state[step] for step in batch_times], axis=0)
        batch = prepare_policy_batch(runtime, batch_images, batch_state, task_description)
        model_inputs = prefix_inputs_from_batch(runtime["policy"], batch)
        with torch.inference_mode():
            _cache, _mask, pooled = pooled_prefix_output(runtime["policy"].model, *model_inputs)
        rows.append(pooled.detach().cpu().to(torch.float16))
    return torch.cat(rows, dim=0).unsqueeze(1).numpy()


def action_windows(runtime, actions, action_horizon: int, sample_stride: int):
    """Normalized and padded action rows, plus the window start times."""
    import torch
    from lerobot.policies.common.vla_utils import pad_vector

    from robot_memory.flow_steering import normalize_env_actions

    normalized = normalize_env_actions(torch.as_tensor(actions), runtime["normalizer"]).cpu()
    padded = pad_vector(normalized, runtime["policy"].config.max_action_dim).cpu()
    times = window_times(int(np.asarray(actions).shape[0]), action_horizon, sample_stride)
    if not times:
        raise ValueError(f"demonstration is shorter than the action horizon {action_horizon}")
    return times, normalized.numpy(), padded.numpy()


def write_prefix_index(path: Path, **fields: Any) -> None:
    payload: dict[str, Any] = {}
    if path.exists():
        payload.update(json.loads(path.read_text()))
        recorded = payload.get("representation")
        if recorded not in (None, "vlm_prefix_output"):
            raise ValueError(
                f"{path} records {recorded}, not vlm_prefix_output. "
                "Move that feature directory aside before writing prefix features."
            )
    roles = list(dict.fromkeys([*(payload.get("roles") or []), *list(fields.pop("roles", []))]))
    payload.update(fields)
    payload["representation"] = "vlm_prefix_output"
    payload["pooling"] = "masked mean over valid prefix tokens"
    payload["roles"] = roles
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def store_prefix_demo(
    dataset: Path,
    episode: dict[str, Any],
    runtime,
    *,
    action_horizon: int,
    sample_stride: int,
    batch_size: int,
    feature_dirname: str = "features_last_h",
) -> tuple[int, ...]:
    """Pool one in-memory demonstration and keep the prefix file plus actions."""
    from robot_memory.episodes import save_demo_episode
    from robot_memory.features import save_episode_features

    episode_id = str(episode["episode_id"])
    times, actions_norm, actions_padded = action_windows(
        runtime, episode["actions"], action_horizon, sample_stride
    )
    pooled = pool_windows(
        runtime,
        episode["images"],
        episode["agent_pos"],
        times,
        str(episode["task_description"]),
        batch_size,
    )
    save_episode_features(
        dataset / feature_dirname / f"{episode_id}.npz",
        pooled=pooled,
        timesteps=np.asarray(times, dtype=np.int32),
        actions_norm=np.asarray(actions_norm),
        actions_padded=np.asarray(actions_padded),
        action_horizon=action_horizon,
        task=episode.get("task"),
    )
    save_demo_episode(dataset / "episodes" / episode_id, episode, keep_images=False)
    return tuple(int(value) for value in pooled.shape)
