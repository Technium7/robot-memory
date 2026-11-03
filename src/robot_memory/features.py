"""Load pooled KV features and the action windows aligned with them."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from robot_memory.manifest import ALL_ROLES, assert_roles_allowed, episode_ids
from robot_memory.train_loop import SplitTensors


def feature_path(dataset: Path, episode_id: str) -> Path:
    return dataset / "features" / f"{episode_id}.npz"


def save_episode_features(
    path: Path,
    *,
    pooled: np.ndarray,
    timesteps: np.ndarray,
    actions_norm: np.ndarray,
    actions_padded: np.ndarray,
    action_horizon: int,
    task: str | None = None,
) -> None:
    if pooled.dtype != np.float16:
        raise ValueError(f"pooled features must be float16, got {pooled.dtype}")
    if pooled.shape[0] != timesteps.shape[0]:
        raise ValueError("feature rows and timesteps differ")
    for timestep in timesteps.tolist():
        end = int(timestep) + action_horizon
        if end > actions_norm.shape[0]:
            raise ValueError(f"timestep {timestep} does not have {action_horizon} future actions")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "u": pooled,
        "timestep": timesteps.astype(np.int32),
        "actions_norm": actions_norm.astype(np.float32),
        "actions_padded": actions_padded.astype(np.float32),
    }
    if task is not None:
        payload["task"] = np.asarray(task)
    np.savez_compressed(path, **payload)


def load_windows(
    dataset: Path,
    manifest: dict[str, Any],
    role: str,
    *,
    allowed: tuple[str, ...],
    feature_dirname: str = "features",
    action_horizon: int | None = None,
) -> SplitTensors:
    """Load one role. ``allowed`` is the only legal role for the caller.

    ``action_horizon`` overrides the horizon stored with the features. A longer
    horizon drops windows that do not have that many future actions.
    """
    if role not in ALL_ROLES:
        raise KeyError(role)
    assert_roles_allowed((role,), allowed)
    if role == "online_eval":
        raise AssertionError("online_eval has no demonstrations and cannot be a feature split")
    features = []
    actions = []
    episode_labels: list[str] = []
    timesteps: list[int] = []
    tasks: list[str] = []
    index = json.loads((dataset / feature_dirname / "index.json").read_text())
    stored_horizon = int(index["action_horizon"])
    horizon = stored_horizon if action_horizon is None else int(action_horizon)
    if horizon < 1:
        raise ValueError(f"action horizon must be positive, got {horizon}")
    dropped = 0
    for episode_id in episode_ids(manifest, role):
        path = dataset / feature_dirname / f"{episode_id}.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        data = np.load(path)
        pooled = torch.from_numpy(data["u"].astype(np.float32))
        times = data["timestep"].astype(np.int32)
        normalized = data["actions_norm"].astype(np.float32)
        for row, timestep in enumerate(times.tolist()):
            chunk = normalized[int(timestep) : int(timestep) + horizon]
            if chunk.shape[0] != horizon:
                if horizon <= stored_horizon:
                    raise ValueError(f"{episode_id} timestep {timestep} is short of the action horizon")
                dropped += 1
                continue
            features.append(pooled[row])
            actions.append(torch.from_numpy(chunk))
            episode_labels.append(episode_id)
            timesteps.append(int(timestep))
            record = manifest["episodes"][episode_id]
            tasks.append(str(record.get("task") or manifest.get("task") or "unspecified"))
    if not features:
        raise ValueError(f"{role} has no feature windows")
    if dropped:
        print(f"{role}: kept {len(features)} windows at horizon {horizon}, dropped {dropped}")
    return SplitTensors(
        features=torch.stack(features, dim=0),
        actions=torch.stack(actions, dim=0),
        episode_ids=episode_labels,
        timesteps=timesteps,
        tasks=tasks,
    )


def load_episode_arrays(dataset: Path, episode_id: str, feature_dirname: str = "features") -> dict[str, Any]:
    data = np.load(dataset / feature_dirname / f"{episode_id}.npz")
    return {
        "features": torch.from_numpy(data["u"].astype(np.float32)),
        "timesteps": [int(value) for value in data["timestep"].tolist()],
        "actions_padded": torch.from_numpy(data["actions_padded"].astype(np.float32)),
        "actions_norm": data["actions_norm"].astype(np.float32),
        "episode_id": episode_id,
    }


def fit_standardizer(features: Tensor) -> dict[str, Tensor]:
    """Per-dimension mean and std. ``features`` must come from compressor_train only."""
    last = features[:, -1].float()
    flat = features.float().reshape(features.shape[0], -1)
    return {
        "last_mean": last.mean(dim=0),
        "last_std": last.std(dim=0, unbiased=False).clamp_min(1e-6),
        "all_mean": flat.mean(dim=0),
        "all_std": flat.std(dim=0, unbiased=False).clamp_min(1e-6),
    }


def save_standardizer(
    path: Path,
    stats: dict[str, Tensor],
    *,
    source_role: str,
    tasks: list[str] | None = None,
) -> None:
    if source_role != "compressor_train":
        raise AssertionError(f"standardizer source must be compressor_train, got {source_role}")
    arrays = {key: value.cpu().numpy().astype(np.float32) for key, value in stats.items()}
    arrays["source_role"] = np.asarray(source_role)
    if tasks is not None:
        arrays["tasks"] = np.asarray(list(tasks))
    np.savez(path, **arrays)


def load_standardizer(path: Path) -> dict[str, Tensor]:
    data = np.load(path)
    source = str(data["source_role"])
    if source != "compressor_train":
        raise AssertionError(f"standardizer was fit on {source}")
    return {
        "last_mean": torch.from_numpy(data["last_mean"].astype(np.float32)),
        "last_std": torch.from_numpy(data["last_std"].astype(np.float32)),
        "all_mean": torch.from_numpy(data["all_mean"].astype(np.float32)),
        "all_std": torch.from_numpy(data["all_std"].astype(np.float32)),
    }


def standardize(features: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    return torch.nn.functional.normalize((features.float() - mean) / std, dim=-1)
