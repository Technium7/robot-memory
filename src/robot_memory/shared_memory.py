"""Default shared memory bank: 50 episodes from each evaluation task.

The primary steering setup retrieves top-1 from this pooled bank with no task
filter. Per-task 300-episode banks remain available for ablations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from robot_memory.memory_bank import load_bank, save_bank
from robot_memory.paths import results_dir
from robot_memory.task_roster import EVAL_TASKS

SHARED_EPISODES_PER_TASK = 50
SHARED_BANK_NAME = "shared_m50.npz"


def shared_bank_dir(benchmark: Path | None = None) -> Path:
    root = Path(benchmark) if benchmark is not None else results_dir() / "general_task_benchmark"
    return root / "banks"


def shared_bank_path(benchmark: Path | None = None) -> Path:
    return shared_bank_dir(benchmark) / SHARED_BANK_NAME


def subset_bank(bank: dict[str, Any], episode_ids: list[str]) -> dict[str, Any]:
    """Keep windows whose source episode is in ``episode_ids``, in bank order."""
    keep = set(episode_ids)
    index = [row for row, episode_id in enumerate(bank["episode_id"]) if episode_id in keep]
    found = {bank["episode_id"][row] for row in index}
    missing = [episode_id for episode_id in episode_ids if episode_id not in found]
    if missing:
        raise ValueError(f"bank is missing {len(missing)} requested episodes, first {missing[:3]}")
    sliced = {
        "z": bank["z"][index],
        "action_chunk": bank["action_chunk"][index],
        "timestep": bank["timestep"][index],
        "episode_id": [bank["episode_id"][row] for row in index],
    }
    if bank.get("task_id"):
        sliced["task_id"] = [bank["task_id"][row] for row in index]
    return sliced


def build_shared_bank(benchmark: Path | None = None, *, episodes_per_task: int = SHARED_EPISODES_PER_TASK) -> dict[str, Any]:
    """Assemble the default shared bank from each task's stored m300 prefix."""
    import torch

    root = Path(benchmark) if benchmark is not None else results_dir() / "general_task_benchmark"
    if episodes_per_task < 1:
        raise ValueError(f"episodes_per_task must be positive, got {episodes_per_task}")
    parts_z = []
    parts_action = []
    episode_ids: list[str] = []
    timesteps: list[int] = []
    task_ids: list[str] = []
    per_task = []
    for task in EVAL_TASKS:
        selected_path = root / "banks" / task / "selected_episodes.json"
        bank_path = root / "banks" / task / "m300.npz"
        if not selected_path.exists():
            raise FileNotFoundError(f"missing selected episodes {selected_path}")
        if not bank_path.exists():
            raise FileNotFoundError(f"missing task bank {bank_path}")
        selected = json.loads(selected_path.read_text())
        if len(selected) < episodes_per_task:
            raise ValueError(f"{task} has only {len(selected)} stored episodes")
        subset = subset_bank(load_bank(bank_path), selected[:episodes_per_task])
        unique = list(dict.fromkeys(subset["episode_id"]))
        if len(unique) != episodes_per_task:
            raise ValueError(f"{task} prefix has {len(unique)} episodes, expected {episodes_per_task}")
        parts_z.append(subset["z"])
        parts_action.append(subset["action_chunk"])
        episode_ids.extend(subset["episode_id"])
        timesteps.extend(int(value) for value in np.asarray(subset["timestep"]).tolist())
        task_ids.extend([task] * len(subset["episode_id"]))
        per_task.append({"task": task, "episodes": len(unique), "windows": len(subset["episode_id"])})
    unique_episodes = list(dict.fromkeys(episode_ids))
    expected = episodes_per_task * len(EVAL_TASKS)
    if len(unique_episodes) != expected:
        raise ValueError(f"shared bank has {len(unique_episodes)} episodes, expected {expected}")
    return {
        "z": torch.cat(parts_z, dim=0),
        "action_chunk": torch.cat(parts_action, dim=0),
        "timestep": np.asarray(timesteps, dtype=np.int32),
        "episode_id": episode_ids,
        "task_id": task_ids,
        "per_task": per_task,
    }


def write_shared_bank(benchmark: Path | None = None, *, episodes_per_task: int = SHARED_EPISODES_PER_TASK) -> Path:
    """Build the shared bank and write ``banks/shared_m50.npz``."""
    root = Path(benchmark) if benchmark is not None else results_dir() / "general_task_benchmark"
    bank = build_shared_bank(root, episodes_per_task=episodes_per_task)
    path = shared_bank_path(root)
    metadata = {
        "name": "shared_m50",
        "episodes_per_task": episodes_per_task,
        "source_tasks": len(EVAL_TASKS),
        "n_source_episodes": episodes_per_task * len(EVAL_TASKS),
        "task_filter": False,
        "per_task": bank["per_task"],
    }
    manifests = {}
    for task in EVAL_TASKS:
        from robot_memory.manifest import load_manifest
        from robot_memory.tasks import dataset_dir_for

        manifests[task] = load_manifest(dataset_dir_for(task) / "manifest.json")
    save_bank(path, bank, metadata, manifests_by_task=manifests)
    return path


def ensure_shared_bank(benchmark: Path | None = None) -> Path:
    """Return the shared bank path, building it when the file is missing."""
    path = shared_bank_path(benchmark)
    if not path.exists():
        return write_shared_bank(benchmark)
    return path
