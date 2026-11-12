"""Task names, episode ids, and dataset locations for the multi-task runs.

Push-wall keeps the episode ids and directory that the existing results use.
Other tasks put the task name in the episode id so ids stay unique when banks
are combined. ``kv_push_wall`` is the preserved push-wall dataset, not a
default baked into collection or training.
"""

from __future__ import annotations

from pathlib import Path

from robot_memory.paths import data_dir, results_dir

TASKS = ("push-wall-v3", "peg-insert-side-v3", "bin-picking-v3")

CHECKPOINT_NAMES = {
    "push-wall-v3": "compressor_push_wall",
    "peg-insert-side-v3": "compressor_peg_insert_side",
    "bin-picking-v3": "compressor_bin_picking",
}

SHARED_CHECKPOINT = "shared_last_h_64d"
LEGACY_PUSH_WALL_PREFIX = "pw"
LEGACY_PUSH_WALL_DIR = "kv_push_wall"


def require_task(task: str) -> str:
    """Accept any of the 50 Meta-World tasks. Push-wall keeps its legacy ids."""
    from robot_memory.task_roster import ALL_TASKS

    if task not in ALL_TASKS:
        raise KeyError(f"unsupported task {task!r}; expected one of the 50 Meta-World tasks")
    return task


def checkpoint_name(task: str) -> str:
    if task not in CHECKPOINT_NAMES:
        raise KeyError(f"no task-specific checkpoint name for {task!r}")
    return CHECKPOINT_NAMES[task]


def fingerprint_version_for(task: str) -> int:
    """Push-wall fingerprints stay ``obj|target`` so stored manifests still match.

    Other tasks use version 2, which also records the task and the goal.
    """
    require_task(task)
    if task == "push-wall-v3":
        return 1
    return 2


def make_episode_id(task: str, index: int) -> str:
    """Globally unique id. Push-wall keeps the existing ``pw-######`` form."""
    require_task(task)
    if index < 0:
        raise ValueError(f"episode index must be non-negative, got {index}")
    if task == "push-wall-v3":
        return f"{LEGACY_PUSH_WALL_PREFIX}-{index:06d}"
    return f"{task}-{index:06d}"


def episode_index(episode_id: str) -> int:
    suffix = str(episode_id).rsplit("-", 1)[-1]
    if not suffix.isdigit():
        raise ValueError(f"episode id {episode_id!r} does not end in a numeric index")
    return int(suffix)


def dataset_dir_for(task: str) -> Path:
    require_task(task)
    if task == "push-wall-v3":
        return data_dir() / LEGACY_PUSH_WALL_DIR
    return data_dir() / "tasks" / task


def task_run_dir(task: str) -> Path:
    return results_dir() / "multitask" / "task_specific" / checkpoint_name(task)


def shared_run_dir() -> Path:
    return results_dir() / "multitask" / "shared" / SHARED_CHECKPOINT


def leave_one_out_run_dir(held_out_task: str) -> Path:
    require_task(held_out_task)
    return results_dir() / "multitask" / "leave_one_out" / f"without_{held_out_task}"


def episode_task(manifest: dict, episode_id: str) -> str:
    """Task stored on the episode, or the manifest task for the push-wall files."""
    record = manifest["episodes"][episode_id]
    task = record.get("task") or manifest.get("task")
    if not task:
        raise KeyError(f"{episode_id} has no task")
    return str(task)
