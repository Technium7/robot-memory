"""Record Meta-World reset positions without assuming the seed changes them."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

_POSITION_ATTRS = (
    "obj_init_pos",
    "_target_pos",
    "goal",
    "_last_rand_vec",
)


def _to_list(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return np.asarray(value).tolist()
    if isinstance(value, (list, tuple)):
        return [_to_list(item) for item in value]
    if isinstance(value, (float, int, np.floating, np.integer)):
        return float(value)
    return str(value)


def snapshot_raw_env(raw_env: Any) -> dict[str, Any]:
    snapshot: dict[str, Any] = {}
    for name in _POSITION_ATTRS:
        if hasattr(raw_env, name):
            snapshot[name] = _to_list(getattr(raw_env, name))
    return snapshot


def varying_fields(records: list[dict[str, Any]]) -> list[str]:
    if len(records) < 2:
        return []
    changed = []
    for key in _POSITION_ATTRS:
        if not any(key in record for record in records):
            continue
        first = records[0].get(key)
        if any(record.get(key) != first for record in records[1:]):
            changed.append(key)
    return changed


def positions_vary(records: list[dict[str, Any]]) -> bool | None:
    """Return whether any recorded position field differs across seeds.

    None means the environment did not expose a comparable field.
    """
    if len(records) < 2:
        return None
    changed = varying_fields(records)
    keys = [key for key in _POSITION_ATTRS if any(key in record for record in records)]
    if not keys:
        return None
    return bool(changed)


def probe_task(task: str, seeds: list[int]) -> dict[str, Any]:
    from lerobot.envs.metaworld import MetaworldEnv

    env = MetaworldEnv(task=task, obs_type="pixels_agent_pos", render_mode="rgb_array")
    records: list[dict[str, Any]] = []
    try:
        for seed in seeds:
            env.reset(seed=int(seed))
            raw = env._env
            record = snapshot_raw_env(raw)
            record["seed"] = int(seed)
            records.append(record)
    finally:
        env.close()
    return {
        "task": task,
        "mt1_constructor_seed": 42,
        "train_task_index": 0,
        "note": (
            "LeRobot builds metaworld.MT1(task, seed=42) and calls set_task(train_tasks[0]). "
            "Episode seeds are forwarded to env.reset. This probe measures whether those "
            "reset seeds change the exposed object and goal fields."
        ),
        "resets": records,
        "fields_that_vary": varying_fields(records),
        "positions_vary_with_seed": positions_vary(records),
    }


def find_raw_env(env: Any) -> Any:
    """Return the Meta-World env that exposes ``obj_init_pos``, searching wrappers."""
    stack = [env]
    seen: set[int] = set()
    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if hasattr(current, "obj_init_pos"):
            return current
        for name in ("env", "_env", "unwrapped"):
            child = getattr(current, name, None)
            if child is not None and child is not current:
                stack.append(child)
        envs = getattr(current, "envs", None)
        if isinstance(envs, (list, tuple)):
            stack.extend(envs)
    raise RuntimeError("could not find a Meta-World env with obj_init_pos")


def write_probe(path: Path, task: str, seeds: list[int]) -> dict[str, Any]:
    payload = probe_task(task, seeds)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload
