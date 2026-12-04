"""Read simulator motion without feeding it back into the policy."""

from __future__ import annotations

from typing import Any

import numpy as np

from robot_memory.sim_state import live_raw_env


def control_interval(env: Any) -> dict[str, float | int]:
    """Control period from the MuJoCo timestep and the environment frame skip."""
    raw = live_raw_env(env)
    timestep = float(raw.model.opt.timestep)
    frame_skip = int(raw.frame_skip)
    if timestep <= 0 or frame_skip < 1:
        raise RuntimeError(f"invalid control timing timestep={timestep} frame_skip={frame_skip}")
    return {
        "sim_timestep_s": timestep,
        "frame_skip": frame_skip,
        "control_dt_s": timestep * frame_skip,
    }


def snapshot_simulator(env: Any) -> dict[str, Any]:
    """End effector, gripper opening, object position, and simulation time.

    Object position is diagnostic only. Callers must not pass it to retrieval.
    """
    raw = live_raw_env(env)
    left = np.asarray(raw.data.site("leftEndEffector").xpos, dtype=np.float64)
    right = np.asarray(raw.data.site("rightEndEffector").xpos, dtype=np.float64)
    obj = np.full(3, np.nan, dtype=np.float64)
    if hasattr(raw, "_get_pos_objects"):
        try:
            raw_obj = np.asarray(raw._get_pos_objects(), dtype=np.float64).reshape(-1)
            if raw_obj.size >= 3:
                obj = raw_obj[:3].copy()
        except Exception:  # noqa: BLE001 - object logging is optional
            obj = np.full(3, np.nan, dtype=np.float64)
    timestep = float(raw.model.opt.timestep)
    frame_skip = int(raw.frame_skip)
    if timestep <= 0 or frame_skip < 1:
        raise RuntimeError(f"invalid control timing timestep={timestep} frame_skip={frame_skip}")
    return {
        "ee": np.asarray(raw.tcp_center, dtype=np.float64).reshape(3).copy(),
        "hand": np.asarray(raw.get_endeff_pos(), dtype=np.float64).reshape(3).copy(),
        "gripper_opening": float(np.linalg.norm(left - right)),
        "object": obj,
        "time": float(raw.data.time),
        "sim_timestep_s": timestep,
        "frame_skip": frame_skip,
        "control_dt_s": timestep * frame_skip,
    }


def executed_xyz(action: np.ndarray) -> np.ndarray:
    """XYZ command after the clip applied inside Meta-World's ``set_xyz_action``."""
    return np.clip(np.asarray(action, dtype=np.float64)[..., :3], -1.0, 1.0)


def observed_ee_positions(ee_before: np.ndarray, ee_after: np.ndarray, time_before: np.ndarray, time_after: np.ndarray) -> tuple[np.ndarray, bool]:
    """End-effector positions with a terminal autoreset sample removed.

    A successful step makes the vector env reset before the render callback, so
    the last "after" pose is the next episode's start. Simulation time runs
    backwards on that sample. The pose before the final action is kept, and
    the unobserved post-action pose is left out.
    """
    before = np.asarray(ee_before, dtype=np.float64)
    after = np.asarray(ee_after, dtype=np.float64)
    if before.shape[0] == 0:
        raise ValueError("position sequence is empty")
    reset = bool(float(time_after[-1]) + 1e-8 < float(time_before[-1]))
    if reset:
        return before.copy(), True
    return np.concatenate([before[:1], after], axis=0), False


def stack_snapshots(snapshots: list[dict]) -> dict[str, np.ndarray]:
    """Align reset-plus-steps snapshots into before/after arrays of length T."""
    if len(snapshots) < 2:
        raise ValueError("a trajectory needs a reset snapshot and at least one step")
    before = snapshots[:-1]
    after = snapshots[1:]

    def column(rows, key, width=None):
        values = [np.asarray(row[key], dtype=np.float64) for row in rows]
        array = np.stack(values, axis=0)
        if width is not None and array.shape[-1] != width:
            raise ValueError(f"{key} width {array.shape[-1]} != {width}")
        return array

    return {
        "ee_before": column(before, "ee", 3),
        "ee_after": column(after, "ee", 3),
        "hand_before": column(before, "hand", 3),
        "gripper_before": np.asarray([row["gripper_opening"] for row in before], dtype=np.float64),
        "gripper_after": np.asarray([row["gripper_opening"] for row in after], dtype=np.float64),
        "object_before": column(before, "object", 3),
        "object_after": column(after, "object", 3),
        "time_before": np.asarray([row["time"] for row in before], dtype=np.float64),
        "time_after": np.asarray([row["time"] for row in after], dtype=np.float64),
    }
