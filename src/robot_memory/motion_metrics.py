"""Smoothness of executed commands and of the simulated end effector.

Action metrics use the commands that were sent to the environment. Physical
metrics differentiate the recorded end-effector positions with the control
interval read from the simulator. The primary derivatives are unfiltered.
"""

from __future__ import annotations

import math

import numpy as np

BOUNDARY_KINDS = (
    "unsteered_to_unsteered",
    "unsteered_to_steered",
    "steered_to_unsteered",
    "steered_to_steered",
)

# A command this small has no stable direction. The value is in environment
# command units, before the 1 cm action scale.
COMMAND_EPS = 1e-3
# Speeds below 1 cm/s count as stationary.
STATIONARY_SPEED = 0.01
FILTER_WINDOW = 5


def _finite(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    return array[np.isfinite(array)]


def _rms(vectors: np.ndarray) -> float | None:
    if vectors.size == 0:
        return None
    return float(np.sqrt(np.mean(np.sum(np.asarray(vectors, dtype=np.float64) ** 2, axis=-1))))


def _series_stats(magnitudes: np.ndarray) -> dict[str, float | None]:
    values = _finite(magnitudes)
    if values.size == 0:
        return {"mean": None, "median": None, "p95": None, "max": None}
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


def moving_average(positions: np.ndarray, window: int = FILTER_WINDOW) -> np.ndarray:
    """Centered moving average. ``window`` is odd and the edges are held."""
    if int(window) < 1 or int(window) % 2 == 0:
        raise ValueError(f"filter window must be a positive odd integer, got {window}")
    array = np.asarray(positions, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"positions must be (time, 3), got {array.shape}")
    pad = int(window) // 2
    padded = np.pad(array, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(int(window), dtype=np.float64) / float(window)
    return np.stack([np.convolve(padded[:, axis], kernel, mode="valid") for axis in range(3)], axis=1)


def action_variation(actions: np.ndarray) -> dict[str, float | None]:
    """First- and second-order variation of a ``(T, dim)`` command series."""
    values = np.asarray(actions, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2:
        return {"j_delta": None, "rms_delta": None, **{f"delta_{name}": None for name in ("mean", "median", "p95", "max")}, "j_delta2": None, "rms_delta2": None}
    first = values[1:] - values[:-1]
    magnitude = np.linalg.norm(first, axis=-1)
    j_delta = float(np.mean(magnitude**2))
    stats = _series_stats(magnitude)
    out = {
        "j_delta": j_delta,
        "rms_delta": float(math.sqrt(j_delta)),
        "delta_mean": stats["mean"],
        "delta_median": stats["median"],
        "delta_p95": stats["p95"],
        "delta_max": stats["max"],
        "j_delta2": None,
        "rms_delta2": None,
    }
    if values.shape[0] >= 3:
        second = values[2:] - 2.0 * values[1:-1] + values[:-2]
        j_delta2 = float(np.mean(np.sum(second**2, axis=-1)))
        out["j_delta2"] = j_delta2
        out["rms_delta2"] = float(math.sqrt(j_delta2))
    return out


def direction_stats(xyz: np.ndarray, eps: float = COMMAND_EPS) -> dict[str, float | None]:
    """Direction cosines of consecutive XYZ commands. Near-zero pairs are excluded."""
    values = np.asarray(xyz, dtype=np.float64)
    empty = {"mean_cosine": None, "fraction_negative": None, "fraction_below_minus_half": None, "fraction_stationary": None, "n_pairs": 0, "n_valid": 0}
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] != 3:
        return empty
    previous = values[:-1]
    current = values[1:]
    previous_norm = np.linalg.norm(previous, axis=1)
    current_norm = np.linalg.norm(current, axis=1)
    valid = (previous_norm >= eps) & (current_norm >= eps)
    n_pairs = int(valid.size)
    n_valid = int(valid.sum())
    out = dict(empty)
    out["n_pairs"] = n_pairs
    out["n_valid"] = n_valid
    out["fraction_stationary"] = float(1.0 - n_valid / n_pairs)
    if n_valid == 0:
        return out
    cosine = np.sum(previous[valid] * current[valid], axis=1) / (previous_norm[valid] * current_norm[valid])
    out["mean_cosine"] = float(cosine.mean())
    out["fraction_negative"] = float(np.mean(cosine < 0.0))
    out["fraction_below_minus_half"] = float(np.mean(cosine < -0.5))
    return out


def boundary_stats(
    xyz: np.ndarray,
    steered: np.ndarray,
    n_action_steps: int,
    *,
    large_factor: float = 5.0,
) -> dict[str, float | int | None]:
    """Discontinuities at replan boundaries, split by whether each side was steered."""
    values = np.asarray(xyz, dtype=np.float64)
    flags = np.asarray(steered, dtype=bool)
    result: dict[str, float | int | None] = {
        "n_boundaries": 0,
        "mean": None,
        "median": None,
        "p95": None,
        "max": None,
        "n_large": 0,
        "relative_to_within": None,
        "within_mean": None,
    }
    for kind in BOUNDARY_KINDS:
        result[f"{kind}_mean"] = None
        result[f"{kind}_n"] = 0
    if values.shape[0] < 2 or values.shape[0] != flags.shape[0]:
        return result
    if int(n_action_steps) < 1:
        raise ValueError(f"n_action_steps must be positive, got {n_action_steps}")
    gaps = np.linalg.norm(values[1:] - values[:-1], axis=1)
    boundary_index = np.arange(1, values.shape[0])
    is_boundary = boundary_index % int(n_action_steps) == 0
    within = gaps[~is_boundary]
    result["within_mean"] = None if within.size == 0 else float(within.mean())
    chosen = gaps[is_boundary]
    result["n_boundaries"] = int(chosen.size)
    if chosen.size:
        stats = _series_stats(chosen)
        result["mean"] = stats["mean"]
        result["median"] = stats["median"]
        result["p95"] = stats["p95"]
        result["max"] = stats["max"]
        if within.size:
            cutoff = float(large_factor) * float(np.median(within))
            result["n_large"] = int(np.sum(chosen > cutoff))
            if result["within_mean"]:
                result["relative_to_within"] = float(stats["mean"] / result["within_mean"])
        left = flags[:-1][is_boundary]
        right = flags[1:][is_boundary]
        for kind, mask in _boundary_masks(left, right).items():
            result[f"{kind}_n"] = int(mask.sum())
            if int(mask.sum()):
                result[f"{kind}_mean"] = float(chosen[mask].mean())
    return result


def _boundary_masks(left: np.ndarray, right: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "unsteered_to_unsteered": ~left & ~right,
        "unsteered_to_steered": ~left & right,
        "steered_to_unsteered": left & ~right,
        "steered_to_steered": left & right,
    }


def mask_boundary_stats(xyz: np.ndarray, steered: np.ndarray, n_action_steps: int) -> dict[str, float | int | None]:
    """Jump from the last directly steered action to the next executed action in that chunk."""
    values = np.asarray(xyz, dtype=np.float64)
    flags = np.asarray(steered, dtype=bool)
    out: dict[str, float | int | None] = {"n": 0, "mean": None, "median": None, "p95": None, "max": None, "relative_to_adjacent": None}
    if values.shape[0] < 2 or int(n_action_steps) < 1:
        return out
    gaps = []
    ordinary = np.linalg.norm(values[1:] - values[:-1], axis=1)
    for start in range(0, values.shape[0], int(n_action_steps)):
        chunk_flags = flags[start : start + int(n_action_steps)]
        if not np.any(chunk_flags):
            continue
        last = int(np.flatnonzero(chunk_flags)[-1])
        nxt = last + 1
        if nxt >= chunk_flags.shape[0] or start + nxt >= values.shape[0]:
            continue
        if chunk_flags[nxt]:
            continue
        gaps.append(float(np.linalg.norm(values[start + nxt] - values[start + last])))
    out["n"] = len(gaps)
    if gaps:
        stats = _series_stats(np.asarray(gaps))
        out.update(stats)
        if ordinary.size:
            out["relative_to_adjacent"] = float(stats["mean"] / float(ordinary.mean()))
    return out


def physical_stats(
    positions: np.ndarray,
    control_dt: float,
    *,
    stationary_speed: float = STATIONARY_SPEED,
    filter_window: int = FILTER_WINDOW,
) -> dict[str, float | None]:
    """Speed, acceleration, jerk, and path length from positions in meters."""
    if control_dt <= 0:
        raise ValueError(f"control interval must be positive, got {control_dt}")
    position = np.asarray(positions, dtype=np.float64)
    if position.ndim != 2 or position.shape[1] != 3 or position.shape[0] < 2:
        return {}
    raw = _derivatives(position, control_dt, stationary_speed)
    raw["path_length_m"] = float(np.sum(np.linalg.norm(np.diff(position, axis=0), axis=1)))
    raw["net_displacement_m"] = float(np.linalg.norm(position[-1] - position[0]))
    raw["path_efficiency"] = None if raw["path_length_m"] <= 0 else float(raw["net_displacement_m"] / raw["path_length_m"])
    raw["duration_s"] = float((position.shape[0] - 1) * control_dt)
    filtered = moving_average(position, filter_window) if position.shape[0] >= filter_window else None
    if filtered is not None:
        for key, value in _derivatives(filtered, control_dt, stationary_speed).items():
            raw[f"filtered_{key}"] = value
    return raw


def _derivatives(position: np.ndarray, control_dt: float, stationary_speed: float) -> dict[str, float | None]:
    velocity = np.diff(position, axis=0) / control_dt
    speed = np.linalg.norm(velocity, axis=1)
    out: dict[str, float | None] = {
        "mean_speed_m_s": float(speed.mean()) if speed.size else None,
        "rms_speed_m_s": _rms(velocity),
        "stationary_fraction": float(np.mean(speed < stationary_speed)) if speed.size else None,
        "rms_acceleration_m_s2": None,
        "acceleration_p95_m_s2": None,
        "acceleration_max_m_s2": None,
        "rms_jerk_m_s3": None,
        "jerk_p95_m_s3": None,
        "jerk_max_m_s3": None,
    }
    if velocity.shape[0] >= 2:
        acceleration = np.diff(velocity, axis=0) / control_dt
        magnitude = np.linalg.norm(acceleration, axis=1)
        out["rms_acceleration_m_s2"] = _rms(acceleration)
        out["acceleration_p95_m_s2"] = float(np.percentile(magnitude, 95))
        out["acceleration_max_m_s2"] = float(magnitude.max())
        if acceleration.shape[0] >= 2:
            jerk = np.diff(acceleration, axis=0) / control_dt
            jerk_magnitude = np.linalg.norm(jerk, axis=1)
            out["rms_jerk_m_s3"] = _rms(jerk)
            out["jerk_p95_m_s3"] = float(np.percentile(jerk_magnitude, 95))
            out["jerk_max_m_s3"] = float(jerk_magnitude.max())
    return out


def episode_smoothness(
    xyz: np.ndarray,
    gripper: np.ndarray,
    steered: np.ndarray,
    positions: np.ndarray,
    *,
    n_action_steps: int,
    control_dt: float,
    window: int = 100,
    command_eps: float = COMMAND_EPS,
) -> dict[str, float | int | None]:
    """Episode-level metrics. A fixed prefix is included when the episode is long enough."""
    metrics = _block(xyz, gripper, steered, positions, n_action_steps=n_action_steps, control_dt=control_dt, command_eps=command_eps, prefix="")
    if int(xyz.shape[0]) >= int(window):
        fixed = _block(
            xyz[:window],
            gripper[:window],
            steered[:window],
            positions[: window + 1],
            n_action_steps=n_action_steps,
            control_dt=control_dt,
            command_eps=command_eps,
            prefix=f"window{int(window)}_",
        )
        metrics.update(fixed)
    metrics["n_steps"] = int(xyz.shape[0])
    metrics["control_dt_s"] = float(control_dt)
    return metrics


def _block(xyz, gripper, steered, positions, *, n_action_steps, control_dt, command_eps, prefix: str) -> dict:
    xyz_stats = action_variation(np.asarray(xyz, dtype=np.float64))
    grip_stats = action_variation(np.asarray(gripper, dtype=np.float64).reshape(-1, 1))
    directions = direction_stats(xyz, command_eps)
    boundaries = boundary_stats(xyz, steered, n_action_steps)
    masks = mask_boundary_stats(xyz, steered, n_action_steps)
    physical = physical_stats(positions, control_dt)
    flat: dict[str, float | int | None] = {}
    for name, value in xyz_stats.items():
        flat[f"{prefix}xyz_{name}"] = value
    for name, value in grip_stats.items():
        flat[f"{prefix}gripper_{name}"] = value
    for name, value in directions.items():
        flat[f"{prefix}direction_{name}"] = value
    for name, value in boundaries.items():
        flat[f"{prefix}boundary_{name}"] = value
    for name, value in masks.items():
        flat[f"{prefix}mask_boundary_{name}"] = value
    for name, value in physical.items():
        flat[f"{prefix}{name}"] = value
    return flat


def jaccard(left, right) -> float:
    """Jaccard similarity of two candidate sets. Two empty sets overlap completely."""
    first = set(left)
    second = set(right)
    if not first and not second:
        return 1.0
    union = first | second
    return float(len(first & second) / len(union))


def task_distribution_distance(left_tasks, left_weights, right_tasks, right_weights) -> float:
    """Total-variation distance between two weighted source-task distributions."""
    def hist(tasks, weights):
        total = float(sum(weights))
        bins: dict[str, float] = {}
        if total <= 0:
            return bins
        for task, weight in zip(tasks, weights, strict=True):
            bins[str(task)] = bins.get(str(task), 0.0) + float(weight) / total
        return bins

    left = hist(left_tasks, left_weights)
    right = hist(right_tasks, right_weights)
    keys = set(left) | set(right)
    l1 = sum(abs(left.get(key, 0.0) - right.get(key, 0.0)) for key in keys)
    return float(0.5 * l1)


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def summarize_retrieval(plans: list[dict], n_action_steps: int) -> dict[str, float | int | None]:
    """Switching, overlap, disagreement, and plan-change summaries for one episode."""
    generated = []
    for plan in plans:
        actions = np.asarray(plan["actions"], dtype=np.float64)
        if actions.ndim == 3:
            actions = actions[0]
        generated.append(actions)
    consistencies = []
    for previous, new in zip(generated, generated[1:], strict=False):
        value = plan_consistency(previous, new, n_action_steps)
        if value is not None:
            consistencies.append(value)
    memory = [plan for plan in plans if plan.get("memory_active") and plan.get("diagnostics")]
    task_switches = episode_switches = 0
    index_overlaps = []
    episode_overlaps = []
    task_distances = []
    variances = []
    effective = []
    rejected = []
    distinct_episodes = []
    distinct_tasks = []
    pairwise = []
    separations = []
    for previous, current in zip(memory, memory[1:], strict=False):
        left = previous["diagnostics"]
        right = current["diagnostics"]
        left_tasks = left.get("source_tasks") or []
        right_tasks = right.get("source_tasks") or []
        if left_tasks and right_tasks and left_tasks[0] != right_tasks[0]:
            task_switches += 1
        left_eps = left.get("episode_ids") or []
        right_eps = right.get("episode_ids") or []
        if left_eps and right_eps:
            if left_eps[0] != right_eps[0]:
                episode_switches += 1
            episode_overlaps.append(jaccard(left_eps, right_eps))
        else:
            episode_overlaps.append(None)
        index_overlaps.append(jaccard(left.get("indices") or [], right.get("indices") or []))
        if left_tasks and right_tasks and left.get("weights") and right.get("weights"):
            task_distances.append(
                task_distribution_distance(left_tasks, left["weights"], right_tasks, right["weights"])
            )
    for plan in memory:
        diag = plan["diagnostics"]
        if diag.get("variance_xyz") is not None:
            variances.append(float(diag["variance_xyz"]))
        if diag.get("effective_n") is not None:
            effective.append(float(diag["effective_n"]))
        if diag.get("rejected_fraction") is not None:
            rejected.append(float(diag["rejected_fraction"]))
        if diag.get("n_distinct_episodes") is not None:
            distinct_episodes.append(float(diag["n_distinct_episodes"]))
        if diag.get("n_distinct_tasks") is not None:
            distinct_tasks.append(float(diag["n_distinct_tasks"]))
        minimum = (diag.get("pairwise") or {}).get("min_direction_cosine")
        if minimum is not None:
            pairwise.append(float(minimum))
        if diag.get("mean_temporal_separation") is not None:
            separations.append(float(diag["mean_temporal_separation"]))
    comparisons = max(len(memory) - 1, 0)
    episode_ids_recorded = comparisons > 0 and len(episode_overlaps) == comparisons and all(value is not None for value in episode_overlaps)
    return {
        "n_replans": len(plans),
        "n_memory_replans": len(memory),
        "mean_plan_consistency": _mean(consistencies),
        "task_switch_rate": None if comparisons == 0 else task_switches / comparisons,
        "episode_switch_rate": episode_switches / comparisons if episode_ids_recorded else None,
        "mean_index_jaccard": _mean(index_overlaps),
        "mean_episode_jaccard": _mean(episode_overlaps) if episode_ids_recorded else None,
        "mean_task_tv": _mean(task_distances),
        "mean_variance_xyz": _mean(variances),
        "mean_effective_n": _mean(effective),
        "mean_rejected_fraction": _mean(rejected),
        "mean_distinct_episodes": _mean(distinct_episodes),
        "mean_distinct_tasks": _mean(distinct_tasks),
        "mean_min_direction_cosine": _mean(pairwise),
        "mean_temporal_separation": _mean(separations),
        "mean_retrieval_s": _mean([float(plan["retrieval_s"]) for plan in plans if plan.get("retrieval_s") is not None]),
        "mean_planning_s": _mean([float(plan["planning_s"]) for plan in plans if plan.get("planning_s") is not None]),
    }


def plan_consistency(previous: np.ndarray, new: np.ndarray, n_executed: int) -> float | None:
    """Mean squared XYZ gap between the old suffix and the new overlapping prefix."""
    if previous.ndim != 2 or new.shape != previous.shape:
        raise ValueError("plan consistency needs two chunks of the same shape")
    overlap = int(previous.shape[0]) - int(n_executed)
    if overlap <= 0 or int(n_executed) < 0:
        return None
    if int(n_executed) + overlap > previous.shape[0] or overlap > new.shape[0]:
        return None
    delta = new[:overlap, :3] - previous[int(n_executed) : int(n_executed) + overlap, :3]
    return float(np.mean(np.sum(delta**2, axis=-1)))
