"""Summarize task surveys and compare paired episodes."""

from __future__ import annotations

import math
from typing import Any

from robot_memory.scene import positions_vary


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Return the Wilson confidence interval for a success rate."""
    if total < 1:
        raise ValueError("total must be positive")
    if not 0 <= successes <= total:
        raise ValueError(f"successes must be in [0, {total}], got {successes}")
    rate = successes / total
    denominator = 1 + z**2 / total
    center = (rate + z**2 / (2 * total)) / denominator
    margin = z * math.sqrt(rate * (1 - rate) / total + z**2 / (4 * total**2)) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def paired_comparison(control: dict[Any, bool], treatment: dict[Any, bool]) -> dict[str, Any]:
    """Compare outcomes on shared episode keys with an exact sign test.

    Only episodes whose outcome changed carry information, so the p-value uses
    the gained and lost counts. It is two-sided.
    """
    shared = sorted(set(control) & set(treatment), key=str)
    gained = sum(treatment[key] and not control[key] for key in shared)
    lost = sum(control[key] and not treatment[key] for key in shared)
    changed = gained + lost
    tail = sum(math.comb(changed, k) for k in range(min(gained, lost) + 1)) / 2**changed
    return {
        "episodes": len(shared),
        "control_successes": sum(control[key] for key in shared),
        "treatment_successes": sum(treatment[key] for key in shared),
        "gained": gained,
        "lost": lost,
        "p_value": min(1.0, 2 * tail),
    }


def summarize_task(
    task: str,
    records: list[dict[str, Any]],
    *,
    min_rate: float = 0.2,
    max_rate: float = 0.8,
    min_expert_rate: float = 0.8,
) -> dict[str, Any]:
    """Summarize one task and say whether steering could show a gain on it."""
    episodes = [record for record in records if record["kind"] == "episode"]
    experts = [record for record in records if record["kind"] == "expert"]
    if not episodes:
        raise ValueError(f"no episodes recorded for {task}")
    successes = sum(record["success"] for record in episodes)
    rate = successes / len(episodes)
    low, high = wilson_interval(successes, len(episodes))
    expert_rate = sum(record["success"] for record in experts) / len(experts) if experts else None
    scenes_vary = positions_vary([record["scene"] for record in experts])
    if rate < min_rate:
        category = "too_hard"
    elif rate > max_rate:
        category = "too_easy"
    else:
        category = "mid_range"
    return {
        "task": task,
        "episodes": len(episodes),
        "successes": successes,
        "success_rate": rate,
        "ci95_low": low,
        "ci95_high": high,
        "category": category,
        "expert_success_rate": expert_rate,
        "scenes_vary": scenes_vary,
        "candidate": (
            category == "mid_range"
            and expert_rate is not None
            and expert_rate >= min_expert_rate
            and scenes_vary is True
        ),
        "mean_steps": sum(record["n_steps"] for record in episodes) / len(episodes),
        "mean_expert_steps": sum(record["n_steps"] for record in experts) / len(experts) if experts else None,
        "mean_wall_s": sum(record["wall_s"] for record in episodes) / len(episodes),
    }
