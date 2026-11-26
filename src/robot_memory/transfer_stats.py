"""Paired success comparisons for cross-task transfer runs."""

from __future__ import annotations

import math
from collections.abc import Sequence


def paired_counts(base: Sequence[bool], other: Sequence[bool]) -> dict[str, int]:
    """Count rescues and losses on paired episodes."""
    if len(base) != len(other):
        raise ValueError(f"paired sequences differ in length: {len(base)} vs {len(other)}")
    rescued = lost = both = neither = 0
    for left, right in zip(base, other, strict=True):
        if (not left) and right:
            rescued += 1
        elif left and (not right):
            lost += 1
        elif left and right:
            both += 1
        else:
            neither += 1
    return {"rescued": rescued, "lost": lost, "both": both, "neither": neither, "n": len(base)}


def mcnemar_pvalue(rescued: int, lost: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pairs."""
    discordant = int(rescued) + int(lost)
    if discordant == 0:
        return 1.0
    # Sum of Binomial(n, 1/2) tails, without doubling the center point.
    center = discordant / 2
    observed = min(int(rescued), int(lost))
    tail = sum(_binom_pmf(discordant, k) for k in range(0, observed + 1))
    if observed == center:
        return 1.0
    return min(1.0, 2.0 * tail)


def _binom_pmf(n: int, k: int) -> float:
    return math.comb(n, k) / (2**n)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n < 1:
        raise ValueError("Wilson interval needs at least one episode")
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def task_bootstrap_macro(
    task_successes: Sequence[Sequence[bool]],
    *,
    draws: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """Bootstrap episodes inside each task, then average the task rates.

    The interval is over the macro-average. Tasks are not dropped.
    """
    import numpy as np

    if draws < 1:
        raise ValueError(f"draws must be positive, got {draws}")
    rates = []
    generator = np.random.default_rng(seed)
    task_arrays = [np.asarray(list(task), dtype=np.float64) for task in task_successes]
    if any(array.size < 1 for array in task_arrays):
        raise ValueError("every task needs at least one episode")
    point = float(np.mean([array.mean() for array in task_arrays]))
    samples = np.empty(draws, dtype=np.float64)
    for draw in range(draws):
        task_rates = []
        for array in task_arrays:
            pick = generator.integers(0, array.size, size=array.size)
            task_rates.append(float(array[pick].mean()))
        samples[draw] = float(np.mean(task_rates))
    low, high = np.quantile(samples, [0.025, 0.975])
    rates.append(point)
    return {
        "macro": point,
        "ci_low": float(low),
        "ci_high": float(high),
        "draws": float(draws),
        "n_tasks": float(len(task_arrays)),
    }
