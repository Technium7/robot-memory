"""Protocol for online adaptation under object-color shift.

The five tasks are the held-out tasks fixed before the robustness screen:
the first holdout task in each frozen tier, then the next holdout tasks
with a new manipulation family. Push-wall is only the screen diagnostic.
Screen success rates are not an input. The three colors are the unseen
object colors. Checkpoints count attempted episodes. The acquisition seeds
are the existing 0, 1, and 2. PCA-8 is the default. The 960-D repeat is
Ours-Continual, the online comparison that shows whether compression
changes adaptation.

The success threshold used for "attempts required" is 0.5. It was fixed
before any adaptation rollout.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from robot_memory.continual import ACQUISITION_SEEDS

TASKS = (
    "plate-slide-v3",
    "handle-pull-v3",
    "reach-v3",
    "sweep-into-v3",
    "drawer-open-v3",
)
OBJECT_COLORS = ("object_cyan", "object_magenta", "object_orange")
CHECKPOINTS = (0, 5, 10, 25, 50, 100)
ATTEMPTS = 100
EVAL_EPISODES = 30
SEEDS = ACQUISITION_SEEDS
CAPACITY = 150
EVICTION = "fifo"
SUCCESS_THRESHOLD = 0.5
PCA_METHODS = (
    "base",
    "ours_frozen",
    "ours_continual",
    "ours_target_only",
    "rts_frozen",
    "rts_continual",
)
REPEAT_960 = "ours_960d_continual"
METHODS = PCA_METHODS + (REPEAT_960,)
ADAPTING = (
    "ours_continual",
    "ours_target_only",
    "rts_continual",
    REPEAT_960,
)
FROZEN = ("base", "ours_frozen", "rts_frozen")


def adapting(method: str) -> bool:
    if method not in METHODS:
        raise ValueError(f"unknown adaptation method {method!r}")
    return method in ADAPTING


def representation(method: str) -> str | None:
    """Retrieval key for one method. Base has no memory."""
    if method not in METHODS:
        raise ValueError(f"unknown adaptation method {method!r}")
    if method == "base" or method == "ours_target_only":
        return None if method == "base" else "pca8"
    if method == REPEAT_960 or method.startswith("rts_"):
        return "full_h"
    return "pca8"


def acquisition_sequence(pool_ids: Sequence[str], blocked: set[str], seed: int, n: int = ATTEMPTS) -> list[str]:
    """One seeded order, shared by every method that uses this seed."""
    remaining = [str(episode_id) for episode_id in pool_ids if str(episode_id) not in blocked]
    if len(remaining) < int(n):
        raise ValueError(f"need {n} acquisition episodes, have {len(remaining)}")
    order = np.random.default_rng(int(seed)).permutation(len(remaining))
    return [remaining[int(index)] for index in order[: int(n)]]


def learning_curve_auc(rates: Sequence[float], attempts: Sequence[int] = CHECKPOINTS) -> float:
    """Trapezoid over attempted episodes, divided by the attempt span."""
    if len(rates) != len(attempts):
        raise ValueError("the learning curve needs one rate per checkpoint")
    if list(attempts) != list(CHECKPOINTS):
        raise ValueError(f"checkpoints must be {CHECKPOINTS}")
    area = 0.0
    for index in range(len(attempts) - 1):
        width = int(attempts[index + 1]) - int(attempts[index])
        area += width * (float(rates[index]) + float(rates[index + 1])) / 2.0
    span = int(attempts[-1]) - int(attempts[0])
    if span <= 0:
        raise ValueError("checkpoints must advance")
    return area / span


def attempts_to_threshold(
    rates: Sequence[float],
    attempts: Sequence[int] = CHECKPOINTS,
    threshold: float = SUCCESS_THRESHOLD,
) -> int | None:
    """Smallest checkpoint whose success reaches the predefined threshold."""
    for attempts_done, rate in zip(attempts, rates, strict=True):
        if float(rate) >= float(threshold):
            return int(attempts_done)
    return None


def memory_occupancy(rows: Sequence[tuple[str, str]], source_ids: set[str]) -> dict[str, int]:
    """Count source and target episodes once each."""
    source = 0
    target = 0
    seen: set[str] = set()
    for episode_id, policy in rows:
        episode_id = str(episode_id)
        if episode_id in seen:
            continue
        seen.add(episode_id)
        if policy == "expert" or episode_id in source_ids:
            source += 1
        elif policy == "memory":
            target += 1
        else:
            raise ValueError(f"unknown acquisition policy {policy!r}")
    return {"n_source": source, "n_target": target, "n_episodes": source + target}


def source_ids_removed(before: set[str], after: set[str], source_ids: set[str]) -> list[str]:
    return sorted((before - after) & set(source_ids))


def seeded_source_ids(episode_ids: Sequence[str] | None) -> set[str]:
    """Expert episodes that were placed in the bank.

    Target-only memory starts empty. Its acquisition sequence still avoids the
    source demonstration ids, but those ids were never stored, so their
    absence is not an eviction.
    """
    if not episode_ids:
        return set()
    return {str(episode_id) for episode_id in episode_ids}
