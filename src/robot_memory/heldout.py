"""Held-out task rules for cross-task memory retrieval.

Memory-held-out: the evaluated task may appear in compressor training, and
its own memories are removed from the bank.

Strict task-held-out: the evaluated task appears in neither compressor
training nor the memory bank. Oracle retrieval does not use a compressor, so
a bank with the task removed already meets the bank side of both rules.
"""

from __future__ import annotations

from typing import Sequence

DIAGNOSTIC_TASKS = (
    "stick-push-v3",
    "sweep-into-v3",
    "hand-insert-v3",
    "pick-place-wall-v3",
    "coffee-push-v3",
    "assembly-v3",
    "plate-slide-v3",
    "peg-insert-side-v3",
)

# Opposite-direction pairs called out by the held-out borrow maps.
TWIN_PAIRS = (
    ("coffee-push-v3", "coffee-pull-v3"),
    ("assembly-v3", "disassemble-v3"),
    ("plate-slide-v3", "plate-slide-back-v3"),
    ("stick-push-v3", "stick-pull-v3"),
)

PROTOCOLS = ("memory-held-out", "strict")


def twin_of(task: str) -> str | None:
    for left, right in TWIN_PAIRS:
        if task == left:
            return right
        if task == right:
            return left
    return None


def assert_protocol(protocol: str, query_task: str, training_tasks: Sequence[str] | None) -> None:
    """Reject a query the requested protocol does not allow."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"protocol must be one of {PROTOCOLS}, got {protocol!r}")
    if protocol == "memory-held-out":
        return
    if training_tasks is None:
        raise ValueError("strict task-held-out requires the compressor training task list")
    if query_task in set(training_tasks):
        raise ValueError(
            f"{query_task} is in compressor training, so it is not a strict task-held-out query"
        )


def candidate_mask(
    task_ids: Sequence[str],
    query_task: str,
    *,
    same_task: bool,
    episode_ids: Sequence[str] | None = None,
    query_episode: str | None = None,
) -> list[bool]:
    """Bank rows a query is allowed to retrieve.

    Cross-task search drops every row from ``query_task``. Same-task search
    keeps that task and drops the query episode, so a window cannot match
    itself or an overlapping slice of the same demonstration.
    """
    if same_task and (episode_ids is None or query_episode is None):
        raise ValueError("same-task retrieval must exclude the query episode")
    if episode_ids is not None and len(episode_ids) != len(task_ids):
        raise ValueError("episode ids and task ids have different lengths")
    allowed: list[bool] = []
    for index, task in enumerate(task_ids):
        if same_task:
            keep = task == query_task and episode_ids[index] != query_episode
        else:
            keep = task != query_task
        allowed.append(bool(keep))
    if not any(allowed):
        raise ValueError(f"no memory rows remain for query task {query_task} (same_task={same_task})")
    return allowed
