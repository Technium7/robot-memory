"""Continual memory accumulation for a frozen SmolVLA.

The policy and the EMA compressor stay frozen. Adaptation is the memory
bank: which successful episodes it contains, which of those a query may
retrieve, and whether steering is allowed to fire. New windows are embedded
with the existing compressor. The EMA mean is an input, never refit.

Few-shot banks are nested prefixes of one seeded episode order, cut from the
published shared bank. Evaluation episodes are not eligible for insertion.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor

from robot_memory.adaptive_steering import steering_exponent
from robot_memory.broad_protocol import ARMS, RESERVED_DIAGNOSTIC_OFFSET
from robot_memory.flow_steering import action_chunk, guided_velocity
from robot_memory.heldout import DIAGNOSTIC_TASKS
from robot_memory.memory_bank import nested_episode_sets
from robot_memory.shared_memory import subset_bank
from robot_memory.task_roster import EVAL_TASKS

FEW_SHOT_SIZES = (0, 1, 3, 5, 10, 20, 50)
ACQUISITION_SEEDS = (0, 1, 2)
SCREEN_EPISODES = 30
PRIMARY_NEW_EPISODES = 5
NEW_EPISODE_BUDGETS = (1, 5, 10)
SEQUENTIAL_CHECKPOINTS = (0, 1, 3, 5, 10)
FIXED_EXPONENT_CANDIDATES = (0.25, 0.5, 1.0)
CHUNK_SIZE = 50
REPLAN_INTERVAL = 20
STEER_PREFIX = 5
VISUAL_SHORTLIST = 50
MEMORY_WEIGHT = 0.5
FLOW_STEPS = 10

# Locked before any few-shot run. The categories come from the published
# replan-20 table, not from a new learning curve.
ADDITIONAL_FEW_SHOT_TASKS = (
    "soccer-v3",
    "door-lock-v3",
    "hammer-v3",
    "shelf-place-v3",
    "handle-pull-side-v3",
)

# Structural families. Membership is the proposed sequence, a shared object,
# or an existing name pair. It is not a measured transfer gain.
STRUCTURAL_FAMILIES = (
    ("push-v3", "push-wall-v3", "push-back-v3", "sweep-v3", "sweep-into-v3", "stick-push-v3", "stick-pull-v3"),
    (
        "hand-insert-v3",
        "peg-insert-side-v3",
        "peg-unplug-side-v3",
        "assembly-v3",
        "disassemble-v3",
        "pick-place-wall-v3",
        "pick-place-v3",
    ),
    ("plate-slide-v3", "plate-slide-back-v3"),
    ("coffee-push-v3", "coffee-pull-v3"),
    ("handle-pull-v3", "handle-pull-side-v3"),
)

TASK_SEQUENCES = {
    "A_translation": ("push-v3", "push-wall-v3", "sweep-v3", "sweep-into-v3", "stick-push-v3"),
    "B_precision": ("hand-insert-v3", "peg-insert-side-v3", "assembly-v3", "pick-place-wall-v3"),
    "C_heterogeneous": ("push-v3", "hammer-v3", "drawer-open-v3", "soccer-v3", "peg-insert-side-v3"),
}

RETRIEVAL_METHODS = ("bounded_intention", "short_prefix_top1", "original_ema")
FEW_SHOT_CONDITIONS = ("B", "T", "C", "TC", "R", "S")
EVICTION_STRATEGIES = ("fifo", "task_balanced", "random", "diversity")
MEMORY_GATES = ("G0", "G1", "G2", "G3", "G4", "G5")
ACQUISITION_POLICIES = ("expert", "vla", "memory", "hybrid")


def diagnostic_tasks() -> tuple[str, ...]:
    return DIAGNOSTIC_TASKS


def few_shot_roster(extended: bool) -> tuple[str, ...]:
    """Diagnostic tasks, optionally followed by the locked additional roster."""
    if not extended:
        return DIAGNOSTIC_TASKS
    overlap = [task for task in ADDITIONAL_FEW_SHOT_TASKS if task in DIAGNOSTIC_TASKS]
    if overlap:
        raise AssertionError(f"additional few-shot tasks overlap the diagnostic set: {overlap}")
    missing = [task for task in ADDITIONAL_FEW_SHOT_TASKS if task not in EVAL_TASKS]
    if missing:
        raise AssertionError(f"additional few-shot tasks are outside the 35-task bank: {missing}")
    return DIAGNOSTIC_TASKS + ADDITIONAL_FEW_SHOT_TASKS


def related_sources(task: str) -> tuple[str, ...]:
    """Other tasks in the predefined structural family. Empty when none exist."""
    for family in STRUCTURAL_FAMILIES:
        if task in family:
            return tuple(other for other in family if other != task)
    return ()


def unrelated_sources(task: str, roster: Sequence[str] = EVAL_TASKS) -> tuple[str, ...]:
    """Bank tasks outside the target and its predefined related family."""
    blocked = {task, *related_sources(task)}
    return tuple(other for other in roster if other not in blocked)


def task_orders(sequence: str, seeds: Sequence[int] = (0, 1)) -> dict[str, tuple[str, ...]]:
    """Forward, reverse, and seeded permutations of one proposed sequence."""
    if sequence not in TASK_SEQUENCES:
        raise KeyError(f"unknown task sequence {sequence!r}")
    tasks = TASK_SEQUENCES[sequence]
    orders = {"forward": tasks, "reverse": tuple(reversed(tasks))}
    for seed in seeds:
        generator = np.random.default_rng(int(seed))
        permutation = generator.permutation(len(tasks))
        orders[f"seed{int(seed)}"] = tuple(tasks[int(index)] for index in permutation)
    return orders


def select_fixed_exponent(mean_success: dict[float, float]) -> float:
    """Freeze one task-independent exponent from development-task means.

    The candidates are ``0.25``, ``0.5``, and ``1``. The highest mean wins.
    A tie keeps the smaller exponent. This rule does not read the target
    task's final success.
    """
    expected = set(FIXED_EXPONENT_CANDIDATES)
    if set(mean_success) != expected:
        raise ValueError(f"exponent comparison must cover {sorted(expected)}, got {sorted(mean_success)}")
    for value in mean_success.values():
        if not np.isfinite(value):
            raise ValueError("development success means must be finite")
    return min(expected, key=lambda exponent: (-float(mean_success[exponent]), float(exponent)))


def shortlist_size(n_windows: int, requested: int = VISUAL_SHORTLIST) -> int:
    """Use every eligible window when the bank is smaller than the shortlist."""
    if n_windows < 0 or requested < 1:
        raise ValueError(f"shortlist needs a non-negative bank and a positive request, got {n_windows}, {requested}")
    if n_windows < 1:
        return 0
    return min(int(requested), int(n_windows))


def adaptive_shortlist(n_windows: int, rho: float, cap: int = VISUAL_SHORTLIST) -> int:
    """``min(cap, max(1, ceil(rho * N_w)))`` eligible windows.

    A small bank keeps a small candidate set. A large bank stops at ``cap``.
    """
    if int(n_windows) < 0 or int(cap) < 1:
        raise ValueError(f"adaptive shortlist needs a non-negative bank and a positive cap, got {n_windows}, {cap}")
    if int(n_windows) < 1:
        return 0
    if not 0.0 < float(rho) <= 1.0:
        raise ValueError(f"shortlist fraction must be in (0, 1], got {rho}")
    return min(int(cap), max(1, math.ceil(float(rho) * int(n_windows))))


def _parameter_token(value: float) -> str:
    return f"{float(value):.4f}".rstrip("0").rstrip(".").replace(".", "p")


FIXED_SHORTLISTS = (1, 3, 5, 10, 20, 50)
ADAPTIVE_RHOS = (0.01, 0.05, 0.1, 0.2)
SIMILARITY_DELTAS = (0.005, 0.01, 0.02, 0.05)
SIMILARITY_CAP = 50
SCREEN_TARGET_SIZES = (1, 5, 20)
DUAL_POOL_ALLOCATIONS = ((5, 45), (10, 40), (25, 25), (40, 10), (45, 5))
DIVERSITY_LAYOUTS = ((2, 50), (5, 20), (10, 10), (20, 5))
PRIOR_BUDGETS = (0, 1, 3, 5, 10, 20, 50)
FIXED_SHORTLIST_METHODS = {f"K{int(k)}": int(k) for k in FIXED_SHORTLISTS}
ADAPTIVE_SHORTLIST_METHODS = {f"KA_{_parameter_token(rho)}": float(rho) for rho in ADAPTIVE_RHOS}
SIMILARITY_SHORTLIST_METHODS = {f"KS_{_parameter_token(delta)}": float(delta) for delta in SIMILARITY_DELTAS}
TOP1_SHORTLIST_METHODS = ("short_prefix_top1", "K1")


def is_retrieval_method(method: str) -> bool:
    """True for the published arms and the small-bank shortlist variants."""
    return method in {
        *RETRIEVAL_METHODS,
        *FIXED_SHORTLIST_METHODS,
        *ADAPTIVE_SHORTLIST_METHODS,
        *SIMILARITY_SHORTLIST_METHODS,
    }


def _finish_arm(arm: dict[str, Any], method: str, n_windows: int) -> dict[str, Any]:
    arm["method"] = method
    arm["empty_bank"] = False
    arm.setdefault("cosine_scaled_exponent", False)
    arm.setdefault("similarity_delta", None)
    arm["n_eligible"] = int(n_windows)
    if int(arm["replan"]) != REPLAN_INTERVAL:
        raise AssertionError(f"{method} changed the matched replan interval")
    return arm


def retrieval_arm(method: str, n_windows: int) -> dict[str, Any]:
    """Arm dict consumed by the existing steerer. An empty bank is unsteered.

    ``bounded_intention`` and ``K50`` are the current realistic method: visual
    top-50, five-step direction reranking, prefix 5, weight 0.5, replan 20.
    ``K1`` and ``short_prefix_top1`` are cosine top-1 at that same prefix and
    weight. ``K3`` through ``K20`` use the same reranking with a smaller
    shortlist. ``KA_*`` sets the shortlist from the bank size. ``KS_*`` keeps
    memories close to the best prefix cosine, then applies the same reranking.
    ``original_ema`` is the historical full-chunk top-1 reference, weight 1,
    with the cosine-scaled exponent. Replan stays 20 so that reference is not
    mixed with a different control interval.
    """
    if not is_retrieval_method(method):
        raise KeyError(f"unknown retrieval method {method!r}")
    if n_windows < 1:
        arm = dict(ARMS["B20"])
        arm["method"] = method
        arm["empty_bank"] = True
        arm["cosine_scaled_exponent"] = False
        arm["similarity_delta"] = None
        arm["n_eligible"] = 0
        return arm
    if method in {"bounded_intention", "K50"} or method in FIXED_SHORTLIST_METHODS and method not in TOP1_SHORTLIST_METHODS:
        requested = 50 if method in {"bounded_intention", "K50"} else FIXED_SHORTLIST_METHODS[method]
        arm = dict(ARMS["I20"])
        arm["candidate_m"] = shortlist_size(n_windows, requested)
        arm["requested_k"] = int(requested)
        return _finish_arm(arm, method, n_windows)
    if method in ADAPTIVE_SHORTLIST_METHODS:
        arm = dict(ARMS["I20"])
        rho = ADAPTIVE_SHORTLIST_METHODS[method]
        arm["candidate_m"] = adaptive_shortlist(n_windows, rho)
        arm["shortlist_rho"] = float(rho)
        arm["requested_k"] = int(arm["candidate_m"])
        return _finish_arm(arm, method, n_windows)
    if method in SIMILARITY_SHORTLIST_METHODS:
        arm = dict(ARMS["I20"])
        arm["candidate_m"] = int(n_windows)
        arm["requested_k"] = int(n_windows)
        arm["similarity_delta"] = float(SIMILARITY_SHORTLIST_METHODS[method])
        arm["similarity_cap"] = SIMILARITY_CAP
        return _finish_arm(arm, method, n_windows)
    if method in TOP1_SHORTLIST_METHODS:
        arm = dict(ARMS["T20"])
        arm["candidate_m"] = 1
        arm["requested_k"] = 1
        return _finish_arm(arm, method, n_windows)
    arm = dict(ARMS["T20"])
    arm["prefix"] = CHUNK_SIZE
    arm["memory_scale"] = 1.0
    arm["duty_cycle"] = 1.0
    arm["cosine_scaled_exponent"] = True
    arm["candidate_m"] = 1
    arm["requested_k"] = 1
    return _finish_arm(arm, method, n_windows)


def cosine_scaled_exponent(success_rate: float) -> Any:
    """Historical EMA exponent ``clip(r / cosine, 0.05, 4)``."""

    def exponent(cosine: float, rate: float = float(success_rate)) -> float:
        return steering_exponent(rate, cosine)

    return exponent


def episodes_in_order(bank: dict[str, Any], task: str | None = None) -> list[str]:
    """Unique episode ids in first-seen bank order, optionally for one task."""
    if "task_id" not in bank:
        raise ValueError("continual banks require a task id on every window")
    ordered: list[str] = []
    seen: set[str] = set()
    owners: dict[str, str] = {}
    for episode_id, task_id in zip(bank["episode_id"], bank["task_id"], strict=True):
        episode = str(episode_id)
        owner = str(task_id)
        previous = owners.get(episode)
        if previous is not None and previous != owner:
            raise ValueError(f"{episode} belongs to both {previous} and {owner}")
        owners[episode] = owner
        if task is not None and owner != task:
            continue
        if episode in seen:
            continue
        seen.add(episode)
        ordered.append(episode)
    return ordered


def episodes_by_task(bank: dict[str, Any]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for task in dict.fromkeys(str(value) for value in bank["task_id"]):
        grouped[task] = episodes_in_order(bank, task)
    return grouped


def nested_memory_episodes(episode_ids: Sequence[str], sizes: Sequence[int], seed: int) -> dict[int, list[str]]:
    """Nested prefixes of one seeded order, including an empty bank at 0.

    ``M_1 ⊂ M_3 ⊂ ... ⊂ M_50``. Size 0 is empty and is a subset of every
    larger draw from the same seed.
    """
    ordered = [str(episode_id) for episode_id in episode_ids]
    chosen = [int(size) for size in sizes]
    if len(set(chosen)) != len(chosen):
        raise ValueError(f"memory sizes must be unique, got {chosen}")
    if any(size < 0 for size in chosen):
        raise ValueError(f"memory sizes must be non-negative, got {chosen}")
    positive = [size for size in chosen if size > 0]
    drawn = nested_episode_sets(ordered, positive, int(seed)) if positive else {}
    sets = {0: [], **{size: list(drawn[str(size)]) for size in positive}}
    for smaller, larger in zip(sorted(chosen), sorted(chosen)[1:], strict=False):
        if not set(sets[smaller]) <= set(sets[larger]):
            raise AssertionError("few-shot memory sets are not nested")
    return {size: sets[size] for size in chosen}


def _pool(by_task: dict[str, list[str]], tasks: Sequence[str]) -> list[str]:
    pool: list[str] = []
    seen: set[str] = set()
    for task in tasks:
        for episode_id in by_task.get(str(task), []):
            if episode_id in seen:
                continue
            seen.add(episode_id)
            pool.append(episode_id)
    return pool


def match_source_pools(
    related: Sequence[str],
    unrelated: Sequence[str],
    seed: int,
) -> tuple[list[str], list[str]]:
    """Draw the same number of related and unrelated source episodes.

    The count is the smaller pool. A pool that is already that size contributes
    every episode. The draw is a prefix of one seeded permutation.
    """
    related_ids = list(dict.fromkeys(str(episode_id) for episode_id in related))
    unrelated_ids = list(dict.fromkeys(str(episode_id) for episode_id in unrelated))
    count = min(len(related_ids), len(unrelated_ids))
    if count < 1:
        return [], []
    related_draw = nested_episode_sets(related_ids, [count], int(seed))[str(count)]
    unrelated_draw = nested_episode_sets(unrelated_ids, [count], int(seed) + 1)[str(count)]
    if len(related_draw) != len(unrelated_draw):
        raise AssertionError("related and unrelated source draws have different sizes")
    return list(related_draw), list(unrelated_draw)


def condition_episodes(
    bank: dict[str, Any],
    *,
    condition: str,
    target_task: str,
    size: int,
    seed: int,
    acquired_tasks: Sequence[str] | None = None,
    acquired_episodes: Mapping[str, Sequence[str]] | None = None,
) -> list[str]:
    """Episode ids for one few-shot or sequential memory condition.

    ``acquired_tasks is None`` uses every other task in ``bank``. That is the
    published prior bank. Passing task names alone would expose every
    published episode of those tasks, so a sequential stage must also pass
    ``acquired_episodes``: the episode ids actually acquired, not the rest of
    the task pool.
    """
    if condition not in FEW_SHOT_CONDITIONS:
        raise KeyError(f"unknown memory condition {condition!r}")
    if int(size) < 0:
        raise ValueError(f"memory size must be non-negative, got {size}")
    if acquired_tasks is not None and acquired_episodes is None:
        raise ValueError(
            "acquired_tasks would expose every published episode of those tasks; "
            "pass acquired_episodes with the episode ids actually acquired"
        )
    if acquired_episodes is not None and acquired_tasks is None:
        raise ValueError("acquired_episodes requires acquired_tasks")
    by_task = episodes_by_task(bank)
    if acquired_episodes is not None:
        allowed_tasks = {str(task) for task in acquired_tasks or ()}
        allowed_tasks.add(str(target_task))
        unknown_tasks = [str(task) for task in acquired_episodes if str(task) not in allowed_tasks]
        if unknown_tasks:
            raise ValueError(f"acquired episodes name tasks outside this stage: {unknown_tasks}")
        restricted = {task: list(episodes) for task, episodes in by_task.items()}
        for task, episode_ids in acquired_episodes.items():
            listed = [str(episode_id) for episode_id in episode_ids]
            if len(listed) != len(set(listed)):
                raise ValueError(f"{task} repeats an acquired episode")
            published = set(by_task.get(str(task), []))
            missing = [episode_id for episode_id in listed if episode_id not in published]
            if missing:
                raise ValueError(f"{task} acquired episodes are not in the bank: {missing[:3]}")
            restricted[str(task)] = listed
        by_task = restricted
    if target_task not in by_task and int(size) > 0 and condition in {"T", "TC", "R", "S"}:
        raise ValueError(f"{target_task} has no episodes from which to draw {size}")
    target_pool = by_task.get(target_task, [])
    target = [] if int(size) == 0 else nested_memory_episodes(target_pool, [int(size)], int(seed))[int(size)]
    if condition == "B":
        if int(size) != 0:
            raise ValueError("B is the empty bank and has no target episodes")
        return []
    if acquired_tasks is None:
        cross_tasks = [task for task in by_task if task != target_task]
    else:
        cross_tasks = [str(task) for task in acquired_tasks if str(task) != target_task]
    cross = _pool(by_task, cross_tasks)
    if condition == "T":
        return list(target)
    if condition == "C":
        if int(size) != 0:
            raise ValueError("C contains no target-task episodes; TC is the sized combination")
        return list(cross)
    if condition == "TC":
        return list(dict.fromkeys([*cross, *target]))
    related_tasks = related_sources(target_task)
    if acquired_tasks is not None:
        acquired = {str(task) for task in acquired_tasks}
        related_tasks = tuple(task for task in related_tasks if task in acquired)
    if not related_tasks:
        raise ValueError(f"{target_task} has no predefined related sources for condition {condition}")
    universe = list(acquired_tasks) if acquired_tasks is not None else list(by_task)
    unrelated_tasks = [task for task in universe if task != target_task and task not in related_tasks]
    related_draw, unrelated_draw = match_source_pools(
        _pool(by_task, related_tasks),
        _pool(by_task, unrelated_tasks),
        int(seed),
    )
    if not related_draw or not unrelated_draw:
        raise ValueError(f"cannot match related and unrelated source sizes for {target_task}")
    source = related_draw if condition == "S" else unrelated_draw
    return list(dict.fromkeys([*source, *target]))


def materialize_condition(bank: dict[str, Any], episode_ids: Sequence[str]) -> dict[str, Any]:
    """Slice the frozen bank. An empty id list is an empty steerable bank."""
    if not episode_ids:
        width = int(bank["z"].shape[-1])
        chunk = int(bank["action_chunk"].shape[1])
        action_dim = int(bank["action_chunk"].shape[-1])
        empty = {
            "z": bank["z"].new_zeros((0, width)),
            "action_chunk": bank["action_chunk"].new_zeros((0, chunk, action_dim)),
            "timestep": np.zeros((0,), dtype=np.int32),
            "episode_id": [],
            "task_id": [],
        }
        if "action_chunk_clipped" in bank:
            empty["action_chunk_clipped"] = bank["action_chunk_clipped"].new_zeros((0, chunk, action_dim))
        return empty
    sliced = subset_bank(bank, list(episode_ids))
    if "action_chunk_clipped" in bank:
        index = [row for row, episode_id in enumerate(bank["episode_id"]) if episode_id in set(episode_ids)]
        sliced["action_chunk_clipped"] = bank["action_chunk_clipped"][index]
    return sliced


def assert_episode_roles_disjoint(memory_ids: Sequence[str], evaluation_ids: Sequence[str]) -> None:
    overlap = set(memory_ids) & set(evaluation_ids)
    if overlap:
        raise AssertionError(f"evaluation episodes are in the memory bank: {sorted(overlap)[:4]}")


def assert_slice_is_screen(task: str, offset: int, *, allow_reserved: bool = False) -> None:
    """Keep every diagnostic episode after the 30-episode screen unused.

    ``online_eval[0:30]`` is the screen. The rest, including the previously
    reserved ``[60:100]`` tail, stays untouched until the procedure is frozen.
    """
    if task in DIAGNOSTIC_TASKS and int(offset) >= SCREEN_EPISODES and not allow_reserved:
        raise ValueError(
            f"{task} offset {offset} leaves the {SCREEN_EPISODES}-episode screen and reaches "
            f"online_eval[{SCREEN_EPISODES}:100], including the reserved [{RESERVED_DIAGNOSTIC_OFFSET}:100] tail"
        )


def executed_actions_from_plans(plans: Sequence[Tensor], replan: int, n_executed: int) -> Tensor:
    """Concatenate the actions actually sent to the environment.

    Each plan contributes at most ``replan`` actions. The unused tail of a
    generated chunk is dropped, including when the episode ends mid-prefix.
    """
    if int(replan) < 1:
        raise ValueError(f"replan must be positive, got {replan}")
    if int(n_executed) < 1:
        raise ValueError(f"executed length must be positive, got {n_executed}")
    pieces = []
    remaining = int(n_executed)
    for plan in plans:
        if remaining <= 0:
            break
        if plan.ndim != 2 or plan.shape[0] < 1:
            raise ValueError(f"a plan must be (time, dim), got {tuple(plan.shape)}")
        take = min(int(replan), remaining, int(plan.shape[0]))
        pieces.append(plan[:take])
        remaining -= take
    if remaining != 0:
        raise ValueError(f"plans cover {int(n_executed) - remaining} of {n_executed} executed actions")
    executed = torch.cat(pieces, dim=0)
    if executed.shape[0] != int(n_executed):
        raise AssertionError("executed stream length does not match the episode")
    return executed


def build_executed_windows(
    actions: Tensor,
    embeddings: Tensor,
    embedding_times: Sequence[int],
    *,
    chunk_size: int = CHUNK_SIZE,
    replan: int = REPLAN_INTERVAL,
    boundaries_only: bool,
) -> list[dict[str, Any]]:
    """Windows whose action chunk is the executed stream from that observation.

    The embedding at time ``t`` is the observation immediately before action
    ``t``. A later window inside the same replan cannot reuse the embedding
    from the replan boundary.
    """
    if actions.ndim != 2:
        raise ValueError(f"executed actions must be (time, dim), got {tuple(actions.shape)}")
    if embeddings.ndim != 2:
        raise ValueError(f"embeddings must be (n, dim), got {tuple(embeddings.shape)}")
    if embeddings.shape[0] != len(embedding_times):
        raise ValueError("embeddings and embedding times have different lengths")
    if int(chunk_size) < 1 or int(replan) < 1:
        raise ValueError("chunk size and replan must be positive")
    by_time: dict[int, Tensor] = {}
    for index, time in enumerate(embedding_times):
        stamp = int(time)
        if stamp in by_time:
            raise ValueError(f"duplicate embedding at observation {stamp}")
        by_time[stamp] = embeddings[index]
    length = int(actions.shape[0])
    starts = list(range(0, length, int(replan))) if boundaries_only else list(range(length))
    if not starts:
        raise ValueError("executed episode has no action windows")
    windows = []
    for start in starts:
        if start not in by_time:
            raise ValueError(
                f"no embedding for observation {start}; refusing to attach a different observation"
            )
        windows.append(
            {
                "timestep": start,
                "observation_time": start,
                "z": by_time[start].detach().float().cpu(),
                "action_chunk": action_chunk(actions.detach().float().cpu(), start, int(chunk_size)),
                "replan_boundary": start % int(replan) == 0,
            }
        )
    return windows


def replan_span_windows(
    plans: Sequence[Tensor],
    embeddings: Tensor,
    n_executed: int,
    *,
    chunk_size: int = CHUNK_SIZE,
    replan: int = REPLAN_INTERVAL,
) -> list[dict[str, Any]]:
    """One window per replan: embed at ``t``, actions ``executed[t:t+chunk]``.

    The action chunk spans later replans. This is the closed-loop insertion
    format. The historical five-step autonomous prefix is unchanged.
    """
    executed = executed_actions_from_plans(plans, int(replan), int(n_executed))
    times = list(range(0, int(n_executed), int(replan)))
    if embeddings.ndim != 2 or embeddings.shape[0] != len(times):
        raise ValueError(
            f"need one embedding per replan boundary {times}, got {tuple(embeddings.shape)}"
        )
    if len(plans) != len(times):
        raise ValueError(f"plan count {len(plans)} does not match replan starts {len(times)}")
    return build_executed_windows(
        executed,
        embeddings,
        times,
        chunk_size=int(chunk_size),
        replan=int(replan),
        boundaries_only=True,
    )


def normalization_signature(mean: Sequence[float], std: Sequence[float]) -> str:
    payload = {
        "mean": [round(float(value), 8) for value in mean],
        "std": [round(float(value), 8) for value in std],
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def steered_weight(memory_weight: float, gate: float) -> float:
    """``w = g * lambda``. ``g = 0`` is the unsteered field."""
    weight = float(memory_weight)
    value = float(gate)
    if not 0.0 <= weight <= 1.0 or not np.isfinite(weight):
        raise ValueError(f"memory weight must be in [0, 1], got {memory_weight}")
    if not 0.0 <= value <= 1.0 or not np.isfinite(value):
        raise ValueError(f"gate must be in [0, 1], got {gate}")
    return weight * value


def continuous_confidence(features: dict[str, float | None]) -> float:
    """Mean of the unit-interval signals that are present.

    Direction is mapped from ``[-1, 1]``. Margins are used as provided and
    must already lie in ``[0, 1]``. Prefix cosine is not an input: its mass
    is too concentrated for an absolute threshold to be a confidence score.
    No usable signal abstains.
    """
    scores: list[float] = []
    direction = features.get("direction")
    if direction is not None:
        scores.append(float(np.clip((float(direction) + 1.0) / 2.0, 0.0, 1.0)))
    for key in ("direction_margin", "visual_margin", "agreement"):
        value = features.get(key)
        if value is None:
            continue
        number = float(value)
        if not 0.0 <= number <= 1.0:
            raise ValueError(f"{key} must be in [0, 1], got {value}")
        scores.append(number)
    if not scores:
        return 0.0
    return float(sum(scores) / len(scores))


def intervention_gate(rule: str, features: dict[str, float | None], thresholds: dict[str, float]) -> float:
    """Binary gates G0–G4 and the continuous gate G5. Values lie in ``[0, 1]``."""
    if rule not in MEMORY_GATES:
        raise KeyError(f"unknown memory gate {rule!r}")
    if rule == "G0":
        return 1.0
    if rule == "G5":
        return continuous_confidence(features)
    cosine = features.get("cosine")
    direction = features.get("direction")
    disagreement = features.get("disagreement")
    if rule == "G1":
        return 1.0 if cosine is not None and float(cosine) >= float(thresholds["cosine"]) else 0.0
    if rule == "G2":
        return 1.0 if direction is not None and float(direction) >= float(thresholds["direction"]) else 0.0
    if rule == "G3":
        first = intervention_gate("G1", features, thresholds)
        second = intervention_gate("G2", features, thresholds)
        return 1.0 if first == 1.0 and second == 1.0 else 0.0
    if rule == "G4":
        return 1.0 if disagreement is not None and float(disagreement) <= float(thresholds["disagreement"]) else 0.0
    raise AssertionError(rule)


def abstention_matches_unsteered(
    memory_weight: float,
    gate: float,
    v_base: Tensor,
    x_t: Tensor,
    prior: Tensor,
    time: Tensor,
    schedule: str,
) -> bool:
    """A closed gate reproduces the base velocity inside the existing mixer."""
    weight = steered_weight(memory_weight, gate)
    mixed = guided_velocity(v_base, x_t, prior, time, beta=1.0, schedule=schedule, memory_scale=weight)
    return bool(torch.equal(mixed, v_base))


def few_shot_jobs(
    tasks: Sequence[str],
    sizes: Sequence[int],
    seeds: Sequence[int],
    conditions: Sequence[str],
    methods: Sequence[str],
) -> list[dict[str, Any]]:
    """Screen jobs. The empty bank is one unsteered job per task.

    Cross-task-only banks do not depend on the target acquisition seed.
    Related and unrelated jobs are omitted when the target has no predefined
    related family.
    """
    jobs: list[dict[str, Any]] = []
    for task in tasks:
        for condition in conditions:
            if condition not in FEW_SHOT_CONDITIONS:
                raise KeyError(f"unknown memory condition {condition!r}")
            if condition in {"R", "S"} and not related_sources(task):
                continue
            if condition in {"B", "C"}:
                condition_sizes = (0,)
            elif condition in {"T", "TC"}:
                # Size 0 is the empty or cross-task bank, already covered by B and C.
                condition_sizes = tuple(int(size) for size in sizes if int(size) > 0)
            else:
                condition_sizes = tuple(int(size) for size in sizes)
            condition_seeds = (0,) if condition in {"B", "C"} else tuple(int(seed) for seed in seeds)
            condition_methods = ("unsteered",) if condition == "B" else tuple(methods)
            for method in condition_methods:
                if method != "unsteered" and not is_retrieval_method(method):
                    raise KeyError(f"unknown retrieval method {method!r}")
                for size in condition_sizes:
                    for seed in condition_seeds:
                        jobs.append(
                            {
                                "task": task,
                                "condition": condition,
                                "method": method,
                                "size": int(size),
                                "seed": int(seed),
                            }
                        )
    return jobs


def success_rate(flags: Sequence[bool]) -> float:
    if not flags:
        raise ValueError("success rate needs at least one episode")
    return float(sum(bool(flag) for flag in flags) / len(flags))


def rescued_and_lost(baseline: Sequence[bool], steered: Sequence[bool]) -> dict[str, int]:
    if len(baseline) != len(steered):
        raise ValueError("baseline and steered episodes are not paired")
    rescued = lost = 0
    for left, right in zip(baseline, steered, strict=True):
        if (not left) and right:
            rescued += 1
        elif left and (not right):
            lost += 1
    return {"rescued": rescued, "lost": lost, "n": len(baseline)}


def mean_episode_length(lengths: Sequence[float]) -> float:
    if not lengths:
        raise ValueError("episode length needs at least one episode")
    return float(np.mean(np.asarray(lengths, dtype=np.float64)))


def learning_curve_area(sizes: Sequence[float], rates: Sequence[float]) -> float:
    """Trapezoidal area. Later points may be lower than earlier points."""
    xs = [float(value) for value in sizes]
    ys = [float(value) for value in rates]
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("a learning curve needs at least two paired points")
    if any(xs[index] >= xs[index + 1] for index in range(len(xs) - 1)):
        raise ValueError("learning-curve sizes must strictly increase")
    area = 0.0
    for index in range(len(xs) - 1):
        area += (xs[index + 1] - xs[index]) * (ys[index] + ys[index + 1]) / 2.0
    return float(area)


def prior_contribution(shared_rate: float, target_only_rate: float) -> float:
    """``R_TC(N) - R_T(N)``. Negative means the previous tasks interfered."""
    return float(shared_rate) - float(target_only_rate)


def new_memory_contribution(shared_rate: float, prior_only_rate: float) -> float:
    """``R_TC(N) - R_C``. This is the gain from adding target memories to a prior bank."""
    return float(shared_rate) - float(prior_only_rate)


def retrieval_switching(episode_ids: Sequence[str]) -> float:
    """Fraction of consecutive replans that change the selected episode."""
    selected = [str(episode_id) for episode_id in episode_ids]
    if len(selected) < 2:
        return 0.0
    changes = sum(left != right for left, right in zip(selected, selected[1:], strict=False))
    return changes / (len(selected) - 1)


def prior_budget_episodes(
    by_task: Mapping[str, Sequence[str]],
    target_task: str,
    per_task: int,
    seed: int,
) -> dict[str, list[str]]:
    """Nested successful episodes from each previous task.

    The target task is excluded. ``seed`` is the prior-acquisition seed and
    is independent of the target-acquisition seed. A larger budget with the
    same seed extends each source prefix.
    """
    if int(per_task) < 0:
        raise ValueError(f"prior budget must be non-negative, got {per_task}")
    chosen: dict[str, list[str]] = {}
    for task, episodes in by_task.items():
        if str(task) == str(target_task):
            continue
        ordered = [str(episode_id) for episode_id in episodes]
        if int(per_task) == 0:
            chosen[str(task)] = []
            continue
        if len(ordered) < int(per_task):
            raise ValueError(f"{task} has {len(ordered)} episodes, fewer than {per_task}")
        chosen[str(task)] = nested_memory_episodes(ordered, [int(per_task)], int(seed))[int(per_task)]
    if str(target_task) in chosen:
        raise AssertionError("the target task entered the prior budget")
    return chosen


def sample_source_tasks(roster: Sequence[str], target_task: str, n_tasks: int, seed: int) -> tuple[str, ...]:
    """Seeded source-task sample. Selection does not read target success."""
    others = [str(task) for task in roster if str(task) != str(target_task)]
    if int(n_tasks) < 1 or int(n_tasks) > len(others):
        raise ValueError(f"cannot sample {n_tasks} source tasks from {len(others)} others")
    generator = np.random.default_rng(int(seed))
    picked = sorted(int(index) for index in generator.choice(len(others), size=int(n_tasks), replace=False))
    return tuple(others[index] for index in picked)


def dual_pool_shortlist(cosines: Tensor, is_target: Tensor, k_target: int, k_prior: int) -> dict[str, Tensor]:
    """Separate cosine shortlists for target-task and prior-task windows.

    This uses task identity, so it is a task-aware retrieval baseline.
    """
    if cosines.ndim != 1 or is_target.shape != cosines.shape:
        raise ValueError("cosine scores and the target mask must be aligned")
    if int(k_target) < 1 or int(k_prior) < 1:
        raise ValueError(f"both pools need a positive shortlist, got {k_target}, {k_prior}")
    mask = is_target.bool()

    def _take(pool: Tensor, k: int) -> tuple[Tensor, Tensor]:
        available = int(pool.sum().item())
        if available < 1:
            return torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.float32)
        scores = cosines.masked_fill(~pool, torch.finfo(cosines.dtype).min)
        count = min(int(k), available)
        values, index = torch.topk(scores, k=count, largest=True, sorted=True)
        return index.detach().long().cpu(), values.detach().float().cpu()

    target_index, target_cosine = _take(mask, k_target)
    prior_index, prior_cosine = _take(~mask, k_prior)
    return {
        "target_index": target_index,
        "target_cosine": target_cosine,
        "prior_index": prior_index,
        "prior_cosine": prior_cosine,
    }


def joint_compatibility(prefix_cosine: float, direction: float, alpha: float) -> float:
    """``alpha * prefix + (1 - alpha) * direction``.

    The two scores are concentrated on different ranges. ``alpha`` has to be
    calibrated; equal weights are not assumed to be meaningful.
    """
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    return float(alpha) * float(prefix_cosine) + (1.0 - float(alpha)) * float(direction)


def select_dual_candidate(
    target: Mapping[str, float],
    prior: Mapping[str, float] | None,
    rule: str,
    *,
    alpha: float = 0.5,
    margin: float = 0.0,
) -> str:
    """Choose ``target`` or ``prior`` after each pool has one candidate.

    ``direction`` uses intention agreement. ``joint`` uses
    ``joint_compatibility``. ``prefer_target`` keeps the target when the
    joint scores differ by at most ``margin``. ``prior_margin`` selects the
    prior only when its joint score exceeds the target by more than ``margin``.
    """
    if prior is None:
        return "target"
    if float(margin) < 0.0:
        raise ValueError(f"margin must be non-negative, got {margin}")
    if rule not in {"direction", "joint", "prefer_target", "prior_margin"}:
        raise KeyError(f"unknown dual-pool rule {rule!r}")
    if rule == "direction":
        return "target" if float(target["direction"]) >= float(prior["direction"]) else "prior"
    target_score = joint_compatibility(float(target["prefix"]), float(target["direction"]), alpha)
    prior_score = joint_compatibility(float(prior["prefix"]), float(prior["direction"]), alpha)
    if rule == "joint":
        return "target" if target_score >= prior_score else "prior"
    if rule == "prefer_target":
        if abs(target_score - prior_score) <= float(margin):
            return "target"
        return "target" if target_score >= prior_score else "prior"
    if prior_score > target_score + float(margin):
        return "prior"
    return "target"


def sequential_eligible_episodes(
    acquired: Mapping[str, Sequence[str]],
    task_order: Sequence[str],
    *,
    completed: int,
    current_task: str | None = None,
    current_count: int = 0,
) -> list[str]:
    """Episode ids available at one stage of a sequential acquisition.

    ``completed`` tasks contribute every listed episode. ``current_count``
    takes a prefix of the current task's acquired list. Ids that were never
    listed are not added, including the remainder of a published task pool.
    """
    order = [str(task) for task in task_order]
    if int(completed) < 0 or int(completed) > len(order):
        raise ValueError(f"completed stages must be inside the sequence, got {completed}")
    if int(current_count) < 0:
        raise ValueError(f"current_count must be non-negative, got {current_count}")
    if current_task is not None and str(current_task) in order[: int(completed)]:
        raise ValueError(f"{current_task} is already fully acquired")
    selected: list[str] = []
    seen: set[str] = set()

    def _add(task: str, episode_ids: Sequence[str]) -> None:
        for episode_id in episode_ids:
            identity = str(episode_id)
            if identity in seen:
                raise ValueError(f"duplicate acquired episode {identity}")
            seen.add(identity)
            selected.append(identity)
        if task not in acquired:
            raise AssertionError(f"{task} contributed episodes that were not acquired")

    for task in order[: int(completed)]:
        listed = [str(episode_id) for episode_id in acquired.get(task, [])]
        if not listed:
            raise ValueError(f"{task} is marked acquired but has no episode ids")
        _add(task, listed)
    if int(current_count) > 0:
        if current_task is None:
            raise ValueError("current_count requires current_task")
        listed = [str(episode_id) for episode_id in acquired[str(current_task)]]
        if int(current_count) > len(listed):
            raise ValueError(f"{current_task} has {len(listed)} acquired episodes, fewer than {current_count}")
        _add(str(current_task), listed[: int(current_count)])
    return selected


def experiences_to_threshold(sizes: Sequence[int], rates: Sequence[float], threshold: float) -> dict[str, int | bool | None]:
    """First size that reaches ``threshold``, and whether every later point stays there."""
    if len(sizes) != len(rates):
        raise ValueError("sizes and rates have different lengths")
    crossed = None
    for size, rate in zip(sizes, rates, strict=True):
        if float(rate) >= float(threshold):
            crossed = int(size)
            break
    if crossed is None:
        return {"first_n": None, "sustained": False}
    after = [float(rate) >= float(threshold) for size, rate in zip(sizes, rates, strict=True) if int(size) >= crossed]
    return {"first_n": crossed, "sustained": all(after)}


def source_fractions(selected_tasks: Sequence[str], current_task: str) -> dict[str, float | int | None]:
    if not selected_tasks:
        return {"current": None, "previous": None, "n": 0}
    current = sum(str(task) == current_task for task in selected_tasks) / len(selected_tasks)
    return {"current": float(current), "previous": float(1.0 - current), "n": len(selected_tasks)}


def latency_summary(retrieval_seconds: Sequence[float], planning_seconds: Sequence[float]) -> dict[str, float]:
    if not retrieval_seconds or not planning_seconds:
        raise ValueError("latency summary needs retrieval and planning times")
    retrieval = np.asarray(retrieval_seconds, dtype=np.float64) * 1e3
    planning = np.asarray(planning_seconds, dtype=np.float64) * 1e3
    return {
        "retrieval_median_ms": float(np.median(retrieval)),
        "planning_median_ms": float(np.median(planning)),
        "retrieval_p90_ms": float(np.quantile(retrieval, 0.9)),
        "planning_p90_ms": float(np.quantile(planning, 0.9)),
    }


def memory_storage_bytes(n_windows: int, *, embedding_dim: int = 64, chunk_size: int = CHUNK_SIZE, action_dim: int = 32) -> int:
    """Float16 embeddings and float32 action chunks, matching the published bank."""
    if n_windows < 0:
        raise ValueError(f"window count must be non-negative, got {n_windows}")
    return int(n_windows) * (int(embedding_dim) * 2 + int(chunk_size) * int(action_dim) * 4)


def continual_metrics(rates: Sequence[Sequence[float]], baselines: Sequence[float]) -> dict[str, Any]:
    """ACC, forward transfer, backward transfer, and forgetting.

    ``rates[i][j]`` is success on task ``j`` after acquiring through stage
    ``i``. Both indexes are zero-based. Forward transfer compares the row
    before a task is acquired with that task's frozen baseline. Forgetting on
    task ``j`` is its best success from acquisition through the final stage,
    minus the final success. The final stage is included, so forgetting is
    non-negative. The last task has no later measurement and is omitted.
    """
    matrix = [[float(value) for value in row] for row in rates]
    count = len(matrix)
    if count < 1 or any(len(row) != count for row in matrix):
        raise ValueError("the performance matrix must be square and non-empty")
    if len(baselines) != count:
        raise ValueError("baselines must have one value per task")
    average = [sum(matrix[stage][task] for task in range(stage + 1)) / (stage + 1) for stage in range(count)]
    if count == 1:
        return {"acc": average, "fwt": None, "bwt": None, "forgetting": []}
    forward = sum(matrix[task - 1][task] - float(baselines[task]) for task in range(1, count)) / (count - 1)
    backward = sum(matrix[count - 1][task] - matrix[task][task] for task in range(count - 1)) / (count - 1)
    forgetting = []
    for task in range(count - 1):
        peak = max(matrix[stage][task] for stage in range(task, count))
        forgetting.append(peak - matrix[count - 1][task])
    return {"acc": average, "fwt": float(forward), "bwt": float(backward), "forgetting": forgetting}


def shortlist_displacement(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """How a fixed query's retrieval changed after the bank grew.

    Identities are ``(episode, timestep)`` pairs. This does not say whether
    the new memory helped the episode succeed.
    """
    before_top = tuple(before["top1"])
    after_shortlist = [tuple(value) for value in after["shortlist"]]
    return {
        "top1_retained": before_top in set(after_shortlist),
        "selected_changed": tuple(before["selected"]) != tuple(after["selected"]),
        "source_changed": str(before["source_task"]) != str(after["source_task"]),
        "cosine_delta": float(after["cosine"]) - float(before["cosine"]),
        "direction_delta": None
        if before.get("direction") is None or after.get("direction") is None
        else float(after["direction"]) - float(before["direction"]),
        "replaced_by_new": tuple(after["selected"]) in {tuple(value) for value in after.get("added", [])},
    }


class DynamicMemoryBank:
    """Append-only bank with frozen EMA centering and explicit provenance.

    Unsuccessful episodes are refused. Evaluation episode ids can be forbidden.
    A frontier rejects tasks that have not been acquired yet. Capacity eviction
    removes whole episodes.
    """

    def __init__(
        self,
        *,
        ema_mean: Tensor | None,
        normalization_signature: str,
        embedding_dim: int = 64,
        chunk_size: int = CHUNK_SIZE,
    ) -> None:
        self.embedding_dim = int(embedding_dim)
        self.chunk_size = int(chunk_size)
        if ema_mean is None:
            self.ema_mean = None
        else:
            mean = ema_mean.detach().float().cpu().reshape(-1).clone()
            if int(mean.numel()) != self.embedding_dim:
                raise ValueError(f"EMA mean has {mean.numel()} dimensions, embeddings have {self.embedding_dim}")
            self.ema_mean = mean
        self._ema_reference = None if self.ema_mean is None else self.ema_mean.clone()
        self.normalization_signature = str(normalization_signature)
        self._rows: list[dict[str, Any]] = []
        self._forbidden: set[str] = set()
        self._task_order: tuple[str, ...] | None = None
        self._stage: int | None = None

    def assert_ema_frozen(self) -> None:
        if self._ema_reference is None:
            return
        if self.ema_mean is None or not torch.equal(self.ema_mean, self._ema_reference):
            raise AssertionError("EMA centering statistics changed")

    def set_frontier(self, task_order: Sequence[str], stage: int) -> None:
        if int(stage) < 0 or int(stage) > len(task_order):
            raise ValueError(f"stage {stage} is outside a sequence of {len(task_order)} tasks")
        self._task_order = tuple(str(task) for task in task_order)
        self._stage = int(stage)
        self.assert_no_future_memories()

    def forbid_episodes(self, episode_ids: Sequence[str]) -> None:
        self._forbidden.update(str(episode_id) for episode_id in episode_ids)
        leaked = [row["source_episode"] for row in self._rows if row["source_episode"] in self._forbidden]
        if leaked:
            raise AssertionError(f"evaluation episodes are already stored: {leaked[:4]}")

    def assert_no_future_memories(self) -> None:
        if self._task_order is None or self._stage is None:
            return
        future = set(self._task_order[self._stage :])
        leaked = sorted({row["source_task"] for row in self._rows} & future)
        if leaked:
            raise AssertionError(f"future-task memories entered before their stage: {leaked}")

    def assert_no_evaluation_episodes(self) -> None:
        leaked = sorted({row["source_episode"] for row in self._rows} & self._forbidden)
        if leaked:
            raise AssertionError(f"evaluation episodes entered the bank: {leaked[:4]}")

    def add_windows(self, windows: Sequence[dict[str, Any]], *, success: bool, episode: dict[str, Any]) -> int:
        """Insert every window of one episode, or nothing if it failed."""
        self.assert_ema_frozen()
        if "success" in episode and bool(episode["success"]) != bool(success):
            raise ValueError("episode success does not match the insertion flag")
        if not success:
            return 0
        if not windows:
            raise ValueError("a successful episode has no memory windows")
        signature = str(episode["normalization_signature"])
        if signature != self.normalization_signature:
            raise ValueError("new experiences must use the frozen action normalization")
        policy = str(episode["acquisition_policy"])
        if policy not in ACQUISITION_POLICIES:
            raise ValueError(f"acquisition policy must be one of {ACQUISITION_POLICIES}, got {policy!r}")
        source_episode = str(episode["source_episode"])
        source_task = str(episode["source_task"])
        if source_episode in self._forbidden:
            raise AssertionError(f"refusing to store evaluation episode {source_episode}")
        if self._task_order is not None and self._stage is not None:
            if source_task not in set(self._task_order[: self._stage]):
                raise AssertionError(f"{source_task} is not an acquired task at stage {self._stage}")
        prepared = [self._prepare(window, episode) for window in windows]
        self._rows.extend(prepared)
        self.assert_ema_frozen()
        self.assert_no_future_memories()
        self.assert_no_evaluation_episodes()
        return len(prepared)

    def _prepare(self, window: dict[str, Any], episode: dict[str, Any]) -> dict[str, Any]:
        embedding = window["z"].detach().float().cpu().reshape(-1).clone()
        chunk = window["action_chunk"].detach().float().cpu().clone()
        if embedding.shape != (self.embedding_dim,):
            raise ValueError(f"embedding must be ({self.embedding_dim},), got {tuple(embedding.shape)}")
        if chunk.ndim != 2 or chunk.shape[0] != self.chunk_size:
            raise ValueError(f"action chunk must be ({self.chunk_size}, dim), got {tuple(chunk.shape)}")
        if int(window["observation_time"]) != int(window["timestep"]):
            raise ValueError("the memory embedding time and the action-window time differ")
        clipped = window.get("action_chunk_clipped")
        return {
            "z": embedding,
            "action_chunk": chunk,
            "action_chunk_clipped": None if clipped is None else clipped.detach().float().cpu().clone(),
            "source_task": str(episode["source_task"]),
            "source_episode": str(episode["source_episode"]),
            "timestep": int(window["timestep"]),
            "observation_time": int(window["observation_time"]),
            "acquisition_stage": int(episode["acquisition_stage"]),
            "acquisition_policy": str(episode["acquisition_policy"]),
            "episode_success": True,
            "normalization_signature": self.normalization_signature,
            "action_representation": str(episode.get("action_representation", "raw_normalized")),
            "parent_memory_ids": [str(value) for value in episode.get("parent_memory_ids", [])],
            "replan_boundary": bool(window.get("replan_boundary", False)),
            "insertion_index": len(self._rows),
        }

    def __len__(self) -> int:
        return len(self._rows)

    def episodes(self) -> list[tuple[str, str]]:
        ordered: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for row in self._rows:
            key = (row["source_task"], row["source_episode"])
            if key in seen:
                continue
            seen.add(key)
            ordered.append(key)
        return ordered

    def provenance(self) -> dict[str, Any]:
        by_task: dict[str, int] = {}
        by_policy: dict[str, int] = {}
        by_stage: dict[str, int] = {}
        for task, _episode in self.episodes():
            by_task[task] = by_task.get(task, 0) + 1
        for row in self._rows:
            by_policy[row["acquisition_policy"]] = by_policy.get(row["acquisition_policy"], 0) + 1
            stage = str(row["acquisition_stage"])
            by_stage[stage] = by_stage.get(stage, 0) + 1
        return {
            "n_windows": len(self._rows),
            "n_episodes": len(self.episodes()),
            "episodes_by_task": by_task,
            "windows_by_policy": by_policy,
            "windows_by_stage": by_stage,
            "normalization_signature": self.normalization_signature,
            "ema_frozen": True,
        }

    def as_bank(
        self,
        *,
        allowed_tasks: Sequence[str] | None = None,
        excluded_tasks: Sequence[str] | None = None,
        excluded_episodes: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        allowed = None if allowed_tasks is None else {str(task) for task in allowed_tasks}
        blocked_tasks = set() if excluded_tasks is None else {str(task) for task in excluded_tasks}
        blocked_episodes = set() if excluded_episodes is None else {str(episode) for episode in excluded_episodes}
        rows = [
            row
            for row in self._rows
            if (allowed is None or row["source_task"] in allowed)
            and row["source_task"] not in blocked_tasks
            and row["source_episode"] not in blocked_episodes
        ]
        if not rows:
            return {
                "z": torch.zeros(0, self.embedding_dim),
                "action_chunk": torch.zeros(0, self.chunk_size, 0),
                "timestep": np.zeros((0,), dtype=np.int32),
                "episode_id": [],
                "task_id": [],
                "acquisition_stage": [],
                "acquisition_policy": [],
            }
        action_dim = int(rows[0]["action_chunk"].shape[-1])
        return {
            "z": torch.stack([row["z"] for row in rows], dim=0),
            "action_chunk": torch.stack([row["action_chunk"] for row in rows], dim=0),
            "timestep": np.asarray([row["timestep"] for row in rows], dtype=np.int32),
            "episode_id": [row["source_episode"] for row in rows],
            "task_id": [row["source_task"] for row in rows],
            "acquisition_stage": [row["acquisition_stage"] for row in rows],
            "acquisition_policy": [row["acquisition_policy"] for row in rows],
            "action_representation": [row["action_representation"] for row in rows],
            "observation_time": [row["observation_time"] for row in rows],
            "parent_memory_ids": [list(row["parent_memory_ids"]) for row in rows],
            "action_dim": action_dim,
        }

    def evict(self, capacity: int, strategy: str, *, seed: int = 0) -> int:
        """Drop whole episodes until at most ``capacity`` episodes remain."""
        if int(capacity) < 0:
            raise ValueError(f"capacity must be non-negative, got {capacity}")
        if strategy not in EVICTION_STRATEGIES:
            raise KeyError(f"unknown eviction strategy {strategy!r}")
        grouped = self._grouped_episodes()
        if len(grouped) <= int(capacity):
            return 0
        drop = _episodes_to_drop(grouped, int(capacity), strategy, int(seed))
        before = len(self.episodes())
        self._rows = [row for row in self._rows if (row["source_task"], row["source_episode"]) not in drop]
        removed = before - len(self.episodes())
        if len(self.episodes()) > int(capacity):
            raise AssertionError("eviction left the bank over capacity")
        return removed

    def _grouped_episodes(self) -> list[dict[str, Any]]:
        grouped: dict[tuple[str, str], dict[str, Any]] = {}
        for row in self._rows:
            key = (row["source_task"], row["source_episode"])
            slot = grouped.get(key)
            if slot is None:
                grouped[key] = {
                    "key": key,
                    "first": row["insertion_index"],
                    "stage": row["acquisition_stage"],
                    "z": [row["z"]],
                    "action": [row["action_chunk"].reshape(-1)],
                }
            else:
                slot["z"].append(row["z"])
                slot["action"].append(row["action_chunk"].reshape(-1))
                slot["first"] = min(int(slot["first"]), int(row["insertion_index"]))
        return list(grouped.values())

    def save(self, path: Path) -> None:
        self.assert_ema_frozen()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        view = self.as_bank()
        payload = {
            "z": view["z"].numpy().astype(np.float32),
            "action_chunk": view["action_chunk"].numpy().astype(np.float32),
            "timestep": np.asarray(view["timestep"], dtype=np.int32),
            "episode_id": np.asarray(view["episode_id"], dtype="U256"),
            "task_id": np.asarray(view["task_id"], dtype="U256"),
            "acquisition_stage": np.asarray(view["acquisition_stage"], dtype=np.int32),
            "acquisition_policy": np.asarray(view["acquisition_policy"], dtype="U64"),
            "action_representation": np.asarray(view.get("action_representation", []), dtype="U64"),
            "observation_time": np.asarray(view.get("observation_time", []), dtype=np.int32),
            "parent_memory_ids": np.asarray(
                [json.dumps(value) for value in view.get("parent_memory_ids", [])],
                dtype="U1024",
            ),
            "insertion_index": np.asarray([row["insertion_index"] for row in self._rows], dtype=np.int32),
            "replan_boundary": np.asarray([bool(row["replan_boundary"]) for row in self._rows], dtype=np.bool_),
        }
        np.savez_compressed(path, **payload)
        meta = {
            "normalization_signature": self.normalization_signature,
            "embedding_dim": self.embedding_dim,
            "chunk_size": self.chunk_size,
            "ema_mean": None if self.ema_mean is None else [float(value) for value in self.ema_mean.tolist()],
            "forbidden_episodes": sorted(self._forbidden),
            "task_order": self._task_order,
            "stage": self._stage,
            "n_windows": len(self._rows),
            "n_episodes": len(self.episodes()),
        }
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> DynamicMemoryBank:
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        data = np.load(path, allow_pickle=False)
        mean = None if meta["ema_mean"] is None else torch.tensor(meta["ema_mean"], dtype=torch.float32)
        bank = cls(
            ema_mean=mean,
            normalization_signature=str(meta["normalization_signature"]),
            embedding_dim=int(meta["embedding_dim"]),
            chunk_size=int(meta["chunk_size"]),
        )
        bank._forbidden = set(meta["forbidden_episodes"])
        bank._task_order = None if meta["task_order"] is None else tuple(meta["task_order"])
        bank._stage = None if meta["stage"] is None else int(meta["stage"])
        count = int(data["z"].shape[0])
        for index in range(count):
            bank._rows.append(
                {
                    "z": torch.from_numpy(data["z"][index].astype(np.float32)),
                    "action_chunk": torch.from_numpy(data["action_chunk"][index].astype(np.float32)),
                    "action_chunk_clipped": None,
                    "source_task": str(data["task_id"][index]),
                    "source_episode": str(data["episode_id"][index]),
                    "timestep": int(data["timestep"][index]),
                    "observation_time": int(data["observation_time"][index]),
                    "acquisition_stage": int(data["acquisition_stage"][index]),
                    "acquisition_policy": str(data["acquisition_policy"][index]),
                    "episode_success": True,
                    "normalization_signature": bank.normalization_signature,
                    "action_representation": str(data["action_representation"][index]),
                    "parent_memory_ids": json.loads(str(data["parent_memory_ids"][index])),
                    "replan_boundary": bool(data["replan_boundary"][index]),
                    "insertion_index": int(data["insertion_index"][index]),
                }
            )
        bank.assert_ema_frozen()
        bank.assert_no_future_memories()
        bank.assert_no_evaluation_episodes()
        return bank


def _episode_features(grouped: Sequence[dict[str, Any]]) -> Tensor:
    """Mean embedding and mean action, concatenated and L2-normalized per episode."""
    vectors = []
    for episode in grouped:
        embedding = torch.stack(episode["z"], dim=0).mean(dim=0)
        action = torch.stack(episode["action"], dim=0).mean(dim=0)
        vectors.append(torch.cat([embedding, action], dim=0))
    stacked = torch.stack(vectors, dim=0)
    return torch.nn.functional.normalize(stacked, dim=-1)


def _episodes_to_drop(grouped: list[dict[str, Any]], capacity: int, strategy: str, seed: int) -> set[tuple[str, str]]:
    survivors = list(grouped)
    drop: set[tuple[str, str]] = set()
    generator = np.random.default_rng(seed)
    while len(survivors) > capacity:
        if strategy == "fifo":
            victim = min(survivors, key=lambda episode: int(episode["first"]))
        elif strategy == "random":
            victim = survivors[int(generator.integers(0, len(survivors)))]
        elif strategy == "task_balanced":
            counts: dict[str, int] = {}
            for episode in survivors:
                task = episode["key"][0]
                counts[task] = counts.get(task, 0) + 1
            largest = max(counts.values())
            candidates = [episode for episode in survivors if counts[episode["key"][0]] == largest]
            victim = min(candidates, key=lambda episode: int(episode["first"]))
        else:
            features = _episode_features(survivors)
            similarity = features @ features.transpose(0, 1)
            similarity.fill_diagonal_(-float("inf"))
            nearest = similarity.max(dim=-1).values
            best = float(nearest.max().item())
            tied = [episode for episode, score in zip(survivors, nearest.tolist(), strict=True) if abs(float(score) - best) <= 1e-6]
            victim = max(tied, key=lambda episode: int(episode["first"]))
        drop.add(victim["key"])
        survivors = [episode for episode in survivors if episode["key"] != victim["key"]]
    return drop
