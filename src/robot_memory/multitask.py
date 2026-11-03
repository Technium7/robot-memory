"""Shared-compressor data, mixed memory banks, and paired episode counts.

Cross-task action chunks are not treated as interchangeable. Retrieval logs
the source task of the chosen entry, and a task filter is a separate condition
from an unfiltered mixed bank.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor

from robot_memory.manifest import assert_memory_entries_by_task
from robot_memory.tasks import episode_task
from robot_memory.train_loop import SplitTensors


def concat_splits(parts: list[SplitTensors]) -> SplitTensors:
    if not parts:
        raise ValueError("no splits to combine")
    horizons = {int(part.actions.shape[1]) for part in parts}
    if len(horizons) != 1:
        raise ValueError(f"action horizons differ: {sorted(horizons)}")
    tasks = None
    if all(part.tasks is not None for part in parts):
        tasks = [task for part in parts for task in part.tasks or []]
    seen_episodes: set[str] = set()
    for part in parts:
        part_ids = set(part.episode_ids)
        overlap = seen_episodes & part_ids
        if overlap:
            raise ValueError(f"combined splits repeat an episode id: {sorted(overlap)[:4]}")
        seen_episodes.update(part_ids)
    return SplitTensors(
        features=torch.cat([part.features for part in parts], dim=0),
        actions=torch.cat([part.actions for part in parts], dim=0),
        episode_ids=[episode_id for part in parts for episode_id in part.episode_ids],
        timesteps=[timestep for part in parts for timestep in part.timesteps],
        tasks=tasks,
    )


def assert_disjoint_episode_ids(manifests: list[dict[str, Any]]) -> None:
    """Episode ids may not be reused across tasks or roles."""
    seen: dict[str, str] = {}
    for manifest in manifests:
        task = str(manifest.get("task"))
        for role, episode_ids in manifest["roles"].items():
            for episode_id in episode_ids:
                owner = f"{task}:{role}"
                if episode_id in seen:
                    raise ValueError(f"episode {episode_id} is in both {seen[episode_id]} and {owner}")
                seen[episode_id] = owner
                record_task = episode_task(manifest, episode_id)
                if record_task != task:
                    raise ValueError(f"{episode_id} belongs to {record_task}, listed under {task}")


def balanced_episode_sample(pools: dict[str, list[str]], total: int, seed: int) -> dict[str, list[str]]:
    """Draw ``total`` source demonstrations, as evenly as possible across tasks.

    The return value is task -> episode ids. It is not a list of stored
    action-window entries. Those windows are expanded later from the episodes.
    """
    if total < 1:
        raise ValueError(f"total demonstrations must be positive, got {total}")
    names = sorted(pools)
    if not names:
        raise ValueError("no task pools")
    available = {name: list(dict.fromkeys(pools[name])) for name in names}
    if any(len(episodes) < 1 for episodes in available.values()):
        raise ValueError("every task pool needs at least one episode")
    if total > sum(len(episodes) for episodes in available.values()):
        raise ValueError(f"requested {total} demonstrations from a smaller pool")
    generator = np.random.default_rng(seed)
    base, remainder = divmod(total, len(names))
    order = names[:]
    generator.shuffle(order)
    counts = {name: base for name in names}
    for name in order[:remainder]:
        counts[name] += 1
    # A task may be shorter than its share. Move the overflow to tasks that still have episodes.
    selected: dict[str, list[str]] = {}
    leftover = 0
    for name in names:
        pool = available[name][:]
        generator.shuffle(pool)
        take = min(counts[name], len(pool))
        selected[name] = pool[:take]
        leftover += counts[name] - take
    if leftover:
        for name in order:
            room = len(available[name]) - len(selected[name])
            if room <= 0 or leftover <= 0:
                continue
            pool = [episode for episode in available[name] if episode not in set(selected[name])]
            generator.shuffle(pool)
            extra = pool[: min(room, leftover)]
            selected[name].extend(extra)
            leftover -= len(extra)
    if leftover:
        raise ValueError("could not balance the requested demonstration count")
    if sum(len(episodes) for episodes in selected.values()) != total:
        raise AssertionError("balanced sample does not have the requested size")
    return selected


def concat_banks(banks: list[dict[str, Any]]) -> dict[str, Any]:
    if not banks:
        raise ValueError("no banks to combine")
    for bank in banks:
        if "task_id" not in bank:
            raise ValueError("mixed banks require a task id on every entry")
    return {
        "z": torch.cat([bank["z"].float() for bank in banks], dim=0).contiguous(),
        "action_chunk": torch.cat([bank["action_chunk"].float() for bank in banks], dim=0).contiguous(),
        "episode_id": [episode_id for bank in banks for episode_id in bank["episode_id"]],
        "timestep": [int(value) for bank in banks for value in np.asarray(bank["timestep"]).tolist()],
        "task_id": [task for bank in banks for task in bank["task_id"]],
    }


def bank_for_episodes(bank: dict[str, Any], episode_ids: set[str]) -> dict[str, Any]:
    keep = [index for index, episode_id in enumerate(bank["episode_id"]) if episode_id in episode_ids]
    if not keep:
        raise ValueError("episode filter removed every memory entry")
    index = torch.tensor(keep, dtype=torch.long)
    sliced = {
        "z": bank["z"][index].contiguous(),
        "action_chunk": bank["action_chunk"][index].contiguous(),
        "episode_id": [bank["episode_id"][item] for item in keep],
        "timestep": [int(np.asarray(bank["timestep"]).tolist()[item]) for item in keep],
    }
    if "task_id" in bank:
        sliced["task_id"] = [bank["task_id"][item] for item in keep]
    return sliced


def assert_filter_parity(
    task_bank: dict[str, Any],
    mixed_bank: dict[str, Any],
    task: str,
    queries: Tensor,
) -> None:
    """Task-filtered search of ``mixed_bank`` matches ``task_bank`` entry for entry.

    The comparison is the source episode and timestep, not the row index.
    Action chunks from other tasks stay in ``mixed_bank`` and must not win.
    """
    from robot_memory.retrieved_steering import CosineRetriever

    if "task_id" not in mixed_bank:
        raise AssertionError("mixed bank has no task ids")
    separate = CosineRetriever(
        task_bank["z"],
        task_bank["action_chunk"],
        episode_ids=list(task_bank["episode_id"]),
        timesteps=[int(value) for value in np.asarray(task_bank["timestep"]).tolist()],
        task_ids=list(task_bank.get("task_id") or [task] * len(task_bank["episode_id"])),
    )
    filtered = CosineRetriever(
        mixed_bank["z"],
        mixed_bank["action_chunk"],
        episode_ids=list(mixed_bank["episode_id"]),
        timesteps=[int(value) for value in np.asarray(mixed_bank["timestep"]).tolist()],
        task_ids=list(mixed_bank["task_id"]),
        allowed_tasks={task},
    )
    for row in range(queries.shape[0]):
        separate.retrieve(queries[row])
        filtered.retrieve(queries[row])
        left = separate.last_diagnostics
        right = filtered.last_diagnostics
        if left is None or right is None:
            raise AssertionError("retrieval did not record diagnostics")
        if left["episode_ids"] != right["episode_ids"] or left["timesteps"] != right["timesteps"]:
            raise AssertionError(
                f"task filter for {task} returned {right['episode_ids']} at {right['timesteps']}, "
                f"task bank returned {left['episode_ids']} at {left['timesteps']}"
            )
        if right["source_tasks"] != [task]:
            raise AssertionError(f"filtered retrieval left {task}: {right['source_tasks']}")


def assert_bank_sources(bank: dict[str, Any], manifests: dict[str, dict[str, Any]]) -> None:
    if "task_id" not in bank:
        raise AssertionError("bank is missing task ids")
    pairs = list(zip(bank["task_id"], bank["episode_id"], strict=True))
    assert_memory_entries_by_task(pairs, manifests)


def paired_outcomes(base_episodes: list[dict[str, Any]], other_episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Count episodes steering fixes and episodes it newly fails, matched by id."""
    base = {str(episode["episode_id"]): episode for episode in base_episodes}
    other = {str(episode["episode_id"]): episode for episode in other_episodes}
    if set(base) != set(other):
        raise ValueError("paired comparison requires the same episode ids")
    rescued = []
    regressed = []
    both_success = []
    both_failure = []
    for episode_id in base:
        before = bool(base[episode_id]["success"])
        after = bool(other[episode_id]["success"])
        if (not before) and after:
            rescued.append(episode_id)
        elif before and not after:
            regressed.append(episode_id)
        elif before and after:
            both_success.append(episode_id)
        else:
            both_failure.append(episode_id)
    return {
        "n_episodes": len(base),
        "rescued": len(rescued),
        "regressed": len(regressed),
        "both_success": len(both_success),
        "both_failure": len(both_failure),
        "rescued_ids": rescued,
        "regressed_ids": regressed,
    }


def source_task_summary(episodes: list[dict[str, Any]], query_task: str) -> dict[str, Any]:
    """Fraction of retrieved chunks whose source task is the task being solved."""
    counts: dict[str, int] = {}
    total = 0
    cosines = []
    for episode in episodes:
        retrieval = episode.get("retrieval") or {}
        sources = retrieval.get("source_tasks") or []
        for source in sources:
            counts[str(source)] = counts.get(str(source), 0) + 1
            total += 1
        if retrieval.get("mean_top_score") is not None:
            cosines.append(float(retrieval["mean_top_score"]))
    correct = counts.get(query_task, 0)
    return {
        "query_task": query_task,
        "n_retrievals": total,
        "source_counts": counts,
        "fraction_correct_task": None if total == 0 else correct / total,
        "cross_task_frequency": None if total == 0 else (total - correct) / total,
        "mean_cosine": None if not cosines else sum(cosines) / len(cosines),
    }


def count_source_demonstrations(bank: dict[str, Any]) -> dict[str, int]:
    """Unique source episodes per task. This is not the stored window count."""
    seen: dict[str, set[str]] = {}
    tasks = bank.get("task_id")
    if tasks is None:
        raise ValueError("bank has no task ids")
    for task, episode_id in zip(tasks, bank["episode_id"], strict=True):
        seen.setdefault(str(task), set()).add(str(episode_id))
    return {task: len(episodes) for task, episodes in sorted(seen.items())}
