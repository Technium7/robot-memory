"""Dataset plans, memory-bank checks, and resume rules for the 50-task benchmark.

Collection and evaluation call the existing episode and steering scripts.
This module decides what is still missing and refuses to move an episode
that already has a role.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from robot_memory.adaptive_steering import steering_record
from robot_memory.manifest import ALL_ROLES, validate_manifest
from robot_memory.task_roster import EVAL_TASKS, tier_of

MEMORY_EPISODES = 300
TRAIN_EPISODES = 200
VAL_EPISODES = 40
RETRIEVAL_EPISODES = 40
ONLINE_EPISODES = 100
CALIBRATION_SCENES = 20
CALIBRATION_NOISES = 3


def expected_sizes(task: str) -> dict[str, int]:
    """Role sizes for one task. Easy tasks keep empty memory and online roles."""
    tier = tier_of(task)
    memory = 0 if tier == "easy" else MEMORY_EPISODES
    online = 0 if tier == "easy" else ONLINE_EPISODES
    return {
        "compressor_train": TRAIN_EPISODES,
        "compressor_val": VAL_EPISODES,
        "retrieval_test": RETRIEVAL_EPISODES,
        "memory_pool": memory,
        "online_eval": online,
    }


def next_collection_action(task: str, manifest: dict[str, Any] | None) -> str:
    """Return collect, extend_memory, select_existing_memory, or complete.

    An existing manifest is never reshuffled. A short memory pool is extended.
    A longer pool keeps every assigned episode and the bank takes the first 300.
    """
    targets = expected_sizes(task)
    if manifest is None:
        return "collect"
    if manifest.get("task") != task:
        raise ValueError(f"manifest task is {manifest.get('task')}, expected {task}")
    validate_manifest(manifest, None)
    for role in ("compressor_train", "compressor_val", "retrieval_test", "online_eval"):
        actual = len(manifest["roles"][role])
        if actual != targets[role]:
            raise ValueError(
                f"{task} {role} has {actual} episodes, target is {targets[role]}. "
                "Refusing to reshuffle an existing split."
            )
    memory = len(dict.fromkeys(manifest["roles"]["memory_pool"]))
    target = targets["memory_pool"]
    if memory < target:
        return "extend_memory"
    if memory > target:
        return "select_existing_memory"
    return "complete"


def memory_episodes_still_needed(task: str, manifest: dict[str, Any]) -> int:
    target = expected_sizes(task)["memory_pool"]
    have = len(dict.fromkeys(manifest["roles"]["memory_pool"]))
    return max(0, target - have)


def deterministic_memory_ids(manifest: dict[str, Any], count: int = MEMORY_EPISODES) -> list[str]:
    """First ``count`` unique memory-pool ids in manifest order. No shuffle."""
    selected: list[str] = []
    seen: set[str] = set()
    for episode_id in manifest["roles"]["memory_pool"]:
        if episode_id in seen:
            continue
        seen.add(episode_id)
        selected.append(episode_id)
        if len(selected) == count:
            return selected
    raise ValueError(f"memory pool has {len(selected)} unique episodes, need {count}")


def assert_evaluation_bank(
    bank: dict[str, Any],
    manifest: dict[str, Any],
    task: str,
    *,
    n_episodes: int = MEMORY_EPISODES,
) -> list[str]:
    """The bank stores windows from exactly ``n_episodes`` memory-pool demos of ``task``."""
    if str(manifest.get("task")) != task:
        raise AssertionError(f"manifest task is {manifest.get('task')}, bank is for {task}")
    episode_ids = [str(episode_id) for episode_id in bank["episode_id"]]
    unique = list(dict.fromkeys(episode_ids))
    if len(unique) != n_episodes:
        raise AssertionError(f"{task} bank has {len(unique)} source episodes, expected {n_episodes}")
    pool = set(manifest["roles"]["memory_pool"])
    outside = [episode_id for episode_id in unique if episode_id not in pool]
    if outside:
        raise AssertionError(f"{task} bank left the memory pool: {outside[:8]}")
    if bank.get("task_id") is not None and set(bank["task_id"]) != {task}:
        raise AssertionError(f"{task} bank contains other tasks: {sorted(set(bank['task_id']))[:8]}")
    selected = deterministic_memory_ids(manifest, n_episodes)
    if unique != selected and set(unique) != set(selected):
        raise AssertionError(f"{task} bank is not the deterministic {n_episodes}-episode prefix")
    return unique


def assert_roles_disjoint(manifest: dict[str, Any]) -> None:
    validate_manifest(manifest, None)
    seen: dict[str, str] = {}
    for role in ALL_ROLES:
        for episode_id in manifest["roles"][role]:
            if episode_id in seen:
                raise AssertionError(f"{episode_id} is in {seen[episode_id]} and {role}")
            seen[episode_id] = role


def assert_calibration_disjoint(records: list[dict[str, Any]], manifest: dict[str, Any]) -> None:
    """Calibration scenes are not in train, val, retrieval, memory, or online."""
    used_seeds = {int(episode["seed"]) for episode in manifest["episodes"].values()}
    used_fingerprints = {str(episode["config_fingerprint"]) for episode in manifest["episodes"].values()}
    seen_seeds: set[int] = set()
    for record in records:
        seed = int(record["seed"])
        fingerprint = str(record["config_fingerprint"])
        if seed in used_seeds or fingerprint in used_fingerprints:
            raise AssertionError(f"calibration seed {seed} collides with an existing role")
        if seed in seen_seeds and record.get("noise_seed") is None:
            raise AssertionError(f"calibration seed {seed} is repeated without a noise seed")
        seen_seeds.add(seed)


def calibration_plan(manifest: dict[str, Any] | None, *, scenes: int = CALIBRATION_SCENES) -> list[int]:
    """Scene seeds that are not already used. Noise seeds are applied later."""
    used = set()
    if manifest is not None:
        used = {int(episode["seed"]) for episode in manifest["episodes"].values()}
    start = (max(used) + 1000) if used else 900000
    chosen = []
    seed = start
    while len(chosen) < scenes:
        if seed not in used:
            chosen.append(seed)
        seed += 1
    return chosen


def freeze_steering(task: str, successes: int, n_episodes: int) -> dict[str, Any]:
    record = steering_record(task, successes, n_episodes)
    record["beta"] = 1.0
    record["similarity_beta"] = False
    record["cosine_gamma"] = False
    return record


def paired_eval_identity(base_episodes: list[dict[str, Any]], steered_episodes: list[dict[str, Any]]) -> None:
    """Base and steered runs must share episode ids, scene seeds, and noise seeds."""
    if len(base_episodes) != len(steered_episodes):
        raise AssertionError("base and steered evaluations have different lengths")
    for base, steered in zip(base_episodes, steered_episodes, strict=True):
        if base["episode_id"] != steered["episode_id"]:
            raise AssertionError(f"episode order differs at {base['episode_id']} vs {steered['episode_id']}")
        if int(base["seed"]) != int(steered["seed"]):
            raise AssertionError(f"{base['episode_id']} scene seeds differ")
        if int(base["noise_seed"]) != int(steered["noise_seed"]):
            raise AssertionError(f"{base['episode_id']} noise seeds differ")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def append_unique_jsonl(path: Path, record: dict[str, Any], key: str) -> None:
    """Append one record. A repeated key is a resume bug, not a second result."""
    existing = read_jsonl(path)
    identity = record[key]
    if any(row.get(key) == identity for row in existing):
        raise ValueError(f"{path} already has {key}={identity}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(record) + "\n")


def pending_ids(wanted: list[str], completed: list[str]) -> list[str]:
    done = set(completed)
    if len(completed) != len(done):
        raise ValueError("completed ids contain a duplicate")
    return [episode_id for episode_id in wanted if episode_id not in done]


def scan_saved_episode_ids(dataset: Path) -> list[str]:
    """Episode directories already on disk, in name order."""
    episodes = dataset / "episodes"
    if not episodes.exists():
        return []
    found = []
    for directory in sorted(path for path in episodes.iterdir() if path.is_dir()):
        if (directory / "meta.json").exists():
            found.append(directory.name)
    return found


def offline_retrieval_metrics(
    query_embeddings,
    query_actions,
    query_episode_ids: list[str],
    query_timesteps: list[int],
    bank_embeddings,
    bank_actions,
    bank_episode_ids: list[str],
    *,
    max_queries: int = 128,
    max_references: int = 128,
) -> dict[str, float]:
    """Top-1 cosine DTW, with recall against a capped same-bank oracle set.

    The retrieval DTW is the distance to the cosine neighbor and uses every
    selected query. Recall asks whether that neighbor is the nearest action
    among a deterministic candidate set that always includes the neighbor.
    """
    import torch

    from robot_memory.dtw import dtw_between, paired_dtw

    if query_embeddings.shape[0] < 1 or bank_embeddings.shape[0] < 1:
        raise ValueError("offline retrieval needs queries and memory")
    query_order = sorted(
        range(query_embeddings.shape[0]),
        key=lambda index: (query_episode_ids[index], int(query_timesteps[index]), index),
    )
    if len(query_order) > max_queries:
        step = len(query_order) / max_queries
        query_order = [query_order[int(index * step)] for index in range(max_queries)]
    reference_order = list(range(bank_embeddings.shape[0]))
    if len(reference_order) > max_references:
        step = len(reference_order) / max_references
        reference_order = [reference_order[int(index * step)] for index in range(max_references)]
    query_index = torch.tensor(query_order, dtype=torch.long)
    queries = torch.nn.functional.normalize(query_embeddings.index_select(0, query_index).float(), dim=-1)
    bank = torch.nn.functional.normalize(bank_embeddings.float(), dim=-1)
    similarity = queries @ bank.transpose(0, 1)
    retrieved = similarity.argmax(dim=-1)
    query_actions_s = query_actions.index_select(0, query_index).float()
    retrieved_actions = bank_actions.index_select(0, retrieved).float()
    retrieved_dtw = paired_dtw(query_actions_s, retrieved_actions)
    candidates = []
    for row, neighbor in enumerate(retrieved.tolist()):
        row_candidates = list(dict.fromkeys([*reference_order, int(neighbor)]))
        candidates.append(row_candidates)
    width = max(len(row) for row in candidates)
    oracle_actions = query_actions_s.new_zeros((len(candidates), width, *bank_actions.shape[1:]))
    valid = torch.zeros(len(candidates), width, dtype=torch.bool)
    neighbor_column = []
    for row, row_candidates in enumerate(candidates):
        for column, bank_index in enumerate(row_candidates):
            oracle_actions[row, column] = bank_actions[bank_index].float()
            valid[row, column] = True
        neighbor_column.append(row_candidates.index(int(retrieved[row])))
    flat_actions = oracle_actions.reshape(len(candidates) * width, *bank_actions.shape[1:])
    flat_queries = query_actions_s.repeat_interleave(width, dim=0)
    flat_dtw = paired_dtw(flat_queries, flat_actions).reshape(len(candidates), width)
    flat_dtw = flat_dtw.masked_fill(~valid, float("inf"))
    truth = flat_dtw.argmin(dim=-1)
    neighbor_column_t = torch.tensor(neighbor_column, dtype=torch.long)
    return {
        "retrieval_dtw": float(retrieved_dtw.mean().item()),
        "recall_at_1": float((truth == neighbor_column_t).float().mean().item()),
        "n_queries": float(len(query_order)),
        "n_memory": float(bank_embeddings.shape[0]),
        "n_oracle_candidates": float(width),
    }


def evaluation_tasks() -> tuple[str, ...]:
    return EVAL_TASKS
