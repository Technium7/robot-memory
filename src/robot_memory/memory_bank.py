"""Compressed memory banks built only from ``memory_pool``.

A deployment entry is a 64-D embedding, the future action chunk the existing
steerer consumes, and the episode id and timestep. Raw KV caches and 640-D
pooled features are not stored in the bank.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from robot_memory.compressors import compressor_input
from robot_memory.flow_steering import action_chunk
from robot_memory.manifest import assert_memory_episode_ids


def nested_episode_sets(episode_ids: list[str], sizes: list[int], seed: int) -> dict[str, list[str]]:
    """Return nested subsets ``M_1 ⊂ M_5 ⊂ ...`` drawn from ``episode_ids``."""
    ordered = list(episode_ids)
    if len(set(ordered)) != len(ordered):
        raise ValueError("memory pool episode ids are not unique")
    if any(size < 1 or size > len(ordered) for size in sizes):
        raise ValueError(f"memory sizes {sizes} do not fit a pool of {len(ordered)}")
    generator = np.random.default_rng(seed)
    permutation = generator.permutation(len(ordered))
    ranked = [ordered[int(index)] for index in permutation]
    sets = {}
    for size in sizes:
        sets[str(size)] = ranked[:size]
    for smaller, larger in zip(sorted(sizes), sorted(sizes)[1:], strict=False):
        if not set(sets[str(smaller)]) <= set(sets[str(larger)]):
            raise AssertionError("memory episode sets are not nested")
    return sets


def future_action_chunk(padded_actions: Tensor, start: int, chunk_size: int) -> Tensor:
    """Slice the same prior the oracle steerer would use at ``start``."""
    return action_chunk(padded_actions, start, chunk_size).contiguous()


@torch.no_grad()
def embed_rows(module: nn.Module, encoder: str, features: Tensor, device: str) -> Tensor:
    module.eval()
    rows = []
    for start in range(0, features.shape[0], 256):
        batch = compressor_input(features[start : start + 256].to(device), encoder)
        rows.append(module(batch).detach().cpu())
    return torch.cat(rows, dim=0)


def build_bank_arrays(
    module: nn.Module,
    encoder: str,
    episodes: list[dict[str, Any]],
    *,
    chunk_size: int,
    device: str,
) -> dict[str, Any]:
    """Embed eligible rows. ``episodes`` items carry features, timesteps, actions, ids.

    Each item:
    - episode_id
    - features: (n, layers, dim) float32
    - timesteps: (n,) int
    - actions_padded: (T, max_action_dim) float32, the full normalized trajectory
    """
    before = {name: parameter.detach().cpu().clone() for name, parameter in module.named_parameters()}
    embeddings = []
    chunks = []
    episode_ids: list[str] = []
    timesteps: list[int] = []
    task_ids: list[str] = []
    for episode in episodes:
        features = episode["features"]
        if features.shape[0] == 0:
            continue
        embedded = embed_rows(module, encoder, features, device)
        padded = episode["actions_padded"]
        task = episode.get("task")
        for row, timestep in enumerate(episode["timesteps"]):
            embeddings.append(embedded[row])
            chunks.append(future_action_chunk(padded, int(timestep), chunk_size))
            episode_ids.append(episode["episode_id"])
            timesteps.append(int(timestep))
            if task is not None:
                task_ids.append(str(task))
    after = {name: parameter.detach().cpu().clone() for name, parameter in module.named_parameters()}
    for name, value in before.items():
        if not torch.equal(value, after[name]):
            raise AssertionError(f"building a memory bank changed compressor parameter {name}")
    if not embeddings:
        raise ValueError("memory bank has no entries")
    arrays: dict[str, Any] = {
        "z": torch.stack(embeddings, dim=0).contiguous(),
        "action_chunk": torch.stack(chunks, dim=0).contiguous(),
        "episode_id": episode_ids,
        "timestep": timesteps,
    }
    if len(task_ids) == len(episode_ids):
        arrays["task_id"] = task_ids
    elif task_ids:
        raise ValueError("some memory episodes are missing a task id")
    return arrays


def save_bank(
    path: Path,
    arrays: dict[str, Any],
    metadata: dict[str, Any],
    manifest: dict | None = None,
    manifests_by_task: dict[str, dict] | None = None,
) -> None:
    if manifests_by_task is not None:
        if not arrays.get("task_id"):
            raise AssertionError("a multi-task bank requires task ids")
        from robot_memory.manifest import assert_memory_entries_by_task

        assert_memory_entries_by_task(
            list(zip(arrays["task_id"], arrays["episode_id"], strict=True)),
            manifests_by_task,
        )
    else:
        if manifest is None:
            raise ValueError("save_bank requires a manifest or manifests_by_task")
        assert_memory_episode_ids(set(arrays["episode_id"]), manifest)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload_arrays = {
        "z": arrays["z"].numpy().astype(np.float16),
        "action_chunk": arrays["action_chunk"].numpy().astype(np.float32),
        "timestep": np.asarray(arrays["timestep"], dtype=np.int32),
        "episode_id": np.asarray(arrays["episode_id"]),
    }
    if arrays.get("task_id") is not None:
        payload_arrays["task_id"] = np.asarray(arrays["task_id"])
    np.savez_compressed(path, **payload_arrays)
    meta_path = path.with_suffix(".json")
    payload = dict(metadata)
    payload["n_entries"] = len(arrays["episode_id"])
    payload["source_episodes"] = sorted(set(arrays["episode_id"]))
    payload["embedding_bytes"] = int(arrays["z"].shape[-1]) * 2
    payload["stores_raw_kv"] = False
    meta_path.write_text(json.dumps(payload, indent=2) + "\n")


def load_bank(path: Path) -> dict[str, Any]:
    data = np.load(path, allow_pickle=False)
    episode_ids = [str(value) for value in data["episode_id"].tolist()]
    loaded = {
        "z": torch.from_numpy(data["z"].astype(np.float32)),
        "action_chunk": torch.from_numpy(data["action_chunk"].astype(np.float32)),
        "timestep": data["timestep"].astype(np.int32),
        "episode_id": episode_ids,
        "metadata": json.loads(path.with_suffix(".json").read_text()) if path.with_suffix(".json").exists() else {},
    }
    if "task_id" in data.files:
        loaded["task_id"] = [str(value) for value in data["task_id"].tolist()]
    return loaded


@torch.no_grad()
def reembed_bank(
    module: nn.Module,
    encoder: str,
    reference: dict[str, Any],
    episodes: dict[str, dict[str, Any]],
    *,
    device: str,
) -> dict[str, Any]:
    """Replace embeddings, keeping the reference bank's episodes, times, and chunks."""
    before = {name: parameter.detach().cpu().clone() for name, parameter in module.named_parameters()}
    grouped: dict[str, list[int]] = {}
    order: list[tuple[str, int]] = []
    for episode_id, timestep in zip(reference["episode_id"], reference["timestep"].tolist(), strict=True):
        episode = episodes[episode_id]
        row = episode["timesteps"].index(int(timestep))
        grouped.setdefault(episode_id, []).append(row)
        order.append((episode_id, len(grouped[episode_id]) - 1))
    embedded_by_episode = {
        episode_id: embed_rows(module, encoder, episodes[episode_id]["features"][rows], device)
        for episode_id, rows in grouped.items()
    }
    embeddings = [embedded_by_episode[episode_id][position] for episode_id, position in order]
    after = {name: parameter.detach().cpu().clone() for name, parameter in module.named_parameters()}
    for name, value in before.items():
        if not torch.equal(value, after[name]):
            raise AssertionError(f"reembedding changed compressor parameter {name}")
    arrays = {
        "z": torch.stack(embeddings, dim=0).contiguous(),
        "action_chunk": reference["action_chunk"].float().contiguous(),
        "episode_id": list(reference["episode_id"]),
        "timestep": [int(value) for value in reference["timestep"].tolist()],
    }
    if reference.get("task_id"):
        arrays["task_id"] = [str(value) for value in reference["task_id"]]
    return arrays


def pooled_last_h_matrix(reference: dict[str, Any], episodes: dict[str, dict[str, Any]]) -> Tensor:
    """Unnormalized Last-H rows aligned to the reference bank."""
    vectors = []
    for episode_id, timestep in zip(reference["episode_id"], reference["timestep"].tolist(), strict=True):
        episode = episodes[episode_id]
        row = episode["timesteps"].index(int(timestep))
        feature = episode["features"][row].float()
        if feature.ndim == 2:
            feature = feature[-1]
        if feature.ndim != 1:
            raise ValueError(f"pooled hidden row must be (dim,) or (layers, dim), got {tuple(feature.shape)}")
        vectors.append(feature)
    return torch.stack(vectors, dim=0)


def raw_hidden_bank(reference: dict[str, Any], episodes: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """L2-normalized pooled hidden states for the reference bank's rows.

    The action chunks, episodes, and timesteps stay exactly the reference bank.
    No compressor is applied. Each feature row is the same tensor the Last-H
    compressor would have received, ``(dim,)`` after dropping the layer axis.
    """
    hidden = pooled_last_h_matrix(reference, episodes)
    arrays = {
        "z": torch.nn.functional.normalize(hidden, dim=-1).contiguous(),
        "action_chunk": reference["action_chunk"].float().contiguous(),
        "episode_id": list(reference["episode_id"]),
        "timestep": [int(value) for value in reference["timestep"].tolist()],
    }
    if reference.get("task_id"):
        arrays["task_id"] = [str(value) for value in reference["task_id"]]
    return arrays


def projected_hidden_bank(
    reference: dict[str, Any],
    embeddings: Tensor,
) -> dict[str, Any]:
    """Keep the reference actions and replace only the retrieval keys."""
    if embeddings.shape[0] != len(reference["episode_id"]):
        raise ValueError("projected embeddings do not match the reference bank length")
    arrays = {
        "z": embeddings.float().contiguous(),
        "action_chunk": reference["action_chunk"].float().contiguous(),
        "episode_id": list(reference["episode_id"]),
        "timestep": [int(value) for value in reference["timestep"].tolist()],
    }
    if reference.get("task_id"):
        arrays["task_id"] = [str(value) for value in reference["task_id"]]
    return arrays


def assert_same_memory_contents(left: dict[str, Any], right: dict[str, Any]) -> None:
    """Both encoders must store the same episodes, timesteps, and action chunks."""
    if left["episode_id"] != right["episode_id"]:
        raise AssertionError("encoders selected different memory episodes or order")
    if not np.array_equal(left["timestep"], right["timestep"]):
        raise AssertionError("encoders stored different timesteps")
    if not torch.allclose(left["action_chunk"], right["action_chunk"]):
        raise AssertionError("encoders stored different action chunks")
