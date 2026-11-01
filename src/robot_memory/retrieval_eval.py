"""Offline retrieval: random, raw pooled KV, and the two trained compressors."""

from __future__ import annotations

import time
from typing import Any

import torch
from torch import Tensor

from robot_memory.features import standardize
from robot_memory.train_loop import retrieval_dtw_against_bank


def score_retrieval(
    query_keys: Tensor,
    query_actions: Tensor,
    bank_keys: Tensor,
    bank_actions: Tensor,
    *,
    repeats: int = 50,
) -> dict[str, float]:
    metrics = retrieval_dtw_against_bank(query_keys, query_actions, bank_keys, bank_actions)
    # Expected DTW of a uniform draw over the bank.
    from robot_memory.dtw import dtw_between

    distances = dtw_between(query_actions.float(), bank_actions.float())
    metrics["random_mean_dtw"] = float(distances.mean().item())
    metrics["random_recall_at_1"] = 1.0 / bank_actions.shape[0]
    metrics["random_recall_at_5"] = min(5, bank_actions.shape[0]) / bank_actions.shape[0]
    query = torch.nn.functional.normalize(query_keys.float(), dim=-1)
    bank = torch.nn.functional.normalize(bank_keys.float(), dim=-1)
    if query.device.type == "cpu":
        query = query.contiguous()
        bank = bank.contiguous()
    start = time.perf_counter()
    for _ in range(repeats):
        (query @ bank.transpose(0, 1)).argmax(dim=-1)
    metrics["retrieval_ms"] = (time.perf_counter() - start) * 1000.0 / repeats
    metrics["embedding_bytes"] = int(bank_keys.shape[-1] * bank_keys.element_size())
    return metrics


def raw_keys(features: Tensor, stats: dict[str, Tensor], which: str) -> Tensor:
    if which == "raw_last_kv":
        return standardize(features[:, -1], stats["last_mean"], stats["last_std"])
    if which == "raw_all_kv":
        flat = features.reshape(features.shape[0], -1)
        return standardize(flat, stats["all_mean"], stats["all_std"])
    raise ValueError(which)


def summarize_method(name: str, metrics: dict[str, float], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    row = {"method": name, **metrics}
    if extra:
        row.update(extra)
    return row
