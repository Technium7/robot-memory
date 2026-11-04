"""Rank agreement between cosine and action DTW, and mean-centered cosine.

Pairs from the same episode overlap when their start times differ by less
than the action horizon. Those pairs are excluded. Cross-episode pairs are
reported on their own. Mean centering subtracts the mean of the L2-normalized
bank and L2-normalizes again.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import Tensor

from robot_memory.dtw import dtw_between


def overlapping_pairs(episode_ids: list[str], timesteps: list[int], horizon: int) -> np.ndarray:
    """True when two windows share an episode and their horizons overlap.

    The diagonal is included. A gap equal to ``horizon`` does not overlap:
    the windows are ``[t, t + horizon)`` and ``[t + horizon, t + 2 horizon)``.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be positive, got {horizon}")
    if len(episode_ids) != len(timesteps):
        raise ValueError("episode ids and timesteps have different lengths")
    episodes = np.asarray(episode_ids)
    times = np.asarray(timesteps, dtype=np.int64)
    same = episodes[:, None] == episodes[None, :]
    return same & (np.abs(times[:, None] - times[None, :]) < horizon)


def cross_episode_pairs(episode_ids: list[str]) -> np.ndarray:
    episodes = np.asarray(episode_ids)
    return episodes[:, None] != episodes[None, :]


_CENTER_EPS = 1e-6


def batch_center(embeddings: Tensor) -> Tensor:
    """Subtract this batch's mean and L2-normalize. Gradients flow through the mean."""
    if embeddings.ndim != 2 or embeddings.shape[0] < 2:
        raise ValueError(f"batch centering needs at least two embeddings, got {tuple(embeddings.shape)}")
    unit = torch.nn.functional.normalize(embeddings.float(), dim=-1, eps=_CENTER_EPS)
    return torch.nn.functional.normalize(unit - unit.mean(dim=0), dim=-1, eps=_CENTER_EPS)


class EmaEmbeddingCenter:
    """Running mean of raw normalized embeddings. The mean is stopped for the loss.

    Training centers with the mean from previous steps, then updates it from
    the detached raw embeddings after a successful optimizer step:

        mu <- m * mu + (1 - m) * mean(z_batch)
        z_tilde = normalize(z - stopgrad(mu))
    """

    def __init__(self, mean: Tensor, momentum: float = 0.99) -> None:
        if not math.isfinite(float(momentum)) or not 0.0 <= float(momentum) < 1.0:
            raise ValueError(f"EMA momentum must be in [0, 1), got {momentum}")
        vector = mean.detach().float().reshape(-1).cpu().clone()
        if vector.numel() < 1 or not bool(torch.isfinite(vector).all()):
            raise ValueError("EMA mean must be a finite vector")
        self.momentum = float(momentum)
        self.mean = vector

    def center(self, embeddings: Tensor) -> Tensor:
        """Center a batch. Gradients flow into ``embeddings`` and stop at the mean."""
        if embeddings.ndim != 2 or int(embeddings.shape[-1]) != int(self.mean.numel()):
            raise ValueError(
                f"EMA center expected (*, {self.mean.numel()}), got {tuple(embeddings.shape)}"
            )
        unit = torch.nn.functional.normalize(embeddings.float(), dim=-1, eps=_CENTER_EPS)
        mean = self.mean.detach().to(device=unit.device, dtype=unit.dtype)
        return torch.nn.functional.normalize(unit - mean, dim=-1, eps=_CENTER_EPS)

    def update(self, embeddings: Tensor) -> None:
        """Fold this batch's detached raw embeddings into the mean."""
        if embeddings.ndim != 2 or embeddings.shape[0] < 1:
            raise ValueError(f"EMA update needs a batch of embeddings, got {tuple(embeddings.shape)}")
        if int(embeddings.shape[-1]) != int(self.mean.numel()):
            raise ValueError(
                f"EMA update expected dim {self.mean.numel()}, got {int(embeddings.shape[-1])}"
            )
        unit = torch.nn.functional.normalize(embeddings.detach().float(), dim=-1, eps=_CENTER_EPS)
        batch_mean = unit.mean(dim=0).to(device=self.mean.device, dtype=self.mean.dtype)
        with torch.no_grad():
            self.mean.mul_(self.momentum).add_(batch_mean, alpha=1.0 - self.momentum)


def checkpoint_retrieval_center(checkpoint: dict) -> tuple[Tensor | None, str | None]:
    """Mean to subtract at retrieval, and where it came from.

    EMA checkpoints win over a stored post-hoc mean. Checkpoints that predate
    both centering modes return no mean.
    """
    if checkpoint.get("ema_centered"):
        values = checkpoint.get("ema_mean")
        if not values:
            raise ValueError("EMA-centered checkpoint is missing ema_mean")
        return torch.tensor(values, dtype=torch.float32), "ema"
    values = checkpoint.get("center_mean")
    if values:
        return torch.tensor(values, dtype=torch.float32), "compressor_train"
    return None, None


def mean_center_embeddings(embeddings: Tensor) -> tuple[Tensor, Tensor]:
    """Subtract the mean of the unit embeddings and L2-normalize again.

    The mean is computed on the bank that is passed in. Callers apply that
    same vector to queries with ``apply_mean_center``.
    """
    unit = torch.nn.functional.normalize(embeddings.float(), dim=-1)
    mean = unit.mean(dim=0)
    return apply_mean_center(unit, mean), mean


def apply_mean_center(embeddings: Tensor, mean: Tensor) -> Tensor:
    unit = torch.nn.functional.normalize(embeddings.float(), dim=-1)
    shifted = unit - mean.to(device=unit.device, dtype=unit.dtype)
    length = shifted.norm(dim=-1)
    if bool((length <= 1e-8).any()):
        raise ValueError("mean centering produced a zero embedding")
    return shifted / length[:, None]


def cosine_offdiag_summary(embeddings: Tensor) -> dict[str, float]:
    """Off-diagonal cosine of unit embeddings, plus the shared-direction length."""
    unit = torch.nn.functional.normalize(embeddings.float(), dim=-1)
    count = int(unit.shape[0])
    if count < 2:
        raise ValueError("cosine summary needs at least two embeddings")
    gram = unit @ unit.transpose(0, 1)
    off = gram[~torch.eye(count, dtype=torch.bool)]
    values = off.detach().cpu().numpy()
    quantiles = np.quantile(values, [0.0, 0.01, 0.05, 0.5, 0.95, 0.99, 1.0])
    return {
        "n": count,
        "mean_direction_norm": float(unit.mean(dim=0).norm().item()),
        "min": float(quantiles[0]),
        "p01": float(quantiles[1]),
        "p05": float(quantiles[2]),
        "p50": float(quantiles[3]),
        "p95": float(quantiles[4]),
        "p99": float(quantiles[5]),
        "max": float(quantiles[6]),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "fraction_below_0": float(np.mean(values < 0.0)),
        "fraction_above_0_9": float(np.mean(values > 0.9)),
    }


def query_rank_correlation(cosine: np.ndarray, dtw: np.ndarray) -> dict[str, float | int | None]:
    """Spearman of cosine with negative DTW for a query-by-memory matrix.

    Every column is an eligible memory. Held-out queries are already other
    episodes, so there is no same-episode pair to drop.
    """
    if cosine.shape != dtw.shape or cosine.ndim != 2:
        raise ValueError("cosine and DTW must share shape (queries, memory)")
    per_query = []
    for row in range(cosine.shape[0]):
        value = _spearman(cosine[row], -dtw[row])
        if value is not None:
            per_query.append(value)
    array = np.asarray(per_query, dtype=np.float64)
    return {
        "n_pairs": int(cosine.size),
        "pooled_spearman": _spearman(cosine.reshape(-1), -dtw.reshape(-1)),
        "n_queries": int(array.size),
        "per_query_mean": None if array.size == 0 else float(array.mean()),
        "per_query_median": None if array.size == 0 else float(np.median(array)),
        "per_query_p10": None if array.size == 0 else float(np.quantile(array, 0.10)),
        "fraction_positive": None if array.size == 0 else float(np.mean(array > 0.0)),
    }


def rank_correlation(cosine: np.ndarray, dtw: np.ndarray, keep: np.ndarray) -> dict[str, float | int | None]:
    """Spearman correlation of cosine with negative DTW on the pairs in ``keep``.

    Pooled correlation counts each unordered pair once. Per-query correlation
    ranks the partners of each row and then averages those coefficients.
    """
    if cosine.shape != dtw.shape or cosine.shape != keep.shape or cosine.ndim != 2:
        raise ValueError("cosine, DTW, and keep must share shape (n, n)")
    if cosine.shape[0] != cosine.shape[1]:
        raise ValueError("rank correlation expects a square pair matrix")
    upper = np.triu(keep, k=1)
    pooled = _spearman(cosine[upper], -dtw[upper])
    per_query = []
    for row in range(cosine.shape[0]):
        cols = keep[row]
        if int(np.count_nonzero(cols)) < 3:
            continue
        value = _spearman(cosine[row, cols], -dtw[row, cols])
        if value is not None:
            per_query.append(value)
    array = np.asarray(per_query, dtype=np.float64)
    return {
        "n_pairs": int(np.count_nonzero(upper)),
        "pooled_spearman": pooled,
        "n_queries": int(array.size),
        "per_query_mean": None if array.size == 0 else float(array.mean()),
        "per_query_median": None if array.size == 0 else float(np.median(array)),
        "per_query_p10": None if array.size == 0 else float(np.quantile(array, 0.10)),
        "fraction_positive": None if array.size == 0 else float(np.mean(array > 0.0)),
    }


def retrieval_from_matrices(similarity: Tensor, distances: Tensor, *, top_k: int = 5) -> dict[str, float]:
    """Top-1 cosine retrieval scored by DTW and by agreement with the DTW neighbor."""
    if similarity.shape != distances.shape or similarity.ndim != 2:
        raise ValueError("similarity and distances must share shape (queries, memory)")
    retrieved = similarity.argmax(dim=-1)
    truth = distances.argmin(dim=-1)
    index = torch.arange(similarity.shape[0])
    k = min(top_k, similarity.shape[1])
    top = similarity.topk(k, dim=-1).indices
    chosen = distances[index, retrieved]
    return {
        "mean_dtw": float(chosen.mean().item()),
        "recall_at_1": float((retrieved == truth).float().mean().item()),
        "recall_at_5": float((top == truth[:, None]).any(dim=-1).float().mean().item()),
        "mean_top_cosine": float(similarity[index, retrieved].mean().item()),
        "n_queries": int(similarity.shape[0]),
        "n_memory": int(similarity.shape[1]),
    }


def centering_recommendation(raw: dict[str, float], centered: dict[str, float]) -> str:
    """Whether held-out retrieval supports replacing cosine with the centered score.

    Mean DTW has to fall and recall@1 must not fall. A move smaller than 0.005
    DTW and 0.01 recall is left as no retrieval difference.
    """
    dtw_delta = float(centered["mean_dtw"]) - float(raw["mean_dtw"])
    recall_delta = float(centered["recall_at_1"]) - float(raw["recall_at_1"])
    if abs(dtw_delta) < 0.005 and abs(recall_delta) < 0.01:
        return "no_retrieval_difference"
    if dtw_delta < 0.0 and recall_delta >= 0.0:
        return "use_centering"
    return "keep_uncentered"


def pairwise_action_dtw(actions: Tensor, *, block: int = 128, workers: int = 1) -> Tensor:
    """Symmetric normalized DTW. ``actions`` is ``(n, time, dim)``."""
    return action_dtw_between(actions, actions, block=block, workers=workers)


def action_dtw_between(left: Tensor, right: Tensor, *, block: int = 128, workers: int = 1) -> Tensor:
    """Normalized DTW between every row of ``left`` and every row of ``right``."""
    if block < 1:
        raise ValueError(f"block must be positive, got {block}")
    if workers < 1:
        raise ValueError(f"workers must be positive, got {workers}")
    left = left.float().cpu().contiguous()
    right = right.float().cpu().contiguous()
    rows = left.shape[0]
    cols = right.shape[0]
    out = torch.empty((rows, cols), dtype=torch.float32)
    jobs = [
        (row_start, min(row_start + block, rows), col_start, min(col_start + block, cols))
        for row_start in range(0, rows, block)
        for col_start in range(0, cols, block)
    ]

    def run(job: tuple[int, int, int, int]) -> tuple[int, int, int, int, Tensor]:
        row_start, row_stop, col_start, col_stop = job
        distance = dtw_between(left[row_start:row_stop], right[col_start:col_stop]).cpu()
        return row_start, row_stop, col_start, col_stop, distance

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        if workers == 1:
            finished = [run(job) for job in jobs]
        else:
            with ThreadPoolExecutor(workers) as pool:
                finished = list(pool.map(run, jobs))
    finally:
        torch.set_num_threads(previous)
    for row_start, row_stop, col_start, col_stop, distance in finished:
        out[row_start:row_stop, col_start:col_stop] = distance
    return out


def _spearman(left: np.ndarray, right: np.ndarray) -> float | None:
    if left.shape != right.shape or left.ndim != 1 or left.shape[0] < 3:
        return None
    if float(np.ptp(left)) == 0.0 or float(np.ptp(right)) == 0.0:
        return None
    coefficient = spearmanr(left, right).statistic
    if not np.isfinite(coefficient):
        return None
    return float(coefficient)
