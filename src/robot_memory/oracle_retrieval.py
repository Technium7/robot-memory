"""Cross-task oracle retrieval by action-chunk DTW.

The oracle index minimizes normalized DTW against the expert chunk. It is an
action-similarity oracle. It is not a guarantee that executing that memory
raises task success.
"""

from __future__ import annotations

import torch
from torch import Tensor


@torch.no_grad()
def dtw_distances(queries: Tensor, bank: Tensor) -> Tensor:
    """Normalized DTW from each query to every bank row.

    ``queries`` is ``(B, time, dim)`` and ``bank`` is ``(M, time, dim)``.
    The return is ``(B, M)``. Time length must match. This is the pairwise
    form of ``robot_memory.dtw`` without building a square matrix of queries.
    """
    if queries.ndim != 3 or bank.ndim != 3:
        raise ValueError("DTW expects (B, time, dim) and (M, time, dim)")
    if queries.shape[1:] != bank.shape[1:]:
        raise ValueError(f"DTW shape mismatch {tuple(queries.shape)} vs {tuple(bank.shape)}")
    if queries.shape[1] < 1 or bank.shape[0] < 1 or queries.shape[0] < 1:
        raise ValueError("DTW inputs must be non-empty")
    left = queries.float()
    right = bank.float()
    difference = left[:, None, :, None, :] - right[None, :, None, :, :]
    cost = difference.pow(2).sum(dim=-1).sqrt()
    _, _, time, _ = cost.shape
    dist = cost.new_full((queries.shape[0], bank.shape[0], time, time), float("inf"))
    length = cost.new_zeros((queries.shape[0], bank.shape[0], time, time))
    dist[:, :, 0, 0] = cost[:, :, 0, 0]
    length[:, :, 0, 0] = 1
    for i in range(time):
        for j in range(time):
            if i == 0 and j == 0:
                continue
            choices_d = []
            choices_l = []
            if i > 0:
                choices_d.append(dist[:, :, i - 1, j])
                choices_l.append(length[:, :, i - 1, j])
            if j > 0:
                choices_d.append(dist[:, :, i, j - 1])
                choices_l.append(length[:, :, i, j - 1])
            if i > 0 and j > 0:
                choices_d.append(dist[:, :, i - 1, j - 1])
                choices_l.append(length[:, :, i - 1, j - 1])
            stacked_d = torch.stack(choices_d, dim=0)
            choice = stacked_d.argmin(dim=0)
            chosen_d = stacked_d.gather(0, choice.unsqueeze(0)).squeeze(0)
            chosen_l = torch.stack(choices_l, dim=0).gather(0, choice.unsqueeze(0)).squeeze(0)
            dist[:, :, i, j] = cost[:, :, i, j] + chosen_d
            length[:, :, i, j] = chosen_l + 1
    return dist[:, :, -1, -1] / length[:, :, -1, -1].clamp_min(1)


@torch.no_grad()
def argmin_dtw(
    query: Tensor,
    bank: Tensor,
    allowed: Tensor,
    *,
    block: int = 4096,
) -> tuple[int, float]:
    """Index and distance of the allowed bank row closest to ``query`` in DTW.

    ``query`` is ``(time, dim)``, ``bank`` is ``(N, time, dim)``, and
    ``allowed`` is a boolean vector of length ``N``.
    """
    if query.ndim != 2 or bank.ndim != 3:
        raise ValueError("argmin_dtw expects query (time, dim) and bank (N, time, dim)")
    if allowed.shape != (bank.shape[0],) or allowed.dtype != torch.bool:
        raise ValueError(f"allowed must be a bool vector of length {bank.shape[0]}")
    if int(block) < 1:
        raise ValueError(f"block must be positive, got {block}")
    index = torch.nonzero(allowed, as_tuple=False).flatten()
    if index.numel() < 1:
        raise ValueError("argmin_dtw received no allowed rows")
    best_distance = None
    best_index = None
    query_batch = query.unsqueeze(0)
    for start in range(0, int(index.numel()), int(block)):
        selected = index[start : start + int(block)]
        distance = dtw_distances(query_batch, bank.index_select(0, selected)).reshape(-1)
        local = int(torch.argmin(distance).item())
        value = float(distance[local].item())
        if best_distance is None or value < best_distance:
            best_distance = value
            best_index = int(selected[local].item())
    if best_index is None or best_distance is None:
        raise RuntimeError("DTW search did not score a row")
    return best_index, best_distance


@torch.no_grad()
def argmax_cosine(query: Tensor, bank: Tensor, allowed: Tensor) -> tuple[int, float]:
    """Nearest neighbor under cosine similarity. Vectors are L2-normalized here."""
    if query.ndim != 1 or bank.ndim != 2 or query.shape[0] != bank.shape[1]:
        raise ValueError("cosine retrieval expects query (dim,) and bank (N, dim)")
    if allowed.shape != (bank.shape[0],) or allowed.dtype != torch.bool:
        raise ValueError("allowed mask does not match the bank")
    query_n = torch.nn.functional.normalize(query.float().reshape(1, -1), dim=-1)
    bank_n = torch.nn.functional.normalize(bank.float(), dim=-1)
    scores = (query_n @ bank_n.transpose(0, 1)).reshape(-1)
    scores = scores.masked_fill(~allowed, float("-inf"))
    if not torch.isfinite(scores).any():
        raise ValueError("cosine retrieval has no allowed row")
    index = int(torch.argmax(scores).item())
    return index, float(scores[index].item())


def select_query_rows(
    task_ids: list[str],
    episode_ids: list[str],
    timesteps: list[int],
    task: str,
    windows_per_episode: int,
) -> list[int]:
    """Evenly spaced windows from each of ``task``'s episodes, in episode order."""
    if windows_per_episode < 1:
        raise ValueError(f"windows_per_episode must be positive, got {windows_per_episode}")
    if not (len(task_ids) == len(episode_ids) == len(timesteps)):
        raise ValueError("task ids, episode ids, and timesteps have different lengths")
    grouped: dict[str, list[tuple[int, int]]] = {}
    for index, (row_task, episode, timestep) in enumerate(zip(task_ids, episode_ids, timesteps, strict=True)):
        if row_task != task:
            continue
        grouped.setdefault(episode, []).append((int(timestep), index))
    if not grouped:
        raise ValueError(f"{task} has no rows in the memory bank")
    chosen: list[int] = []
    for episode in sorted(grouped):
        rows = sorted(grouped[episode])
        if len(rows) <= windows_per_episode:
            chosen.extend(index for _timestep, index in rows)
            continue
        if windows_per_episode == 1:
            chosen.append(rows[len(rows) // 2][1])
            continue
        positions = [
            int(round(slot * (len(rows) - 1) / (windows_per_episode - 1)))
            for slot in range(windows_per_episode)
        ]
        # linspace rounding can collide on short episodes; keep the order stable.
        seen: set[int] = set()
        for position in positions:
            index = rows[position][1]
            if index not in seen:
                seen.add(index)
                chosen.append(index)
    return chosen
