"""Normalized dynamic time warping for action chunks.

The distance is the optimal warping cost divided by the length of that
warping path. Equal-length chunks are the training case. The result is
detached from the compressor: it builds the soft target, not a path that
backpropagates into SmolVLA.
"""

from __future__ import annotations

import torch
from torch import Tensor


def pairwise_dtw(actions: Tensor, *, block: int = 64) -> Tensor:
    """Pairwise normalized DTW for ``actions`` of shape ``(n, time, dim)``."""
    if actions.ndim != 3:
        raise ValueError(f"actions must be (n, time, dim), got {tuple(actions.shape)}")
    return dtw_between(actions, actions, block=block)


def dtw_between(left: Tensor, right: Tensor, *, block: int = 64) -> Tensor:
    """Normalized DTW between every row of ``left`` and every row of ``right``.

    Both tensors have shape ``(n, time, dim)`` and ``(m, time, dim)``. Time
    length must match. The return has shape ``(n, m)``.
    """
    if left.ndim != 3 or right.ndim != 3:
        raise ValueError("DTW inputs must have shape (n, time, dim)")
    if left.shape[1] != right.shape[1] or left.shape[2] != right.shape[2]:
        raise ValueError(f"DTW shape mismatch {tuple(left.shape)} vs {tuple(right.shape)}")
    if left.shape[1] < 1:
        raise ValueError("DTW time length must be positive")
    device = left.device
    dtype = torch.float32
    left = left.to(dtype=dtype)
    right = right.to(dtype=dtype)
    rows = []
    for start in range(0, left.shape[0], block):
        stop = min(start + block, left.shape[0])
        cols = []
        for col_start in range(0, right.shape[0], block):
            col_stop = min(col_start + block, right.shape[0])
            cols.append(_dtw_block(left[start:stop], right[col_start:col_stop]))
        rows.append(torch.cat(cols, dim=1))
    return torch.cat(rows, dim=0).to(device=device)


def paired_dtw(left: Tensor, right: Tensor) -> Tensor:
    """DTW between ``left[i]`` and ``right[i]`` only. Both are ``(n, time, dim)``."""
    if left.shape != right.shape or left.ndim != 3:
        raise ValueError(f"paired DTW expects matching (n, time, dim), got {tuple(left.shape)} and {tuple(right.shape)}")
    cost = (left[:, :, None, :] - right[:, None, :, :]).pow(2).sum(dim=-1).sqrt()
    count, time, _ = cost.shape
    dist = cost.new_full((count, time, time), float("inf"))
    length = cost.new_zeros((count, time, time))
    dist[:, 0, 0] = cost[:, 0, 0]
    length[:, 0, 0] = 1
    for i in range(time):
        for j in range(time):
            if i == 0 and j == 0:
                continue
            choices_d = []
            choices_l = []
            if i > 0:
                choices_d.append(dist[:, i - 1, j])
                choices_l.append(length[:, i - 1, j])
            if j > 0:
                choices_d.append(dist[:, i, j - 1])
                choices_l.append(length[:, i, j - 1])
            if i > 0 and j > 0:
                choices_d.append(dist[:, i - 1, j - 1])
                choices_l.append(length[:, i - 1, j - 1])
            stacked_d = torch.stack(choices_d, dim=0)
            choice = stacked_d.argmin(dim=0)
            chosen_d = stacked_d.gather(0, choice.unsqueeze(0)).squeeze(0)
            chosen_l = torch.stack(choices_l, dim=0).gather(0, choice.unsqueeze(0)).squeeze(0)
            dist[:, i, j] = cost[:, i, j] + chosen_d
            length[:, i, j] = chosen_l + 1
    return dist[:, -1, -1] / length[:, -1, -1].clamp_min(1)


def _dtw_block(left: Tensor, right: Tensor) -> Tensor:
    # cost[n, m, i, j] = ||left[n, i] - right[m, j]||_2
    difference = left[:, None, :, None, :] - right[None, :, None, :, :]
    cost = difference.pow(2).sum(dim=-1).sqrt()
    n, m, time, _ = cost.shape
    dist = cost.new_full((n, m, time, time), float("inf"))
    length = cost.new_zeros((n, m, time, time))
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
            best = stacked_d.argmin(dim=0)
            chosen_d = stacked_d.gather(0, best.unsqueeze(0)).squeeze(0)
            chosen_l = torch.stack(choices_l, dim=0).gather(0, best.unsqueeze(0)).squeeze(0)
            dist[:, :, i, j] = cost[:, :, i, j] + chosen_d
            length[:, :, i, j] = chosen_l + 1
    return dist[:, :, -1, -1] / length[:, :, -1, -1].clamp_min(1)
