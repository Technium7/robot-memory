"""Action-supervised compressor E_phi for retrieving action chunks.

The target similarity comes from future actions, w_ij = exp(-d_ij / tau_A), with
d_ij from dynamic time warping or Euclidean distance. The loss pulls the latent
distribution p_ij toward the normalized w_ij. Distances are divided by the chunk
length, so tau_A does not depend on it.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def dtw_distances(chunks_a: Tensor, chunks_b: Tensor) -> Tensor:
    """Return (N, M) DTW distances between (N, K, D) and (M, K, D) chunks."""
    if chunks_a.shape[1:] != chunks_b.shape[1:]:
        raise ValueError(f"chunk shapes differ: {tuple(chunks_a.shape)} and {tuple(chunks_b.shape)}")
    length = chunks_a.shape[1]
    # (N, M, K, K): cost of matching step i of a with step j of b.
    cost = torch.linalg.vector_norm(chunks_a[:, None, :, None, :] - chunks_b[None, :, None, :, :], dim=-1)
    row = cost[:, :, 0, :].cumsum(dim=-1)
    for i in range(1, length):
        current = [row[:, :, 0] + cost[:, :, i, 0]]
        for j in range(1, length):
            best = torch.minimum(torch.minimum(row[:, :, j], row[:, :, j - 1]), current[-1])
            current.append(best + cost[:, :, i, j])
        row = torch.stack(current, dim=-1)
    return row[:, :, -1] / length


def euclidean_distances(chunks_a: Tensor, chunks_b: Tensor) -> Tensor:
    """Return (N, M) distances between chunks compared step by step."""
    if chunks_a.shape[1:] != chunks_b.shape[1:]:
        raise ValueError(f"chunk shapes differ: {tuple(chunks_a.shape)} and {tuple(chunks_b.shape)}")
    difference = chunks_a[:, None] - chunks_b[None, :]
    return torch.linalg.vector_norm(difference, dim=-1).sum(dim=-1) / chunks_a.shape[1]


def contrastive_loss(latents: Tensor, distances: Tensor, tau_a: float, tau_z: float) -> Tensor:
    """Return the mean over i of -sum_{j != i} q_ij log p_ij."""
    count = latents.shape[0]
    if count < 2:
        raise ValueError("the loss needs at least two samples")
    if distances.shape != (count, count):
        raise ValueError(f"distances must have shape ({count}, {count}), got {tuple(distances.shape)}")
    normalized = F.normalize(latents, dim=-1)
    self_mask = torch.eye(count, dtype=torch.bool, device=latents.device)
    log_p = (normalized @ normalized.T / tau_z).masked_fill(self_mask, float("-inf")).log_softmax(dim=-1)
    # exp(-d / tau) can underflow to zero for every neighbor, and the log form cannot.
    q = (-distances / tau_a).masked_fill(self_mask, float("-inf")).softmax(dim=-1)
    return -(q * log_p.masked_fill(self_mask, 0.0)).sum(dim=-1).mean()


class Compressor(nn.Module):
    """Small MLP from a pooled hidden state to a latent."""

    def __init__(self, input_dim: int, latent_dim: int = 64, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.net(hidden)


def retrieve(queries: Tensor, memory: Tensor) -> Tensor:
    """Return the index of the most cosine-similar memory entry per query."""
    return (F.normalize(queries, dim=-1) @ F.normalize(memory, dim=-1).T).argmax(dim=-1)
