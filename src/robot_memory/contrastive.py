"""Soft contrastive loss between embedding similarity and action DTW."""

from __future__ import annotations

import torch
from torch import Tensor

from robot_memory.dtw import pairwise_dtw


def soft_targets(distances: Tensor, temperature: float) -> Tensor:
    """Row-wise softmax of ``-distance / temperature`` with the diagonal removed."""
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if distances.ndim != 2 or distances.shape[0] != distances.shape[1]:
        raise ValueError(f"distances must be square, got {tuple(distances.shape)}")
    if distances.shape[0] < 2:
        raise ValueError("contrastive targets need at least two samples")
    logits = -distances / temperature
    logits = logits.masked_fill(torch.eye(logits.shape[0], dtype=torch.bool, device=logits.device), float("-inf"))
    return torch.softmax(logits, dim=-1)


def embedding_probs(embeddings: Tensor, temperature: float) -> Tensor:
    """Row-wise softmax of cosine logits. Embeddings must already be L2-normalized."""
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    logits = embeddings @ embeddings.transpose(0, 1) / temperature
    logits = logits.masked_fill(torch.eye(logits.shape[0], dtype=torch.bool, device=logits.device), float("-inf"))
    return torch.softmax(logits, dim=-1)


def _finite_softmax(logits: Tensor) -> Tensor:
    finite = torch.isfinite(logits)
    safe = logits.masked_fill(~finite, 0.0)
    weights = torch.softmax(safe, dim=-1) * finite.to(dtype=logits.dtype)
    return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def contrastive_block_mask(
    count: int,
    episode_ids: list[str] | None,
    task_ids: list[str] | None,
    device: torch.device,
) -> Tensor:
    """Pairs removed from both softmax normalizers.

    The diagonal is always removed. Same-episode pairs are removed when
    ``episode_ids`` is set. Cross-task pairs are removed when ``task_ids`` is
    set, so an unrelated task's action chunk is not a positive and does not
    enter the partition function.
    """
    blocked = torch.eye(count, dtype=torch.bool, device=device)
    if episode_ids is not None:
        if len(episode_ids) != count:
            raise ValueError("episode ids and embeddings have different lengths")
        for left, episode in enumerate(episode_ids):
            for right in range(left + 1, count):
                if episode_ids[right] == episode:
                    blocked[left, right] = True
                    blocked[right, left] = True
    if task_ids is not None:
        if len(task_ids) != count:
            raise ValueError("task ids and embeddings have different lengths")
        for left, task in enumerate(task_ids):
            for right in range(count):
                if left != right and task_ids[right] != task:
                    blocked[left, right] = True
    return blocked


def _blocked_pairs(count: int, episode_ids: list[str] | None, device: torch.device) -> Tensor:
    return contrastive_block_mask(count, episode_ids, None, device)


def action_contrastive_loss(
    embeddings: Tensor,
    actions: Tensor,
    *,
    tau_z: float,
    tau_a: float,
    distances: Tensor | None = None,
    episode_ids: list[str] | None = None,
    task_ids: list[str] | None = None,
) -> tuple[Tensor, Tensor]:
    """Return the soft contrastive loss and the DTW matrix.

    ``embeddings`` is ``(batch, dim)`` and L2-normalized. ``actions`` is
    ``(batch, horizon, action_dim)``. The diagonal is excluded from both
    distributions. When ``episode_ids`` is set, same-episode pairs are excluded
    too, so every term in the loss compares different episodes. When
    ``task_ids`` is set, cross-task pairs are excluded from the normalizer.
    The only objective is cross-entropy of ``p`` under ``q``.
    """
    if embeddings.ndim != 2:
        raise ValueError(f"embeddings must be (batch, dim), got {tuple(embeddings.shape)}")
    if actions.shape[0] != embeddings.shape[0]:
        raise ValueError("actions and embeddings have different batch sizes")
    if distances is None:
        distances = pairwise_dtw(actions)
    blocked = contrastive_block_mask(embeddings.shape[0], episode_ids, task_ids, embeddings.device)
    target_logits = (-distances / tau_a).masked_fill(blocked, float("-inf"))
    valid = torch.isfinite(target_logits).any(dim=-1)
    if not bool(valid.any()):
        if task_ids is not None:
            raise ValueError("contrastive batch has no same-task pairs")
        raise ValueError("contrastive batch has no cross-episode pairs")
    targets = _finite_softmax(target_logits)
    logits = embeddings @ embeddings.transpose(0, 1) / tau_z
    logits = logits.masked_fill(blocked, float("-inf"))
    log_probs = torch.log_softmax(logits, dim=-1)
    # Excluded pairs are zero in the target. Zero times -inf from log_softmax would be NaN.
    log_probs = log_probs.masked_fill(blocked, 0.0)
    targets = targets.masked_fill(blocked, 0.0)
    loss = -(targets * log_probs).sum(dim=-1)[valid].mean()
    return loss, distances.detach()


def single_positive_infonce_loss(
    embeddings: Tensor,
    actions: Tensor,
    *,
    tau_z: float,
    distances: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """InfoNCE with one positive: the other row whose action DTW is smallest.

    The soft loss puts mass on every other action. This loss gives the whole
    positive mass to ``argmin`` DTW, excluding the row itself. Ties keep the
    lowest index. ``tau_z`` is the cosine temperature.
    """
    if embeddings.ndim != 2:
        raise ValueError(f"embeddings must be (batch, dim), got {tuple(embeddings.shape)}")
    if actions.shape[0] != embeddings.shape[0]:
        raise ValueError("actions and embeddings have different batch sizes")
    if tau_z <= 0:
        raise ValueError(f"temperature must be positive, got {tau_z}")
    if embeddings.shape[0] < 2:
        raise ValueError("InfoNCE needs at least two samples")
    if distances is None:
        distances = pairwise_dtw(actions)
    if distances.shape != (embeddings.shape[0], embeddings.shape[0]):
        raise ValueError(f"distances must be {(embeddings.shape[0], embeddings.shape[0])}, got {tuple(distances.shape)}")
    eye = torch.eye(distances.shape[0], dtype=torch.bool, device=distances.device)
    positive = distances.masked_fill(eye, float("inf")).argmin(dim=-1)
    logits = embeddings @ embeddings.transpose(0, 1) / tau_z
    logits = logits.masked_fill(eye, float("-inf"))
    log_probs = torch.log_softmax(logits, dim=-1)
    index = torch.arange(logits.shape[0], device=logits.device)
    loss = -log_probs[index, positive].mean()
    return loss, distances.detach()
