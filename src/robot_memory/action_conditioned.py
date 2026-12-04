"""Scene and action encoders for cross-task retrieval.

The scene tower reads the pooled 960-D VLM prefix. The action tower reads the
first predicted actions, flattened over the four Meta-World command
dimensions. The fusion tower is L2-normalized, matching the existing
compressor. Cross-task pairs stay in the contrastive softmax.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from robot_memory.action_metrics import direction_cosine, gripper_abs_error, normalized_dtw
from robot_memory.contrastive import action_contrastive_loss
from robot_memory.compressors import l2_normalize

MODES = ("scene", "action", "both")


class ActionConditionedCompressor(nn.Module):
    """Small MLP fusion of a scene prefix and a predicted action prefix."""

    def __init__(
        self,
        *,
        mode: str = "both",
        scene_dim: int = 960,
        action_steps: int = 16,
        action_dim: int = 4,
        embed_dim: int = 64,
    ) -> None:
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if action_steps < 1 or action_dim < 1 or embed_dim < 1:
            raise ValueError("action steps, action dim, and embed dim must be positive")
        self.mode = mode
        self.scene_dim = int(scene_dim)
        self.action_steps = int(action_steps)
        self.action_dim = int(action_dim)
        self.embed_dim = int(embed_dim)
        flat = self.action_steps * self.action_dim
        self.scene_encoder = nn.Sequential(
            nn.LayerNorm(self.scene_dim),
            nn.Linear(self.scene_dim, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
        )
        self.action_encoder = nn.Sequential(
            nn.LayerNorm(flat),
            nn.Linear(flat, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
        )
        fused = 256 if mode == "both" else 128
        self.fusion = nn.Sequential(
            nn.LayerNorm(fused),
            nn.Linear(fused, 128),
            nn.GELU(),
            nn.Linear(128, self.embed_dim),
        )

    def encode_action(self, actions: Tensor) -> Tensor:
        """Flatten the leading action prefix. ``actions`` is ``(batch, time, dim)``."""
        if actions.ndim != 3 or actions.shape[-1] < self.action_dim:
            raise ValueError(f"actions must be (batch, time, >= {self.action_dim}), got {tuple(actions.shape)}")
        if actions.shape[1] < self.action_steps:
            raise ValueError(f"actions have {actions.shape[1]} steps, need {self.action_steps}")
        flat = actions[:, : self.action_steps, : self.action_dim].reshape(actions.shape[0], -1).float()
        return self.action_encoder(flat)

    def forward(self, scene: Tensor | None = None, actions: Tensor | None = None) -> Tensor:
        parts = []
        if self.mode in {"scene", "both"}:
            if scene is None or scene.ndim != 2 or scene.shape[-1] != self.scene_dim:
                raise ValueError(f"scene must be (batch, {self.scene_dim})")
            parts.append(self.scene_encoder(scene.float()))
        if self.mode in {"action", "both"}:
            if actions is None:
                raise ValueError(f"mode {self.mode} requires actions")
            parts.append(self.encode_action(actions))
        fused = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        return l2_normalize(self.fusion(fused))


def _mean_valid(values: Tensor, valid: Tensor) -> Tensor:
    if values.shape != valid.shape:
        raise ValueError("distance and valid mask must share a shape")
    counted = torch.where(valid, values, torch.zeros_like(values))
    return counted.sum() / valid.to(dtype=values.dtype).sum().clamp_min(1)


def direction_distance(actions: Tensor, *, window: int = 5, eps: float = 1e-2) -> Tensor:
    """Mean ``1 - cosine`` over short subwindows. Shape ``(batch, batch)``.

    A subwindow is ignored when either chunk barely moves, so an
    opposite-direction task is not a negative during a shared stationary
    approach. Pairs with no valid subwindow get the batch-mean distance of
    the pairs that do.
    """
    if actions.ndim != 3:
        raise ValueError(f"actions must be (batch, time, dim), got {tuple(actions.shape)}")
    count, length, _dim = actions.shape
    if window < 1:
        raise ValueError(f"window must be positive, got {window}")
    width = min(window, length)
    starts = list(range(0, length - width + 1, width)) or [0]
    total = actions.new_zeros((count, count))
    weight = actions.new_zeros((count, count))
    for start in starts:
        block = actions[:, start : start + width]
        # Pairwise summed XYZ.
        summed = block[..., :3].sum(dim=1)
        norm = summed.norm(dim=-1)
        cosine = (summed @ summed.transpose(0, 1)) / (norm[:, None] * norm[None, :]).clamp_min(1e-8)
        valid = (norm[:, None] >= eps) & (norm[None, :] >= eps)
        disagreement = (1.0 - cosine).clamp(0, 2)
        total = total + torch.where(valid, disagreement, torch.zeros_like(disagreement))
        weight = weight + valid.to(dtype=actions.dtype)
    observed = weight > 0
    filled = total / weight.clamp_min(1)
    fallback = _mean_valid(filled, observed)
    return torch.where(observed, filled, fallback.expand_as(filled))


def gripper_distance(actions: Tensor) -> Tensor:
    """Pairwise mean absolute gripper error. Shape ``(batch, batch)``."""
    grip = actions.float()[..., 3]
    return (grip[:, None, :] - grip[None, :, :]).abs().mean(dim=-1)


def combine_action_distances(
    dtw: Tensor,
    direction: Tensor | None = None,
    gripper: Tensor | None = None,
    *,
    direction_weight: float = 1.0,
    gripper_weight: float = 1.0,
    normalizer: dict[str, float] | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Sum distance terms after dividing each by its training-set mean.

    The returned normalizer is the one that was applied, so a later batch can
    reuse the training statistics instead of its own.
    """
    if dtw.ndim != 2 or dtw.shape[0] != dtw.shape[1]:
        raise ValueError(f"dtw must be square, got {tuple(dtw.shape)}")
    stats = dict(normalizer or {})
    if "dtw" not in stats:
        stats["dtw"] = float(dtw.detach().mean().clamp_min(1e-6).item())
    total = dtw / float(stats["dtw"])
    if direction is not None:
        if direction.shape != dtw.shape:
            raise ValueError("direction distance shape does not match DTW")
        if "direction" not in stats:
            stats["direction"] = float(direction.detach().mean().clamp_min(1e-6).item())
        total = total + float(direction_weight) * (direction / float(stats["direction"]))
    if gripper is not None:
        if gripper.shape != dtw.shape:
            raise ValueError("gripper distance shape does not match DTW")
        if "gripper" not in stats:
            stats["gripper"] = float(gripper.detach().mean().clamp_min(1e-6).item())
        total = total + float(gripper_weight) * (gripper / float(stats["gripper"]))
    return total, {key: float(value) for key, value in stats.items()}


def cross_task_contrastive_loss(
    embeddings: Tensor,
    actions: Tensor,
    *,
    tau_z: float,
    tau_a: float,
    episode_ids: list[str] | None = None,
    kind: str = "dtw",
    direction_weight: float = 1.0,
    gripper_weight: float = 1.0,
    normalizer: dict[str, float] | None = None,
    subwindow: int = 5,
) -> tuple[Tensor, Tensor, dict[str, float]]:
    """Soft-DTW contrastive loss. Cross-task pairs stay in the softmax.

    ``kind`` is ``dtw``, ``direction``, or ``direction_gripper``. Same-episode
    pairs are removed when ``episode_ids`` is set. Task identity is not a
    block, so a visually similar task with a different motion can be a
    negative only to the extent that the action distance says so.
    """
    if kind not in {"dtw", "direction", "direction_gripper"}:
        raise ValueError(f"unknown distance kind {kind!r}")
    dtw = normalized_dtw_matrix(actions)
    direction = direction_distance(actions, window=subwindow) if kind != "dtw" else None
    gripper = gripper_distance(actions) if kind == "direction_gripper" else None
    distances, stats = combine_action_distances(
        dtw,
        direction,
        gripper,
        direction_weight=direction_weight,
        gripper_weight=gripper_weight,
        normalizer=normalizer,
    )
    loss, _used = action_contrastive_loss(
        embeddings,
        actions,
        tau_z=tau_z,
        tau_a=tau_a,
        distances=distances,
        episode_ids=episode_ids,
        task_ids=None,
    )
    return loss, distances, stats


def normalized_dtw_matrix(actions: Tensor) -> Tensor:
    """Square normalized DTW on the four command dimensions."""
    from robot_memory.dtw import pairwise_dtw

    return pairwise_dtw(actions[..., :4].float())


def predicted_action_prefix(expert_commands: Tensor, delta: Tensor, steps: int = 16) -> Tensor:
    """Recover the cached first-step prediction and keep its leading prefix.

    ``delta`` is ``expert - prediction`` on the four command dimensions, the
    layout written by the residual bank. The mean cancels, so this is the
    prediction the action tower reads.
    """
    if steps < 1:
        raise ValueError(f"steps must be positive, got {steps}")
    if expert_commands.shape != delta.shape:
        raise ValueError(
            f"expert commands {tuple(expert_commands.shape)} and delta {tuple(delta.shape)} differ"
        )
    if expert_commands.shape[1] < steps:
        raise ValueError(f"chunks have {expert_commands.shape[1]} steps, need {steps}")
    return (expert_commands.float() - delta.float())[:, :steps]


def retrieval_quality(query_action: Tensor, retrieved_action: Tensor) -> dict[str, float]:
    """One-pair summary used when selecting an action-conditioned checkpoint."""
    cosine, valid = direction_cosine(query_action.unsqueeze(0), retrieved_action.unsqueeze(0))
    return {
        "dtw": float(normalized_dtw(query_action.unsqueeze(0), retrieved_action.unsqueeze(0))[0].item()),
        "direction_cosine": None if not bool(valid[0]) else float(cosine[0].item()),
        "gripper_abs": float(gripper_abs_error(query_action.unsqueeze(0), retrieved_action.unsqueeze(0))[0].item()),
    }
