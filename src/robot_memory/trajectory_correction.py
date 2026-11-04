"""Trajectory-level XYZ translation and Z rotation for a retrieved chunk.

Meta-World XYZ commands are displacements. SawyerXYZEnv clips each command to
[-1, 1] and multiplies by ``action_scale`` (0.01 m) before moving the mocap.
Adding one translation to every step would accumulate across the chunk. This
module instead rotates the cumulative displacement and spreads a single
translation along the chunk with a smoothstep, then converts back to deltas.

The gripper command is copied through. Padding past the valid horizon is left
unchanged so a repeated final action does not absorb the translation.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from robot_memory.embedding_geometry import apply_mean_center

# SawyerXYZEnv.action_scale. One command unit, after the [-1, 1] clip, is 1 cm.
ENV_ACTION_SCALE = 0.01
# Above the p95 final-offset between peg demonstrations, and below the workspace.
DEFAULT_TRANSLATION_LIMIT = (0.25, 0.25, 0.25)
DEFAULT_ROTATION_LIMIT = math.pi / 2
# Recorded expert commands reach about 10. Beyond this the correction is rejected.
DEFAULT_ACTION_ABS_LIMIT = 12.0
# Integrated command path, in meters. The hand workspace is well under 1 m.
DEFAULT_PATH_LIMIT = 1.5
CORRECTION_MODES = ("rigid", "translation", "rotation")


class TrajectoryCorrectionNet(nn.Module):
    """Map a query/memory pair to one XYZ translation and one Z rotation.

    The input is ``[z_q, z_m, z_q - z_m, z_q * z_m]``. Outputs are tanh-bounded.
    A gate mixes the prediction toward identity. At zero-initialized output the
    translation and rotation are zero, so the corrected chunk matches the input.
    """

    predicts_trajectory_correction = True

    def __init__(
        self,
        embedding_dim: int = 64,
        *,
        mode: str = "rigid",
        translation_limit: tuple[float, float, float] = DEFAULT_TRANSLATION_LIMIT,
        rotation_limit: float = DEFAULT_ROTATION_LIMIT,
        use_gate: bool = True,
    ) -> None:
        super().__init__()
        if mode not in CORRECTION_MODES:
            raise ValueError(f"mode must be one of {CORRECTION_MODES}, got {mode!r}")
        if rotation_limit <= 0:
            raise ValueError(f"rotation limit must be positive, got {rotation_limit}")
        limit = torch.tensor(translation_limit, dtype=torch.float32)
        if limit.shape != (3,) or bool((limit <= 0).any()):
            raise ValueError(f"translation limit must be three positive meters, got {translation_limit}")
        self.mode = mode
        self.use_gate = bool(use_gate)
        self.embedding_dim = int(embedding_dim)
        out_dim = 5 if self.use_gate else 4
        self.net = nn.Sequential(
            nn.Linear(self.embedding_dim * 4, 128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, out_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("translation_limit", limit)
        self.register_buffer("rotation_limit", torch.tensor(float(rotation_limit), dtype=torch.float32))

    def forward(self, z_query: Tensor, z_memory: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if z_query.shape != z_memory.shape or z_query.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"embeddings must share shape (..., {self.embedding_dim}), "
                f"got {tuple(z_query.shape)} and {tuple(z_memory.shape)}"
            )
        features = torch.cat([z_query, z_memory, z_query - z_memory, z_query * z_memory], dim=-1)
        raw = self.net(features)
        translation = torch.tanh(raw[..., 0:3]) * self.translation_limit
        theta = torch.tanh(raw[..., 3]) * self.rotation_limit
        if self.use_gate:
            gate = torch.sigmoid(raw[..., 4])
        else:
            gate = torch.ones_like(theta)
        if self.mode == "rotation":
            translation = torch.zeros_like(translation)
        if self.mode == "translation":
            theta = torch.zeros_like(theta)
        return translation * gate.unsqueeze(-1), theta * gate, gate


def prepare_correction_embeddings(
    query: Tensor,
    memory: Tensor,
    center_mean: Tensor | None,
    *,
    already_centered: bool,
) -> tuple[Tensor, Tensor]:
    """Center a pair once. Retrieval already returns centered vectors."""
    if already_centered or center_mean is None:
        return query, memory
    return apply_mean_center(query, center_mean), apply_mean_center(memory, center_mean)


def rotate_z_points(points: Tensor, theta: Tensor) -> Tensor:
    """Rotate XYZ points about Z. ``theta`` broadcasts over the leading dims."""
    cosine = torch.cos(theta)
    sine = torch.sin(theta)
    while cosine.ndim < points.ndim - 1:
        cosine = cosine.unsqueeze(-1)
        sine = sine.unsqueeze(-1)
    x, y, z = points.unbind(dim=-1)
    return torch.stack([cosine * x - sine * y, sine * x + cosine * y, z], dim=-1)


def smoothstep_weights(length: int, *, device, dtype) -> Tensor:
    """``w_k`` for ``k = 0 .. length``. ``w_0 = 0`` and ``w_length = 1``."""
    if length < 1:
        raise ValueError(f"trajectory length must be positive, got {length}")
    steps = torch.arange(length + 1, device=device, dtype=dtype)
    fraction = steps / float(length)
    return 3.0 * fraction.square() - 2.0 * fraction.pow(3)


def cumulative_displacement(deltas: Tensor, action_scale: float) -> Tensor:
    """``P_k = scale * sum_{t < k} delta_t``, including ``P_0 = 0``."""
    if action_scale <= 0:
        raise ValueError(f"action scale must be positive, got {action_scale}")
    summed = float(action_scale) * torch.cumsum(deltas, dim=-2)
    zeros = summed.new_zeros(*summed.shape[:-2], 1, summed.shape[-1])
    return torch.cat([zeros, summed], dim=-2)


def valid_action_length(actions: Tensor) -> int:
    """Drop a suffix of exact repeated rows, which is how chunks are padded."""
    if actions.ndim != 2 or actions.shape[0] < 1:
        raise ValueError(f"actions must be (time, dim), got {tuple(actions.shape)}")
    length = int(actions.shape[0])
    while length > 1 and torch.equal(actions[length - 1], actions[length - 2]):
        length -= 1
    return length


def apply_trajectory_correction(
    actions: Tensor,
    translation: Tensor,
    theta: Tensor,
    *,
    action_scale: float = ENV_ACTION_SCALE,
    valid_length: int | None = None,
    translation_limit: Tensor | None = None,
    rotation_limit: float | None = None,
    action_abs_limit: float = DEFAULT_ACTION_ABS_LIMIT,
    path_limit: float = DEFAULT_PATH_LIMIT,
) -> tuple[Tensor, dict]:
    """Correct raw xyz+gripper deltas. Returns the original chunk on fallback.

    ``actions`` is ``(time, 4)``. Only the first ``valid_length`` steps move.
    """
    if actions.ndim != 2 or actions.shape[-1] != 4:
        raise ValueError(f"actions must be (time, 4), got {tuple(actions.shape)}")
    total = int(actions.shape[0])
    length = total if valid_length is None else int(valid_length)
    if length < 1 or length > total:
        raise ValueError(f"valid length must be in 1..{total}, got {length}")
    delta = translation.detach().float().reshape(3).to(device=actions.device, dtype=actions.dtype)
    angle = theta.detach().float().reshape(()).to(device=actions.device, dtype=actions.dtype)
    if float(delta.abs().max()) == 0.0 and float(angle.abs()) == 0.0:
        return actions, {
            "fallback": False,
            "saturated": False,
            "exceeds_action_abs": False,
            "exceeds_path": False,
            "path_meters": 0.0,
            "translation": [0.0, 0.0, 0.0],
            "theta": 0.0,
            "valid_length": length,
            "fraction_abs_above_one": float((actions[:length, :3].abs() > 1.0).float().mean().item()),
            "original_fraction_abs_above_one": float((actions[:length, :3].abs() > 1.0).float().mean().item()),
        }
    xyz = actions[:length, :3]
    positions = cumulative_displacement(xyz, action_scale)
    weights = smoothstep_weights(length, device=actions.device, dtype=actions.dtype)
    corrected_positions = rotate_z_points(positions, angle) + weights[:, None] * delta
    corrected_xyz = (corrected_positions[1:] - corrected_positions[:-1]) / float(action_scale)
    saturated = _saturated(delta, angle, translation_limit, rotation_limit)
    exceeds_abs = bool((corrected_xyz.abs() > float(action_abs_limit)).any().item())
    # Unclipped expert commands already integrate to more than the hand workspace,
    # so the raw command path is not a workspace check. The bound is the correction
    # itself, plus commands driven past the recorded expert range.
    path = float((corrected_positions[-1] - positions[-1]).norm().item())
    exceeds_path = path > float(path_limit)
    control = corrected_xyz.abs() > 1.0
    info = {
        "fallback": bool(saturated or exceeds_abs or exceeds_path),
        "saturated": saturated,
        "exceeds_action_abs": exceeds_abs,
        "exceeds_path": exceeds_path,
        "path_meters": path,
        "translation": [float(value) for value in delta.detach().cpu().tolist()],
        "theta": float(angle.detach().cpu()),
        "valid_length": length,
        "fraction_abs_above_one": float(control.float().mean().item()),
        "original_fraction_abs_above_one": float((xyz.abs() > 1.0).float().mean().item()),
    }
    if info["fallback"]:
        return actions, info
    out = actions.clone()
    out[:length, :3] = corrected_xyz
    return out, info


def apply_normalized_trajectory_correction(
    actions: Tensor,
    translation: Tensor,
    theta: Tensor,
    mean: Tensor,
    std: Tensor,
    **kwargs,
) -> tuple[Tensor, dict]:
    """Denormalize, correct in raw command units, and normalize again."""
    mean = mean.to(device=actions.device, dtype=actions.dtype).reshape(-1)
    std = std.to(device=actions.device, dtype=actions.dtype).reshape(-1)
    raw = actions * std[: actions.shape[-1]] + mean[: actions.shape[-1]]
    corrected, info = apply_trajectory_correction(raw, translation, theta, **kwargs)
    normalized = (corrected - mean[: actions.shape[-1]]) / std[: actions.shape[-1]]
    return normalized, info


def apply_padded_trajectory_correction(
    prior: Tensor,
    translation: Tensor,
    theta: Tensor,
    mean: Tensor,
    std: Tensor,
    **kwargs,
) -> tuple[Tensor, dict]:
    """Correct the real 4-D command inside a padded steering chunk."""
    if prior.shape[-1] < 4:
        raise ValueError(f"padded prior must have at least 4 action dims, got {tuple(prior.shape)}")
    corrected, info = apply_normalized_trajectory_correction(
        prior[..., :4],
        translation,
        theta,
        mean,
        std,
        **kwargs,
    )
    if info["fallback"]:
        return prior, info
    out = prior.clone()
    out[..., :4] = corrected
    return out, info


def trajectory_reconstruction_loss(
    translation: Tensor,
    theta: Tensor,
    memory_disp: Tensor,
    query_disp: Tensor,
    weights: Tensor,
    mask: Tensor,
    disp_scale: Tensor,
    *,
    lambda_translation: float = 0.01,
    lambda_theta: float = 0.01,
) -> tuple[Tensor, Tensor]:
    """Huber loss between the corrected memory path and the query path.

    Displacements are in meters. ``disp_scale`` is a per-axis standard deviation
    so XY and Z share a unit scale. ``mask`` is true on valid future steps.
    """
    if memory_disp.shape != query_disp.shape or memory_disp.shape[-1] != 3:
        raise ValueError(f"displacements must be (batch, time, 3), got {tuple(memory_disp.shape)}")
    if mask.shape != memory_disp.shape[:2] or weights.shape != mask.shape:
        raise ValueError("weights and mask must be (batch, time)")
    if int(mask.sum().item()) < 1:
        raise ValueError("trajectory loss needs at least one valid step")
    scale = disp_scale.to(device=memory_disp.device, dtype=memory_disp.dtype).reshape(1, 1, 3)
    rotated = rotate_z_points(memory_disp, theta)
    predicted = rotated + weights.unsqueeze(-1) * translation.unsqueeze(-2)
    residual = (predicted - query_disp) / scale.clamp_min(1e-6)
    huber = torch.nn.functional.huber_loss(residual, torch.zeros_like(residual), reduction="none", delta=1.0)
    traj = (huber * mask.unsqueeze(-1)).sum() / (mask.sum() * 3.0)
    normalized_translation = translation / scale.reshape(1, 3).clamp_min(1e-6)
    penalty = lambda_translation * normalized_translation.square().mean() + lambda_theta * theta.square().mean()
    return traj + penalty, predicted


def oracle_alignment(
    memory_disp: Tensor,
    query_disp: Tensor,
    weights: Tensor,
    mask: Tensor,
    *,
    rotation_limit: float = DEFAULT_ROTATION_LIMIT,
    n_angles: int = 73,
) -> tuple[Tensor, Tensor]:
    """Least-squares translation and gridded Z rotation. Not used at rollout."""
    if memory_disp.ndim != 2 or query_disp.shape != memory_disp.shape:
        raise ValueError("oracle alignment expects one (time, 3) pair")
    angles = torch.linspace(-rotation_limit, rotation_limit, int(n_angles), device=memory_disp.device)
    best_cost = None
    best_translation = memory_disp.new_zeros(3)
    best_theta = memory_disp.new_zeros(())
    valid = mask.bool()
    w = weights[valid]
    target = query_disp[valid]
    denom = w.square().sum().clamp_min(1e-8)
    for angle in angles:
        rotated = rotate_z_points(memory_disp, angle)[valid]
        gap = target - rotated
        translation = (w[:, None] * gap).sum(dim=0) / denom
        residual = rotated + w[:, None] * translation - target
        cost = residual.square().sum()
        if best_cost is None or float(cost) < best_cost:
            best_cost = float(cost)
            best_translation = translation
            best_theta = angle
    return best_translation.detach(), best_theta.detach()


def _saturated(
    translation: Tensor,
    theta: Tensor,
    translation_limit: Tensor | None,
    rotation_limit: float | None,
) -> bool:
    saturated = False
    if translation_limit is not None:
        limit = translation_limit.detach().float().reshape(3).to(translation.device)
        saturated = bool((translation.abs() >= 0.98 * limit).any().item())
    if rotation_limit is not None and abs(float(theta)) >= 0.98 * float(rotation_limit):
        saturated = True
    return saturated
