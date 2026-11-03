"""Geometric correction of a retrieved xyz+gripper command.

The retrieved chunk is an approximate memory. For a precise insertion, that
chunk can be rotated about z, scaled, and shifted by a displacement added to
every xyz command. The gripper is left unchanged. The correction is predicted
from the query and memory embeddings. At initialization it is the identity:
no shift, no rotation, and scale 1.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

N_ANGLES = 16
SCALES = (0.5, 0.75, 1.0, 1.5, 2.0)


class CommandCorrectionNet(nn.Module):
    """Predict an xyz command correction, a z rotation, and optionally a scale.

    ``z_i`` is the query and ``z_j`` is the memory. The transform is applied
    to memory commands so they fit the query.
    """

    predicts_command_correction = True

    def __init__(self, embedding_dim: int = 64, *, with_scale: bool = False) -> None:
        super().__init__()
        self.with_scale = bool(with_scale)
        self.out_dim = 6 if self.with_scale else 5
        self.net = nn.Sequential(
            nn.Linear(embedding_dim * 2, 128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, self.out_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z_i: Tensor, z_j: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if z_i.shape != z_j.shape or z_i.shape[-1] * 2 != self.net[0].in_features:
            raise ValueError(f"z_i and z_j must share shape (..., dim), got {tuple(z_i.shape)} and {tuple(z_j.shape)}")
        raw = self.net(torch.cat([z_i, z_j], dim=-1))
        correction = raw[..., 0:3]
        direction = raw[..., 3:5] + raw.new_tensor([1.0, 0.0])
        direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        theta = torch.atan2(direction[..., 1], direction[..., 0])
        if self.with_scale:
            scale = torch.exp(raw[..., 5].clamp(-2.0, 2.0))
        else:
            scale = torch.ones_like(theta)
        return correction, theta, scale


def apply_command_correction(
    actions: Tensor,
    correction: Tensor,
    theta: Tensor,
    scale: Tensor,
) -> Tensor:
    """Rotate, scale, and shift raw xyz commands. ``actions`` ends in xyz+gripper."""
    if actions.shape[-1] != 4:
        raise ValueError(f"actions must end in xyz+gripper, got {tuple(actions.shape)}")
    dx, dy, dz, grip = actions.unbind(dim=-1)
    cx = _broadcast(correction[..., 0], dx)
    cy = _broadcast(correction[..., 1], dx)
    cz = _broadcast(correction[..., 2], dx)
    theta = _broadcast(theta, dx)
    scale = _broadcast(scale, dx)
    cosine = torch.cos(theta)
    sine = torch.sin(theta)
    dx2 = scale * (cosine * dx - sine * dy) + cx
    dy2 = scale * (sine * dx + cosine * dy) + cy
    dz2 = scale * dz + cz
    return torch.stack([dx2, dy2, dz2, grip], dim=-1)


def apply_normalized_command_correction(
    actions: Tensor,
    correction: Tensor,
    theta: Tensor,
    scale: Tensor,
    mean: Tensor,
    std: Tensor,
) -> Tensor:
    """Apply the correction in raw action units and return normalized actions."""
    raw = actions * std + mean
    corrected = apply_command_correction(raw, correction, theta, scale)
    return (corrected - mean) / std


def apply_padded_command_correction(
    prior: Tensor,
    correction: Tensor,
    theta: Tensor,
    scale: Tensor,
    mean: Tensor,
    std: Tensor,
) -> Tensor:
    """Correct the real 4-D command inside a padded steering chunk."""
    if prior.shape[-1] < 4:
        raise ValueError(f"padded prior must have at least 4 action dims, got {tuple(prior.shape)}")
    out = prior.clone()
    out[..., :4] = apply_normalized_command_correction(
        prior[..., :4],
        correction,
        theta,
        scale,
        mean.to(device=prior.device, dtype=prior.dtype),
        std.to(device=prior.device, dtype=prior.dtype),
    )
    return out


def best_command_correction(actions: Tensor, *, with_scale: bool) -> tuple[Tensor, Tensor, Tensor]:
    """Best per-step xyz correction, z rotation, and scale from memory j to query i.

    ``actions`` are raw ``(n, time, 4)`` commands. The returned tensors have
    shape ``(n, n, 3)``, ``(n, n)``, and ``(n, n)``. The correction is the
    mean residual after rotation and scale, which is the least-squares shift
    added to every xyz command. The gripper is ignored.
    """
    if actions.ndim != 3 or actions.shape[-1] != 4:
        raise ValueError(f"actions must be (n, time, 4), got {tuple(actions.shape)}")
    if actions.shape[1] < 1:
        raise ValueError("command correction needs at least one timestep")
    xyz = actions[..., :3].float()
    scales = SCALES if with_scale else (1.0,)
    angles = [step * (2.0 * math.pi / N_ANGLES) for step in range(N_ANGLES)]
    candidates = []
    thetas = []
    scale_values = []
    for scale in scales:
        for theta in angles:
            candidates.append(_rotate_scale(xyz, theta, scale))
            thetas.append(theta)
            scale_values.append(scale)
    rotated = torch.stack(candidates, dim=0)
    query = xyz[:, None, None, :, :]
    memory = rotated[None, :, :, :, :]
    correction = (query - memory).mean(dim=3)
    residual = query - memory - correction[:, :, :, None, :]
    cost = residual.square().mean(dim=(3, 4))
    which = cost.argmin(dim=1)
    query_index = torch.arange(xyz.shape[0], device=xyz.device)[:, None]
    memory_index = torch.arange(xyz.shape[0], device=xyz.device)[None, :]
    chosen_c = correction[query_index, which, memory_index]
    theta_table = xyz.new_tensor(thetas)
    scale_table = xyz.new_tensor(scale_values)
    return chosen_c, theta_table[which], scale_table[which]


def correction_regression_loss(
    pred_correction: Tensor,
    pred_theta: Tensor,
    pred_scale: Tensor,
    target_correction: Tensor,
    target_theta: Tensor,
    target_scale: Tensor,
    mask: Tensor,
) -> Tensor:
    """Squared command-correction error on the pairs selected by ``mask``."""
    if mask.dtype != torch.bool or mask.shape != pred_theta.shape:
        raise ValueError("correction mask must match the pair matrix")
    if int(mask.sum().item()) < 1:
        raise ValueError("command-correction loss needs at least one supervised pair")
    correction_error = (pred_correction - target_correction).square().mean(dim=-1)
    delta = pred_theta - target_theta
    wrapped = torch.atan2(torch.sin(delta), torch.cos(delta)).square()
    scale_error = (pred_scale.clamp_min(1e-6).log() - target_scale.clamp_min(1e-6).log()).square()
    error = correction_error + wrapped + scale_error
    return error[mask].mean()


def _rotate_scale(xyz: Tensor, theta: float, scale: float) -> Tensor:
    cosine = math.cos(theta)
    sine = math.sin(theta)
    dx = scale * (cosine * xyz[..., 0] - sine * xyz[..., 1])
    dy = scale * (sine * xyz[..., 0] + cosine * xyz[..., 1])
    dz = scale * xyz[..., 2]
    return torch.stack([dx, dy, dz], dim=-1)


def _broadcast(value: Tensor, reference: Tensor) -> Tensor:
    while value.ndim < reference.ndim:
        value = value.unsqueeze(-1)
    return value
