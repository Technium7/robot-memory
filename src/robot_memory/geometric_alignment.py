"""One rotation and one scale for a retrieved XYZ command chunk.

Meta-World XYZ values are displacements, so the transform is ``s R a_k`` on
each step rather than a translation added to the commands. The gripper
command is copied. Near-zero net displacements are rejected instead of
inventing a rotation.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from robot_memory.action_metrics import meaningful_actions, unnormalize_commands

ALIGN_MODES = ("none", "scale", "rotation", "both")
SCALE_MIN = 0.25
SCALE_MAX = 4.0
# Net command displacement below this is treated as stationary.
DISPLACEMENT_EPS = 1e-3


def net_displacement(commands: Tensor) -> Tensor:
    return commands[..., :3].sum(dim=-2)


def rotation_aligning(source: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
    """Rotation matrices that map ``source`` onto ``target``.

    Both vectors are ``(..., 3)``. The return is ``(..., 3, 3)`` and the
    unsigned angle in radians. Parallel vectors produce the identity. Exactly
    opposite vectors rotate 180 degrees about an axis orthogonal to ``source``.
    """
    if source.shape[-1] != 3 or target.shape[-1] != 3:
        raise ValueError("alignment vectors must end in 3 dimensions")
    source_n = torch.nn.functional.normalize(source.float(), dim=-1)
    target_n = torch.nn.functional.normalize(target.float(), dim=-1)
    cosine = (source_n * target_n).sum(dim=-1).clamp(-1.0, 1.0)
    cross = torch.cross(source_n, target_n, dim=-1)
    sine = cross.norm(dim=-1)
    eye = torch.eye(3, device=source.device, dtype=source.dtype).expand(*source.shape[:-1], 3, 3).clone()
    # Rodrigues: I + skew + skew^2 * (1-c)/s^2. Opposite vectors need a
    # fallback axis because the cross product vanishes.
    axis = cross
    opposite = sine < 1e-6
    if bool(opposite.any().item()):
        helper = torch.zeros_like(source_n)
        helper[..., 0] = 1.0
        use_helper = source_n[..., 0].abs() > 0.9
        helper[..., 0] = torch.where(use_helper, torch.zeros_like(helper[..., 0]), helper[..., 0])
        helper[..., 1] = use_helper.to(dtype=helper.dtype)
        fallback = torch.cross(source_n, helper, dim=-1)
        fallback = torch.nn.functional.normalize(fallback, dim=-1)
        axis = torch.where(opposite.unsqueeze(-1), fallback, axis)
        sine = torch.where(opposite, torch.ones_like(sine), sine)
        cosine = torch.where(opposite, -torch.ones_like(cosine), cosine)
    axis = axis / sine.unsqueeze(-1).clamp_min(1e-8)
    angle = torch.atan2(sine, cosine)
    skew = _skew(axis)
    # axis is unit length, so Rodrigues uses (1 - cos) on K^2.
    factor = (1.0 - cosine).unsqueeze(-1).unsqueeze(-1)
    rotation = eye + torch.sin(angle).unsqueeze(-1).unsqueeze(-1) * skew + factor * (skew @ skew)
    parallel = (source_n * target_n).sum(dim=-1) > 1.0 - 1e-6
    rotation = torch.where(parallel.unsqueeze(-1).unsqueeze(-1), eye, rotation)
    angle = torch.where(parallel, torch.zeros_like(angle), angle)
    return rotation, angle


def _skew(axis: Tensor) -> Tensor:
    x, y, z = axis.unbind(dim=-1)
    zero = torch.zeros_like(x)
    row0 = torch.stack([zero, -z, y], dim=-1)
    row1 = torch.stack([z, zero, -x], dim=-1)
    row2 = torch.stack([-y, x, zero], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def align_commands(
    commands: Tensor,
    reference: Tensor,
    mode: str,
    *,
    scale_min: float = SCALE_MIN,
    scale_max: float = SCALE_MAX,
    displacement_eps: float = DISPLACEMENT_EPS,
) -> tuple[Tensor, dict]:
    """Return ``s R`` applied to XYZ commands, plus a diagnostic dict.

    ``commands`` and ``reference`` are ``(time, 4)`` or ``(time, >=4)`` in
    environment command units. On rejection the original commands are returned.
    """
    if mode not in ALIGN_MODES:
        raise ValueError(f"mode must be one of {ALIGN_MODES}, got {mode!r}")
    if commands.ndim != 2 or reference.ndim != 2:
        raise ValueError("align_commands expects one (time, dim) pair")
    source = meaningful_actions(commands)
    target = meaningful_actions(reference)
    aligned = source.clone()
    source_disp = net_displacement(source)
    target_disp = net_displacement(target)
    source_norm = float(source_disp.norm().item())
    target_norm = float(target_disp.norm().item())
    info = {
        "mode": mode,
        "rejected": False,
        "reason": None,
        "scale": 1.0,
        "angle_rad": 0.0,
        "source_displacement": source_norm,
        "target_displacement": target_norm,
        "clip_fraction_before": float((source[:, :3].abs() > 1).float().mean().item()),
        "clip_fraction_after": float((source[:, :3].abs() > 1).float().mean().item()),
    }
    if mode == "none":
        return aligned, info
    if source_norm < displacement_eps or target_norm < displacement_eps:
        info["rejected"] = True
        info["reason"] = "near_zero_displacement"
        return aligned, info
    scale = 1.0
    if mode in {"scale", "both"}:
        scale = target_norm / source_norm
        if scale < scale_min or scale > scale_max:
            info["rejected"] = True
            info["reason"] = "scale_out_of_bounds"
            info["scale"] = float(scale)
            return aligned, info
    rotation = torch.eye(3, dtype=source.dtype)
    angle = 0.0
    if mode in {"rotation", "both"}:
        matrix, angle_tensor = rotation_aligning(source_disp.reshape(1, 3), target_disp.reshape(1, 3))
        rotation = matrix[0]
        angle = float(angle_tensor[0].item())
    transformed = scale * (source[:, :3] @ rotation.transpose(0, 1))
    aligned = source.clone()
    aligned[:, :3] = transformed
    aligned[:, 3] = source[:, 3]
    info["scale"] = float(scale)
    info["angle_rad"] = float(angle)
    info["clip_fraction_after"] = float((aligned[:, :3].abs() > 1).float().mean().item())
    return aligned, info


def align_normalized_chunk(
    chunk: Tensor,
    reference: Tensor,
    mean: Tensor,
    std: Tensor,
    mode: str,
    **kwargs,
) -> tuple[Tensor, dict]:
    """Align in command space, then return a normalized chunk of the same shape.

    Dimensions past the four commands are copied through unchanged.
    """
    if chunk.shape[-1] < 4 or reference.shape[-1] < 4:
        raise ValueError("normalized chunks must include the four command dimensions")
    commands = unnormalize_commands(chunk, mean, std)
    reference_commands = unnormalize_commands(reference, mean, std)
    # unnormalize adds a leading broadcast; both inputs are (time, dim).
    if commands.ndim == 3:
        commands = commands[0]
        reference_commands = reference_commands[0]
    aligned, info = align_commands(commands, reference_commands, mode, **kwargs)
    center = mean.float().reshape(1, -1).to(dtype=aligned.dtype, device=aligned.device)
    scale = std.float().reshape(1, -1).to(dtype=aligned.dtype, device=aligned.device)
    normalized = (aligned - center) / scale
    output = chunk.float().clone()
    output[:, :4] = normalized[:, :4]
    info["angle_deg"] = float(info["angle_rad"] * 180.0 / math.pi)
    return output, info
