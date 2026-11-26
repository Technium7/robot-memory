"""Distances between action chunks in normalized and physical command space.

Meta-World XYZ entries are displacement commands. After the environment clips
each command to [-1, 1], one unit is ``ENV_ACTION_SCALE`` meters. Direction
cosines ignore windows whose summed XYZ displacement is near zero.
"""

from __future__ import annotations

import torch
from torch import Tensor

from robot_memory.dtw import paired_dtw
from robot_memory.trajectory_correction import ENV_ACTION_SCALE

MEANINGFUL_DIMS = 4
# Summed normalized XYZ below this has no stable direction.
NORMALIZED_DIRECTION_EPS = 1e-2
# Summed clipped command displacement, in meters.
PHYSICAL_DIRECTION_EPS = 1e-4


def meaningful_actions(actions: Tensor, dims: int = MEANINGFUL_DIMS) -> Tensor:
    """Keep the four Meta-World command dimensions."""
    if actions.shape[-1] < dims:
        raise ValueError(f"actions need at least {dims} dimensions, got {tuple(actions.shape)}")
    return actions[..., :dims].float()


def per_step_l2(left: Tensor, right: Tensor, *, dims: int = MEANINGFUL_DIMS) -> Tensor:
    """Mean over time of the L2 distance. Leading batch dimensions are kept."""
    delta = meaningful_actions(left, dims) - meaningful_actions(right, dims)
    return delta.norm(dim=-1).mean(dim=-1)


def summed_xyz(actions: Tensor) -> Tensor:
    return meaningful_actions(actions)[..., :3].sum(dim=-2)


def direction_cosine(
    left: Tensor,
    right: Tensor,
    *,
    eps: float = NORMALIZED_DIRECTION_EPS,
) -> tuple[Tensor, Tensor]:
    """Cosine of summed XYZ, and a mask of windows where both sides move."""
    left_sum = summed_xyz(left)
    right_sum = summed_xyz(right)
    left_norm = left_sum.norm(dim=-1)
    right_norm = right_sum.norm(dim=-1)
    valid = (left_norm >= float(eps)) & (right_norm >= float(eps))
    cosine = (left_sum * right_sum).sum(dim=-1) / (left_norm * right_norm).clamp_min(1e-8)
    return cosine.masked_fill(~valid, float("nan")), valid


def subwindow_direction(
    left: Tensor,
    right: Tensor,
    *,
    window: int = 5,
    eps: float = NORMALIZED_DIRECTION_EPS,
) -> tuple[Tensor, Tensor]:
    """Mean cosine over consecutive non-overlapping subwindows.

    The return is ``(mean cosine, fraction of valid subwindows that agree)``.
    Windows shorter than ``window`` are scored as one block. Near-zero
    subwindows are left out of both averages.
    """
    if window < 1:
        raise ValueError(f"subwindow length must be positive, got {window}")
    length = int(left.shape[-2])
    if right.shape[-2] != length:
        raise ValueError(f"time length {length} != {right.shape[-2]}")
    starts = list(range(0, length - window + 1, window)) if length >= window else [0]
    width = window if length >= window else length
    cosines = []
    valids = []
    for start in starts:
        stop = start + width
        cosine, valid = direction_cosine(left[..., start:stop, :], right[..., start:stop, :], eps=eps)
        cosines.append(cosine)
        valids.append(valid)
    stacked = torch.stack(cosines, dim=0)
    valid_stack = torch.stack(valids, dim=0)
    count = valid_stack.to(dtype=stacked.dtype).sum(dim=0).clamp_min(1)
    mean = torch.where(valid_stack, stacked, torch.zeros_like(stacked)).sum(dim=0) / count
    mean = mean.masked_fill(valid_stack.sum(dim=0) == 0, float("nan"))
    agree = torch.where(valid_stack, stacked > 0, torch.zeros_like(stacked)).sum(dim=0) / count
    agree = agree.masked_fill(valid_stack.sum(dim=0) == 0, float("nan"))
    return mean, agree


def gripper_abs_error(left: Tensor, right: Tensor) -> Tensor:
    return (meaningful_actions(left)[..., 3] - meaningful_actions(right)[..., 3]).abs().mean(dim=-1)


def normalized_dtw(left: Tensor, right: Tensor) -> Tensor:
    """Paired normalized DTW on the four command dimensions."""
    return paired_dtw(meaningful_actions(left), meaningful_actions(right))


def unnormalize_commands(actions: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    """Map normalized commands back to environment units."""
    values = meaningful_actions(actions)
    center = mean.float().reshape(*([1] * (values.ndim - 1)), -1).to(device=values.device)
    scale = std.float().reshape(*([1] * (values.ndim - 1)), -1).to(device=values.device)
    if center.shape[-1] != values.shape[-1] or scale.shape[-1] != values.shape[-1]:
        raise ValueError("action mean and std must cover the four command dimensions")
    if torch.any(scale <= 0):
        raise ValueError("action std must be positive")
    return values * scale + center


def physical_xyz_meters(commands: Tensor, *, action_scale: float = ENV_ACTION_SCALE) -> Tensor:
    """Sum of clipped XYZ commands, in meters."""
    if action_scale <= 0:
        raise ValueError(f"action scale must be positive, got {action_scale}")
    clipped = commands[..., :3].clamp(-1.0, 1.0)
    return float(action_scale) * clipped.sum(dim=-2)


def command_clip_fraction(commands: Tensor, *, limit: float = 1.0) -> Tensor:
    """Fraction of XYZ commands whose absolute value exceeds ``limit``."""
    return (commands[..., :3].abs() > float(limit)).to(dtype=torch.float32).mean(dim=(-2, -1))


def chunk_distance_record(
    query: Tensor,
    retrieved: Tensor,
    *,
    mean: Tensor,
    std: Tensor,
    direction_eps: float = NORMALIZED_DIRECTION_EPS,
    subwindow: int = 5,
) -> dict[str, float]:
    """Scalar distances for one pair of chunks shaped ``(time, dim)``."""
    if query.ndim != 2 or retrieved.ndim != 2:
        raise ValueError("chunk_distance_record expects one (time, dim) pair")
    left = query.unsqueeze(0)
    right = retrieved.unsqueeze(0)
    cosine, valid = direction_cosine(left, right, eps=direction_eps)
    sub_cos, sub_agree = subwindow_direction(left, right, window=subwindow, eps=direction_eps)
    query_cmd = unnormalize_commands(left, mean, std)
    retrieved_cmd = unnormalize_commands(right, mean, std)
    query_meters = physical_xyz_meters(query_cmd)
    retrieved_meters = physical_xyz_meters(retrieved_cmd)
    # Summed command units times the action scale are meters, so the near-zero
    # test on the command sum uses meters / action_scale.
    command_cosine, command_valid = direction_cosine(
        query_cmd,
        retrieved_cmd,
        eps=PHYSICAL_DIRECTION_EPS / ENV_ACTION_SCALE,
    )
    return {
        "dtw": float(normalized_dtw(left, right).reshape(-1)[0].item()),
        "per_step_l2": float(per_step_l2(left, right).reshape(-1)[0].item()),
        "xyz_displacement_l2": float((summed_xyz(left) - summed_xyz(right)).norm(dim=-1)[0].item()),
        "direction_cosine": None if not bool(valid[0].item()) else float(cosine[0].item()),
        "direction_valid": bool(valid[0].item()),
        "subwindow_direction_cosine": None if sub_cos[0].isnan().item() else float(sub_cos[0].item()),
        "subwindow_direction_agreement": None if sub_agree[0].isnan().item() else float(sub_agree[0].item()),
        "gripper_abs": float(gripper_abs_error(left, right).reshape(-1)[0].item()),
        "physical_per_step_l2": float(per_step_l2(query_cmd, retrieved_cmd).reshape(-1)[0].item()),
        "physical_xyz_displacement_m": float((query_meters - retrieved_meters).norm(dim=-1)[0].item()),
        "physical_direction_cosine": None if not bool(command_valid[0].item()) else float(command_cosine[0].item()),
        "physical_direction_valid": bool(command_valid[0].item()),
        "physical_gripper_abs": float(gripper_abs_error(query_cmd, retrieved_cmd).reshape(-1)[0].item()),
    }
