"""Executable Meta-World commands.

``SawyerXYZEnv`` declares a 4-D action space on ``[-1, 1]``. ``set_xyz_action``
clips the XYZ command to that interval and then clips the resulting mocap
target to the workspace. The command clip is the representation stored here.
The workspace clip is not applied, and the input array is never modified.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor

COMMAND_DIMS = 4
DEFAULT_LOW = -1.0
DEFAULT_HIGH = 1.0


def command_bounds(
    low: np.ndarray | Tensor | None = None,
    high: np.ndarray | Tensor | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Four action-space bounds. The default is the Sawyer command box."""
    lower = np.full(COMMAND_DIMS, DEFAULT_LOW, dtype=np.float32) if low is None else np.asarray(low, dtype=np.float32).reshape(-1)
    upper = np.full(COMMAND_DIMS, DEFAULT_HIGH, dtype=np.float32) if high is None else np.asarray(high, dtype=np.float32).reshape(-1)
    if lower.shape != (COMMAND_DIMS,) or upper.shape != (COMMAND_DIMS,):
        raise ValueError(f"command bounds must have shape {(COMMAND_DIMS,)}, got {lower.shape} and {upper.shape}")
    if np.any(lower > upper):
        raise ValueError("command lower bounds must not exceed upper bounds")
    return lower, upper


def clip_environment_commands(
    actions: np.ndarray,
    *,
    low: np.ndarray | None = None,
    high: np.ndarray | None = None,
) -> np.ndarray:
    """Copy ``actions`` and clip the first four command dimensions.

    Extra dimensions are preserved. This is the bounded command, not the
    measured end-effector motion.
    """
    values = np.array(actions, dtype=np.float32, copy=True)
    if values.shape[-1] < COMMAND_DIMS:
        raise ValueError(f"commands need at least {COMMAND_DIMS} dimensions, got {values.shape}")
    lower, upper = command_bounds(low, high)
    values[..., :COMMAND_DIMS] = np.clip(values[..., :COMMAND_DIMS], lower, upper)
    return values


def action_representation_metadata(*, source: str) -> dict[str, Any]:
    """Describe a newly recorded bounded-command dataset. Old datasets stay raw."""
    lower, upper = command_bounds()
    return {
        "action_representation": "clipped_environment_command",
        "raw_action_field": "raw_actions",
        "action_space_low": [float(value) for value in lower],
        "action_space_high": [float(value) for value in upper],
        "clipping_method": "np.clip of the four command dimensions to the Sawyer action box before env.step",
        "workspace_clip_applied": False,
        "normalization": "unchanged SmolVLA dataset statistics; not refit",
        "dataset_version": "clipped-command-v1",
        "source": source,
    }


def clipped_normalized_actions(
    normalized: Tensor,
    mean: Tensor,
    std: Tensor,
    *,
    low: Tensor | None = None,
    high: Tensor | None = None,
) -> Tensor:
    """Denormalize, clip in environment units, and renormalize with the same statistics.

    Normalized values are not clipped directly. Dimensions beyond the four
    commands are copied unchanged.
    """
    if normalized.shape[-1] < COMMAND_DIMS:
        raise ValueError(f"normalized actions need at least {COMMAND_DIMS} dimensions, got {tuple(normalized.shape)}")
    center = mean.detach().float().reshape(COMMAND_DIMS).to(device=normalized.device)
    scale = std.detach().float().reshape(COMMAND_DIMS).to(device=normalized.device)
    if center.numel() != COMMAND_DIMS or scale.numel() != COMMAND_DIMS:
        raise ValueError("action mean and std must cover four command dimensions")
    if torch.any(scale <= 0):
        raise ValueError("action std must be positive")
    lower = torch.full((COMMAND_DIMS,), DEFAULT_LOW, device=normalized.device) if low is None else low.detach().float().reshape(COMMAND_DIMS).to(device=normalized.device)
    upper = torch.full((COMMAND_DIMS,), DEFAULT_HIGH, device=normalized.device) if high is None else high.detach().float().reshape(COMMAND_DIMS).to(device=normalized.device)
    if torch.any(lower > upper):
        raise ValueError("command lower bounds must not exceed upper bounds")
    commands = normalized[..., :COMMAND_DIMS].float() * scale + center
    clipped = commands.clamp(lower, upper)
    renorm = (clipped - center) / scale
    if normalized.shape[-1] == COMMAND_DIMS:
        return renorm.to(dtype=normalized.dtype)
    output = normalized.clone()
    output[..., :COMMAND_DIMS] = renorm.to(dtype=normalized.dtype)
    return output


def executable_commands(normalized: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    """Clipped environment-space commands for a normalized action tensor."""
    center = mean.detach().float().reshape(COMMAND_DIMS).to(device=normalized.device)
    scale = std.detach().float().reshape(COMMAND_DIMS).to(device=normalized.device)
    commands = normalized[..., :COMMAND_DIMS].float() * scale + center
    return commands.clamp(DEFAULT_LOW, DEFAULT_HIGH)


def assert_matching_representations(query: str, memory: str) -> None:
    """Oracle distance must compare two copies of the same action representation."""
    if query != memory:
        raise ValueError(f"oracle query representation {query!r} does not match memory representation {memory!r}")
