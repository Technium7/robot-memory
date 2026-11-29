"""Action-distance reranking for a small set of retrieved memory chunks."""

from __future__ import annotations

import torch
from torch import Tensor

from robot_memory.action_invariant import _cmass_aal_features, _dtw_against_candidates
from robot_memory.dtw import dtw_between


def fit_planar_rotation(query: Tensor, memory: Tensor) -> Tensor:
    """Least-squares yaw mapping memory XY commands to time-aligned query XY.

    The fit uses fixed timestep correspondence, no translation or scale, and
    returns zero when the rotation is undetermined. Inputs are raw actions.
    """
    if query.ndim != 2 or query.shape != memory.shape or query.shape[-1] != 4 or query.shape[0] < 1:
        raise ValueError("expected matching nonempty (time, 4) action chunks")
    q = query.float()[:, :2]
    m = memory.to(device=q.device, dtype=q.dtype)[:, :2]
    dot = (m * q).sum()
    cross = (m[:, 0] * q[:, 1] - m[:, 1] * q[:, 0]).sum()
    return torch.atan2(cross, dot)


def action_rerank_distances(
    query: Tensor,
    candidates: Tensor,
    *,
    cmass_weight: float,
    raw_scale: float = 1.0,
    cmass_scale: float = 1.0,
    cmass_keep_scale: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compare raw xyz+gripper actions; return hybrid, raw, and cMass distances.

    Scales must be fixed from independent calibration data for meaningful mixing.
    Each DTW includes the gripper channel once; the weighted mixture therefore
    does not add a separate gripper penalty.
    """
    if query.ndim != 2 or query.shape[-1] != 4 or candidates.ndim != 3:
        raise ValueError("expected query (time, 4) and candidates (K, time, 4)")
    if candidates.shape[1:] != query.shape or candidates.shape[0] < 1 or query.shape[0] < 1:
        raise ValueError("candidate chunks must match the nonempty query shape")
    if not 0 <= cmass_weight <= 1 or raw_scale <= 0 or cmass_scale <= 0:
        raise ValueError("weight must be in [0, 1] and distance scales positive")
    query = query.float()
    candidates = candidates.to(device=query.device, dtype=torch.float32)
    raw = dtw_between(query.unsqueeze(0), candidates)[0]
    features = _cmass_aal_features(
        torch.cat((query.unsqueeze(0), candidates)), gripper_weight=1.0,
        z_weight=1.0, length_weight=1.0, scale_invariant=not cmass_keep_scale,
        normalization_iterations=5,
    )
    cmass = _dtw_against_candidates(features[:1], features[1:].unsqueeze(0))[0, 0]
    combined = (1 - cmass_weight) * raw / raw_scale + cmass_weight * cmass / cmass_scale
    return combined, raw, cmass
