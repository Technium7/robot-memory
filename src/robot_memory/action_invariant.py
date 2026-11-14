"""Scale- and rotation-invariant action DTW.

The proposal compares two chunks after the best table-plane rotation and
positive scale of one chunk's Cartesian deltas. The gripper component is
left unchanged. The search includes the identity, so the invariant distance
is never larger than ordinary DTW on the same raw actions.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

SCALES = (0.5, 0.75, 1.0, 1.5, 2.0)
N_ANGLES = 8


def transform_grid(
    device: torch.device,
    dtype: torch.dtype,
    *,
    scales: tuple[float, ...] = SCALES,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``(scales, cos, sin)`` for every candidate, including identity."""
    candidate_scales = scales
    scale_values = []
    cos = []
    sin = []
    if not candidate_scales or any(scale <= 0 for scale in candidate_scales):
        raise ValueError(f"scales must be non-empty and positive, got {candidate_scales}")
    for scale in candidate_scales:
        for step in range(N_ANGLES):
            theta = step * (2.0 * math.pi / N_ANGLES)
            scale_values.append(scale)
            cos.append(math.cos(theta))
            sin.append(math.sin(theta))
    return (
        torch.tensor(scale_values, device=device, dtype=dtype),
        torch.tensor(cos, device=device, dtype=dtype),
        torch.tensor(sin, device=device, dtype=dtype),
    )


def transform_translations(actions: Tensor, scales: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply ``s R_z(θ)`` to xyz deltas. ``actions`` is ``(n, time, 4)`` raw.

    The return has shape ``(candidates, n, time, 4)``.
    """
    if actions.shape[-1] != 4:
        raise ValueError(f"invariant transform expects xyz+gripper actions, got {tuple(actions.shape)}")
    dx = actions[..., 0]
    dy = actions[..., 1]
    dz = actions[..., 2]
    grip = actions[..., 3]
    scale = scales[:, None, None]
    cosine = cos[:, None, None]
    sine = sin[:, None, None]
    dx2 = scale * (cosine * dx - sine * dy)
    dy2 = scale * (sine * dx + cosine * dy)
    dz2 = scale * dz
    grip2 = grip.unsqueeze(0).expand(scales.shape[0], -1, -1)
    return torch.stack([dx2, dy2, dz2, grip2], dim=-1)


def invariant_alignment(actions: Tensor, *, block: int = 16) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``(distance, scale, theta)`` for ``min_{s,θ} DTW(A_i, T_{s,θ}(A_j))``.

    ``actions`` are raw ``(n, time, 4)`` chunks. ``scale`` and ``theta`` are the
    winning grid values and have shape ``(n, n)``.
    """
    if actions.ndim != 3 or actions.shape[-1] != 4:
        raise ValueError(f"actions must be (n, time, 4), got {tuple(actions.shape)}")
    if actions.shape[0] < 1 or actions.shape[1] < 1:
        raise ValueError("invariant DTW needs at least one action and one timestep")
    actions = actions.float()
    count = actions.shape[0]
    best = actions.new_full((count, count), float("inf"))
    best_index = torch.zeros((count, count), dtype=torch.long, device=actions.device)
    scales, cos, sin = transform_grid(actions.device, actions.dtype)
    for row_start in range(0, count, block):
        row_stop = min(row_start + block, count)
        left = actions[row_start:row_stop]
        for col_start in range(0, count, block):
            col_stop = min(col_start + block, count)
            right = transform_translations(actions[col_start:col_stop], scales, cos, sin)
            distances = _dtw_against_candidates(left, right)
            values, which = distances.min(dim=0)
            best[row_start:row_stop, col_start:col_stop] = values
            best_index[row_start:row_stop, col_start:col_stop] = which
    theta = torch.atan2(sin[best_index], cos[best_index])
    return best, scales[best_index], theta


def invariant_pairwise_dtw(actions: Tensor, *, block: int = 16) -> Tensor:
    """``min_{s,θ} DTW(A_i, T_{s,θ}(A_j))`` for raw actions ``(n, time, 4)``."""
    return invariant_alignment(actions, block=block)[0]


def path_invariant_alignment(
    actions: Tensor,
    *,
    block: int = 16,
    gripper_weight: float = 1.0,
    allow_scale: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compare relative end-effector paths instead of individual delta commands.

    Meta-World XYZ actions are Cartesian deltas. Their cumulative sum is a
    relative path with a common origin, making the distance independent of the
    absolute start position. The path is aligned by a table-plane rotation and
    optionally a positive scale before DTW. Gripper values are never
    transformed and contribute a separately weighted cost.

    DTW admits small timing or phase differences; spatially different paths
    still receive a non-zero cost. Returns pairwise ``(distance, scale, theta)``.
    """
    if actions.ndim != 3 or actions.shape[-1] != 4:
        raise ValueError(f"actions must be (n, time, 4), got {tuple(actions.shape)}")
    if actions.shape[0] < 1 or actions.shape[1] < 1:
        raise ValueError("path-invariant DTW needs at least one action and one timestep")
    if gripper_weight < 0:
        raise ValueError(f"gripper_weight must be non-negative, got {gripper_weight}")
    actions = actions.float()
    count = actions.shape[0]
    best = actions.new_full((count, count), float("inf"))
    best_index = torch.zeros((count, count), dtype=torch.long, device=actions.device)
    scales, cos, sin = transform_grid(
        actions.device,
        actions.dtype,
        scales=SCALES if allow_scale else (1.0,),
    )
    left = _path_features(actions, gripper_weight)
    for row_start in range(0, count, block):
        row_stop = min(row_start + block, count)
        for col_start in range(0, count, block):
            col_stop = min(col_start + block, count)
            transformed = transform_translations(actions[col_start:col_stop], scales, cos, sin)
            right = _path_features(transformed, gripper_weight)
            distances = _dtw_against_candidates(left[row_start:row_stop], right)
            values, which = distances.min(dim=0)
            best[row_start:row_stop, col_start:col_stop] = values
            best_index[row_start:row_stop, col_start:col_stop] = which
    theta = torch.atan2(sin[best_index], cos[best_index])
    return best, scales[best_index], theta


def path_invariant_pairwise_dtw(
    actions: Tensor,
    *,
    block: int = 16,
    gripper_weight: float = 1.0,
    allow_scale: bool = False,
) -> Tensor:
    """Pairwise path-space distance for action-invariant retrieval training."""
    return path_invariant_alignment(
        actions,
        block=block,
        gripper_weight=gripper_weight,
        allow_scale=allow_scale,
    )[0]


def cmass_invariant_pairwise_dtw(
    actions: Tensor,
    *,
    gripper_weight: float = 1.0,
    z_weight: float = 1.0,
    length_weight: float = 1.0,
    scale_invariant: bool = True,
    normalization_iterations: int = 5,
) -> Tensor:
    """DTW of the cMass Angle/Arc-Length (AAL) action-path signature.

    This follows Vlachos, Gunopulos, and Das (KDD 2004): integrate Cartesian
    deltas into a path, use the path centroid as the reference for each planar
    movement-vector angle, iteratively normalize and wrap those angles, then
    compare the resulting sequence with DTW.  ``sin``/``cos`` encode each
    normalized angle so that a DTW point cost is continuous at ``+/-pi``.

    The original method is planar. Here vertical delta and gripper command are
    auxiliary channels: a yaw transform leaves both unchanged, so retaining
    them does not compromise yaw invariance. Set either weight to zero to
    recover the pure planar descriptor.
    """
    if actions.ndim != 3 or actions.shape[-1] != 4:
        raise ValueError(f"actions must be (n, time, 4), got {tuple(actions.shape)}")
    if actions.shape[0] < 1 or actions.shape[1] < 1:
        raise ValueError("cMass DTW needs at least one action and one timestep")
    if min(gripper_weight, z_weight, length_weight) < 0:
        raise ValueError("cMass feature weights must be non-negative")
    if normalization_iterations < 0:
        raise ValueError("normalization_iterations must be non-negative")
    features = _cmass_aal_features(
        actions.float(),
        gripper_weight=gripper_weight,
        z_weight=z_weight,
        length_weight=length_weight,
        scale_invariant=scale_invariant,
        normalization_iterations=normalization_iterations,
    )
    return _dtw_against_candidates(features, features.unsqueeze(0))[0]


class ActionTransformNet(nn.Module):
    """Predict the scale and table-plane rotation that maps memory actions onto the query.

    ``(z_i, z_j)`` follows the proposal: transform chunk ``j`` so it fits state ``i``.
    The initial output is the identity, ``s = 1`` and ``θ = 0``.
    """

    def __init__(self, embedding_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embedding_dim * 2, 128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 3),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z_i: Tensor, z_j: Tensor) -> tuple[Tensor, Tensor]:
        if z_i.shape != z_j.shape or z_i.shape[-1] != self.net[0].in_features // 2:
            raise ValueError(f"z_i and z_j must share shape (..., dim), got {tuple(z_i.shape)} and {tuple(z_j.shape)}")
        raw = self.net(torch.cat([z_i, z_j], dim=-1))
        scale = torch.exp(raw[..., 0].clamp(-2.0, 2.0))
        direction = raw[..., 1:3] + raw.new_tensor([1.0, 0.0])
        direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        theta = torch.atan2(direction[..., 1], direction[..., 0])
        return scale, theta


def apply_normalized_transform(actions: Tensor, scale: Tensor, theta: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    """Rotate and scale xyz deltas in raw action space, then return normalized actions."""
    if actions.shape[-1] != 4:
        raise ValueError(f"normalized actions must end in xyz+gripper, got {tuple(actions.shape)}")
    raw = actions * std + mean
    dx, dy, dz, grip = raw.unbind(dim=-1)
    scale = _broadcast_like(scale, dx)
    theta = _broadcast_like(theta, dx)
    cosine = torch.cos(theta)
    sine = torch.sin(theta)
    dx2 = scale * (cosine * dx - sine * dy)
    dy2 = scale * (sine * dx + cosine * dy)
    dz2 = scale * dz
    transformed = torch.stack([dx2, dy2, dz2, grip], dim=-1)
    return (transformed - mean) / std


def apply_padded_prior(prior: Tensor, scale: Tensor, theta: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    """Transform the real 4-D action inside a padded steering chunk."""
    if prior.shape[-1] < 4:
        raise ValueError(f"padded prior must have at least 4 action dims, got {tuple(prior.shape)}")
    out = prior.clone()
    out[..., :4] = apply_normalized_transform(prior[..., :4], scale, theta, mean.to(prior.device), std.to(prior.device))
    return out


def transformation_loss(pred_scale: Tensor, pred_theta: Tensor, target_scale: Tensor, target_theta: Tensor) -> Tensor:
    """Squared scale error plus squared wrapped angle error, excluding the diagonal."""
    if pred_scale.shape != target_scale.shape or pred_scale.ndim != 2:
        raise ValueError("transform loss expects square pair matrices")
    eye = torch.eye(pred_scale.shape[0], dtype=torch.bool, device=pred_scale.device)
    scale_error = (pred_scale - target_scale).square()
    delta = pred_theta - target_theta
    wrapped = torch.atan2(torch.sin(delta), torch.cos(delta))
    off = ~eye
    return scale_error[off].mean() + wrapped.square()[off].mean()


def _broadcast_like(value: Tensor, reference: Tensor) -> Tensor:
    value = value.reshape(value.shape + (1,) * (reference.ndim - value.ndim))
    return value


def _dtw_against_candidates(left: Tensor, right: Tensor) -> Tensor:
    """DTW of each left row against every transformed right row.

    ``left`` is ``(n, time, 4)``. ``right`` is ``(candidates, m, time, 4)``.
    The return is ``(candidates, n, m)``.
    """
    # cost is (n, candidates, m, time, time).
    difference = left[:, None, None, :, None, :] - right[None, :, :, None, :, :]
    cost = difference.pow(2).sum(dim=-1).sqrt()
    _n, candidates, m, time, _time = cost.shape
    dist = cost.new_full((_n, candidates, m, time, time), float("inf"))
    length = cost.new_zeros((_n, candidates, m, time, time))
    dist[:, :, :, 0, 0] = cost[:, :, :, 0, 0]
    length[:, :, :, 0, 0] = 1
    for i in range(time):
        for j in range(time):
            if i == 0 and j == 0:
                continue
            choices_d = []
            choices_l = []
            if i > 0:
                choices_d.append(dist[:, :, :, i - 1, j])
                choices_l.append(length[:, :, :, i - 1, j])
            if j > 0:
                choices_d.append(dist[:, :, :, i, j - 1])
                choices_l.append(length[:, :, :, i, j - 1])
            if i > 0 and j > 0:
                choices_d.append(dist[:, :, :, i - 1, j - 1])
                choices_l.append(length[:, :, :, i - 1, j - 1])
            stacked_d = torch.stack(choices_d, dim=0)
            choice = stacked_d.argmin(dim=0)
            chosen_d = stacked_d.gather(0, choice.unsqueeze(0)).squeeze(0)
            chosen_l = torch.stack(choices_l, dim=0).gather(0, choice.unsqueeze(0)).squeeze(0)
            dist[:, :, :, i, j] = cost[:, :, :, i, j] + chosen_d
            length[:, :, :, i, j] = chosen_l + 1
    values = dist[:, :, :, -1, -1] / length[:, :, :, -1, -1].clamp_min(1)
    return values.permute(1, 0, 2).contiguous()


def _path_features(actions: Tensor, gripper_weight: float) -> Tensor:
    """Represent XYZ delta commands as a relative path plus gripper state."""
    path = actions[..., :3].cumsum(dim=-2)
    gripper = actions[..., 3:4] * math.sqrt(gripper_weight)
    return torch.cat([path, gripper], dim=-1)


def _cmass_aal_features(
    actions: Tensor,
    *,
    gripper_weight: float,
    z_weight: float,
    length_weight: float,
    scale_invariant: bool,
    normalization_iterations: int,
) -> Tensor:
    """Return cMass Angle/Arc-Length features for raw ``(n, time, 4)`` actions."""
    # A raw XYZ action is the movement vector V_t = P_t - P_{t-1}.
    xy_delta = actions[..., :2]
    endpoints = actions[..., :3].cumsum(dim=-2)
    # ``zeros_like(endpoints[:, :1])`` is one initial vertex P_0=(0,0,0), not
    # a sequence of zero actions. ``endpoints`` contains P_1, ..., P_T after
    # cumulative integration. The cMass is their coordinate-wise mean.
    # This makes action V_t correspond exactly to P_t - P_{t-1}.
    vertices = torch.cat([torch.zeros_like(endpoints[:, :1]), endpoints], dim=-2)
    p_cmass = vertices.mean(dim=-2, keepdim=True)
    previous = vertices[:, :-1]
    reference = previous[..., :2] - p_cmass[..., :2]

    # The paper computes sign(V_t x V_ref) * acos(<V_t,V_ref> / ||V_t||||V_ref||).
    # atan2((V_t x V_ref)_z, <V_t,V_ref>) is the same signed angle without an
    # explicit division: the vector norms cancel in atan2. It is more stable
    # than acos near +/-1.
    cross_z = xy_delta[..., 0] * reference[..., 1] - xy_delta[..., 1] * reference[..., 0]
    # This is a batched PyTorch dot product. numpy.dot would move tensors off
    # device and sever autograd.
    dot = (reference * xy_delta).sum(dim=-1)
    angles = torch.atan2(cross_z, dot)
    angles = _iterative_modulo_pi_normalize(angles, normalization_iterations)

    arc_length = xy_delta.norm(dim=-1, keepdim=True)
    vertical = actions[..., 2:3]
    if scale_invariant:
        total_length = arc_length.sum(dim=-2, keepdim=True).clamp_min(1e-6)
        arc_length = arc_length / total_length
        vertical = vertical / total_length

    features = [torch.cos(angles).unsqueeze(-1), torch.sin(angles).unsqueeze(-1)]
    if length_weight:
        features.append(arc_length * math.sqrt(length_weight))
    if z_weight:
        features.append(vertical * math.sqrt(z_weight))
    if gripper_weight:
        features.append(actions[..., 3:4] * math.sqrt(gripper_weight))
    return torch.cat(features, dim=-1)

def _iterative_modulo_pi_normalize(angles: Tensor, iterations: int) -> Tensor:
    """Paper section 6: repeat mean subtraction then wrap to ``[-pi, pi]``.

    The paper calls this "Modulo-pi" normalization, but specifies the target
    interval ``[-pi, pi]``. That wrap is modulo ``2*pi`` after shifting by pi.
    """
    normalized = angles
    previous_mean: Tensor | None = None
    for _ in range(iterations):
        mean = normalized.mean(dim=-1, keepdim=True)
        # Figure 6 describes stopping once the newly observed mean equals the
        # prior iteration's ``avgValue``. Its printed ``!=`` condition would
        # do the opposite of the surrounding "until stability" description.
        if previous_mean is not None and torch.allclose(mean, previous_mean, atol=1e-6, rtol=1e-5):
            break
        normalized = normalized - mean
        normalized = torch.remainder(normalized + math.pi, 2.0 * math.pi) - math.pi
        previous_mean = mean
    return normalized
