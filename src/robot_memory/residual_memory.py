"""Residual action memories.

The stored correction is the expert chunk minus the base policy's chunk at
the same observation. At a new query the steering target is the query's own
base prediction plus a scaled copy of a retrieved correction. That keeps the
current task's intended motion and borrows only the correction.
"""

from __future__ import annotations

import torch
from torch import Tensor

from robot_memory.action_metrics import meaningful_actions, unnormalize_commands
from robot_memory.flow_steering import guided_velocity, prepare_masked_prior

RESIDUAL_PARTS = ("xyz", "gripper", "both")


def first_step_clean_action(noise: Tensor, velocity: Tensor) -> Tensor:
    """Clean-action estimate ``x_1 - v(x_1, t=1)``.

    SmolVLA's flow uses ``t = 1`` at noise and ``t = 0`` at the clean action.
    The conditional field toward ``A`` is ``(x_t - A) / t``, which at ``t = 1``
    is ``x_1 - A``. Subtracting the predicted velocity from the noise therefore
    recovers ``A``.
    """
    if noise.shape != velocity.shape:
        raise ValueError(f"noise shape {tuple(noise.shape)} != velocity shape {tuple(velocity.shape)}")
    return noise - velocity


def residual_chunk(expert: Tensor, base: Tensor) -> Tensor:
    """``expert - base`` with matching shapes."""
    if expert.shape != base.shape:
        raise ValueError(f"expert shape {tuple(expert.shape)} != base shape {tuple(base.shape)}")
    return expert.float() - base.float()


def average_base_prediction(samples: Tensor) -> Tensor:
    """Mean base chunk over the noise axis. ``samples`` is ``(N, time, dim)``."""
    if samples.ndim != 3 or samples.shape[0] < 1:
        raise ValueError(f"samples must be (N, time, dim), got {tuple(samples.shape)}")
    return samples.float().mean(dim=0)


def prediction_variance(samples: Tensor) -> Tensor:
    """Variance of base chunks across noise samples. ``samples`` is ``(N, ...)``."""
    if samples.shape[0] < 2:
        raise ValueError("variance across noise samples needs at least two samples")
    return samples.float().var(dim=0, unbiased=False)


def parallel_perpendicular(
    delta_xyz: Tensor,
    direction: Tensor,
    *,
    eps: float = 1e-3,
) -> tuple[Tensor, Tensor, Tensor]:
    """Split a XYZ residual into components along ``direction``.

    ``direction`` does not need to be a unit vector. When its norm is below
    ``eps`` the split is undefined: both components are zero and the valid
    mask is false. Callers then leave the residual unsplit or drop it.
    """
    if delta_xyz.shape[-1] != 3 or direction.shape[-1] != 3:
        raise ValueError("parallel split expects XYZ vectors")
    if delta_xyz.shape[:-1] != direction.shape[:-1]:
        raise ValueError(
            f"delta shape {tuple(delta_xyz.shape)} does not match direction {tuple(direction.shape)}"
        )
    norm = direction.float().norm(dim=-1, keepdim=True)
    valid = norm.squeeze(-1) >= float(eps)
    unit = direction.float() / norm.clamp_min(float(eps))
    magnitude = (delta_xyz.float() * unit).sum(dim=-1, keepdim=True)
    parallel = magnitude * unit
    perpendicular = delta_xyz.float() - parallel
    zeros = torch.zeros_like(parallel)
    valid_b = valid.unsqueeze(-1)
    return (
        torch.where(valid_b, parallel, zeros),
        torch.where(valid_b, perpendicular, zeros),
        valid,
    )


def _select_parts(delta: Tensor, parts: str, steps: int | None) -> Tensor:
    if parts not in RESIDUAL_PARTS:
        raise ValueError(f"parts must be one of {RESIDUAL_PARTS}, got {parts!r}")
    selected = delta.float().clone()
    if parts == "xyz":
        selected[..., 3:] = 0
    elif parts == "gripper":
        selected[..., :3] = 0
    if steps is not None:
        if steps < 1 or steps > selected.shape[-2]:
            raise ValueError(f"residual steps must be in 1..{selected.shape[-2]}, got {steps}")
        if steps < selected.shape[-2]:
            selected[..., steps:, :] = 0
    return selected


def bound_correction(delta: Tensor, max_norm: float) -> tuple[Tensor, Tensor]:
    """Scale each step so its command L2 is at most ``max_norm``.

    The mask is true where a step was shortened. ``max_norm <= 0`` disables
    the bound.
    """
    if max_norm <= 0:
        return delta, torch.zeros(delta.shape[:-1], dtype=torch.bool, device=delta.device)
    norms = delta.float().norm(dim=-1, keepdim=True)
    scale = (float(max_norm) / norms.clamp_min(1e-8)).clamp(max=1.0)
    bounded = delta.float() * scale
    return bounded, (norms.squeeze(-1) > float(max_norm))


def apply_residual(
    base: Tensor,
    delta: Tensor,
    *,
    weight: float,
    parts: str = "both",
    steps: int | None = None,
    parallel_only: bool = False,
    direction: Tensor | None = None,
    max_correction: float = 1.0,
    command_limit: float = 1.0,
    mean: Tensor | None = None,
    std: Tensor | None = None,
) -> tuple[Tensor, dict]:
    """Build ``base + weight * correction`` and keep commands inside limits.

    When ``mean`` and ``std`` are set, the bound and the clip run in
    environment command space and the result is normalized again. Otherwise
    both run in the space of ``base``. ``parallel_only`` needs ``direction``,
    the current intended XYZ displacement.
    """
    if weight < 0:
        raise ValueError(f"residual weight must be non-negative, got {weight}")
    correction = _select_parts(delta, parts, steps)
    info: dict = {"parallel_valid": None, "parallel_norm": 0.0, "perpendicular_norm": 0.0}
    if parallel_only:
        if direction is None:
            raise ValueError("parallel-only residual correction requires a direction")
        if parts == "gripper":
            raise ValueError("parallel-only correction does not apply to a gripper-only residual")
        xyz = correction[..., :3]
        if direction.shape != xyz.shape:
            if direction.shape == (3,):
                direction = direction.reshape(*([1] * (xyz.ndim - 1)), 3).expand_as(xyz)
            else:
                raise ValueError(
                    f"direction shape {tuple(direction.shape)} does not match XYZ {tuple(xyz.shape)}"
                )
        parallel, perpendicular, valid = parallel_perpendicular(xyz, direction)
        correction = correction.clone()
        correction[..., :3] = parallel
        info["parallel_valid"] = bool(valid.reshape(-1).all().item())
        info["parallel_norm"] = float(parallel.norm().item())
        info["perpendicular_norm"] = float(perpendicular.norm().item())
    else:
        xyz = correction[..., :3]
        info["parallel_norm"] = float(xyz.norm().item())
        info["perpendicular_norm"] = 0.0
    scaled = float(weight) * correction
    in_commands = mean is not None and std is not None
    if in_commands:
        base_cmd = unnormalize_commands(base, mean, std)
        # A residual is a difference of normalized actions. In command space
        # that difference is ``scaled * std`` because the mean cancels.
        scale = std.float().reshape(*([1] * (scaled.ndim - 1)), -1)
        delta_cmd = meaningful_actions(scaled) * scale.to(dtype=scaled.dtype, device=scaled.device)
        bounded, shortened = bound_correction(delta_cmd, max_correction)
        target_cmd = base_cmd + bounded
        clipped = target_cmd.clamp(-float(command_limit), float(command_limit))
        center = mean.float().reshape(*([1] * (clipped.ndim - 1)), -1)
        width = std.float().reshape(*([1] * (clipped.ndim - 1)), -1)
        normalized = (clipped - center.to(dtype=clipped.dtype, device=clipped.device)) / width.to(
            dtype=clipped.dtype, device=clipped.device
        )
        output = base.float().clone()
        output[..., :4] = normalized
        info["shortened_fraction"] = float(shortened.float().mean().item())
        info["clip_fraction"] = float((clipped != target_cmd).float().mean().item())
        info["correction_norm"] = float(bounded.norm().item())
        return output, info
    bounded, shortened = bound_correction(meaningful_actions(scaled), max_correction)
    output = base.float().clone()
    output[..., :4] = output[..., :4] + bounded
    info["shortened_fraction"] = float(shortened.float().mean().item())
    info["clip_fraction"] = 0.0
    info["correction_norm"] = float(bounded.norm().item())
    return output, info


def integrate_toward_target(
    denoise_fn,
    noise: Tensor,
    target: Tensor,
    num_steps: int,
    *,
    beta: float,
    schedule: str,
    steer_steps: int | None = None,
    dim_mask: Tensor | None = None,
) -> Tensor:
    """Steered integration whose target may depend on the first unsteered velocity.

    ``target`` may be a tensor or a callable ``(noise, first_velocity) -> prior``.
    The first velocity is the one already required at ``t = 1``; it is not
    recomputed.
    """
    from robot_memory.flow_steering import apply_dimension_mask

    if num_steps < 1:
        raise ValueError(f"num_steps must be positive, got {num_steps}")
    bsize = noise.shape[0]
    device = noise.device
    dt = -1.0 / num_steps
    x_t = noise
    prior = None
    mask = None
    for step in range(num_steps):
        time = torch.full((bsize,), 1.0 + step * dt, dtype=torch.float32, device=device)
        v_base = denoise_fn(x_t, time)
        if step == 0:
            prior_tensor = target(x_t, v_base) if callable(target) else target
            if prior_tensor.shape[-1] != noise.shape[-1]:
                raise ValueError("residual target action dim does not match the noise")
            if prior_tensor.ndim == 2:
                prior_tensor = prior_tensor.unsqueeze(0).expand(bsize, -1, -1)
            prior, mask = prepare_masked_prior(prior_tensor, noise, steer_steps)
            mask = apply_dimension_mask(mask, dim_mask, noise)
        assert prior is not None
        guided = guided_velocity(
            v_base, x_t, prior, time, beta=beta, schedule=schedule, mask=mask
        )
        x_t = x_t + dt * guided
    return x_t


def make_residual_prior_builder(
    deltas: Tensor,
    retrieval_log: list,
    *,
    weight: float,
    parts: str = "both",
    steps: int | None = None,
    parallel_only: bool = False,
    max_correction: float = 1.0,
    mean: Tensor | None = None,
    std: Tensor | None = None,
):
    """Steering target ``base + weight * residual`` for the retrieved row.

    ``retrieval_log`` must already contain the current chunk's diagnostics,
    including ``indices``. ``deltas`` is aligned with the memory bank.
    """
    stored = deltas.detach().float().cpu()

    def builder(retrieved: Tensor, noise: Tensor, velocity: Tensor) -> Tensor:
        del retrieved
        if not retrieval_log or "indices" not in retrieval_log[-1]:
            raise RuntimeError("residual steering needs the retrieved memory index")
        index = int(retrieval_log[-1]["indices"][0])
        base = first_step_clean_action(noise[0], velocity[0])
        delta = stored[index].to(device=base.device, dtype=base.dtype)
        if delta.shape[-1] != base.shape[-1]:
            wide = torch.zeros_like(base)
            wide[..., : delta.shape[-1]] = delta
            delta = wide
        direction = base[..., :3].sum(dim=-2) if parallel_only else None
        target, info = apply_residual(
            base,
            delta,
            weight=weight,
            parts=parts,
            steps=steps,
            parallel_only=parallel_only,
            direction=direction,
            max_correction=max_correction,
            mean=mean,
            std=std,
        )
        retrieval_log[-1]["residual_correction_norm"] = float(info["correction_norm"])
        retrieval_log[-1]["residual_clip_fraction"] = float(info["clip_fraction"])
        retrieval_log[-1]["residual_shortened_fraction"] = float(info["shortened_fraction"])
        retrieval_log[-1]["residual_parallel_norm"] = float(info["parallel_norm"])
        retrieval_log[-1]["residual_perpendicular_norm"] = float(info["perpendicular_norm"])
        return target

    return builder
