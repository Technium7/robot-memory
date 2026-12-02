"""Retrieve-then-Steer components adapted from the official π0.5/LIBERO release.

Upstream: https://github.com/ZJC25127/Retrieve-then-Steer
commit ``c65a25f8fdb65345742d657356f60894eaf425da``.
Paper: https://arxiv.org/abs/2605.10094

This module ports retrieval, DTW consistency, elite-prior aggregation, and
confidence-adaptive sampler initialization. It does not copy the online VLAC
memory writer. Meta-World actions are 4-D (xyz + gripper), so SO(3) geodesic
aggregation is unused. Similarity thresholds from LIBERO visual keys are not
transferred blindly onto Last-H.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor

# Official DEFAULT_CONFIG in experiments/scripts/memory_policy.py
UPSTREAM_COMMIT = "c65a25f8fdb65345742d657356f60894eaf425da"
UPSTREAM_DEFAULTS = dict(
    max_entries=900,
    top_k=10,
    threshold=0.9991,
    tau=0.05,
    phase_filter=True,
    phase_window=10,
    phase_min_candidates=3,
    adaptive_t0=True,
    t_min=0.75,
    t_max=1.0,
    fixed_t0=0.75,
    t0_sim_ref=0.9992,
    t0_sim_scale=5e-4,
    t0_gamma=2.0,
    t0_stat="mean",
    dtw_filter=False,
    dtw_drop_fraction=0.5,
    dtw_min_candidates=3,
    t0_alpha=1.0,
    t0_beta=0.05,
    sampling_steps=10,
)


def dtw_consistency(actions: np.ndarray, similarities: np.ndarray, config: dict[str, Any] | None = None):
    """Pairwise multivariate DTW; drop high-median-distance candidates.

    Copied from upstream ``dtw_consistency``: unrestricted monotone alignment,
    both endpoints included, Euclidean costs, similarity as the tie break.
    """
    config = UPSTREAM_DEFAULTS if config is None else config
    count = len(similarities)
    info = dict(before=count, after=count, removed=0, sigma=0.0, median=0.0)
    if not config["dtw_filter"] or count < 2:
        return actions, similarities, info
    real = np.asarray(actions, dtype=np.float32)
    left, right = np.triu_indices(count, k=1)
    local = np.linalg.norm(real[left, :, None, :] - real[right, None, :, :], axis=-1)
    horizon = real.shape[1]
    costs = np.full((len(left), horizon + 1, horizon + 1), np.inf, dtype=np.float32)
    costs[:, 0, 0] = 0
    for i in range(1, horizon + 1):
        for j in range(1, horizon + 1):
            previous = np.minimum(np.minimum(costs[:, i - 1, j], costs[:, i, j - 1]), costs[:, i - 1, j - 1])
            costs[:, i, j] = local[:, i - 1, j - 1] + previous
    distances = np.full((count, count), np.nan, dtype=np.float32)
    distances[left, right] = distances[right, left] = costs[:, -1, -1]
    scores = np.nanmedian(distances, axis=1)
    selected = np.arange(count)
    if count >= config["dtw_min_candidates"]:
        keep = max(1, int(np.ceil(count * (1.0 - config["dtw_drop_fraction"]))))
        selected = np.lexsort((-similarities, scores))[:keep]
        selected = np.sort(selected)
    info.update(
        after=len(selected),
        removed=count - len(selected),
        sigma=float(np.std(scores[selected])),
        median=float(np.median(scores[selected])),
    )
    return actions[selected], similarities[selected], info


def retrieval_confidence(similarities: np.ndarray, config: dict[str, Any] | None = None, dtw_sigma: float = 0.0) -> float:
    config = UPSTREAM_DEFAULTS if config is None else config
    statistic = np.max(similarities) if config.get("t0_stat", "mean") == "max" else np.mean(similarities)
    visual = np.clip((float(statistic) - config["t0_sim_ref"]) / config["t0_sim_scale"], -5, 5)
    return float(config["t0_alpha"] * visual - config["t0_beta"] * dtw_sigma)


def adaptive_t0(similarities: np.ndarray, config: dict[str, Any] | None = None, dtw_sigma: float = 0.0) -> float:
    config = UPSTREAM_DEFAULTS if config is None else config
    if not config["adaptive_t0"]:
        return float(config["fixed_t0"])
    confidence = retrieval_confidence(similarities, config, dtw_sigma)
    floor = config["t_min"]
    ceiling = config.get("t_max", 1.0)
    return float(floor + (ceiling - floor) / (1 + np.exp(config["t0_gamma"] * confidence)))


def elite_prior(actions: np.ndarray, similarities: np.ndarray, tau: float) -> np.ndarray:
    """Similarity-weighted average after a max-shift softmax, matching upstream."""
    shifted = np.exp((similarities - similarities.max()) / tau)
    weights = shifted / shifted.sum()
    return (actions * weights[:, None, None]).sum(axis=0).astype(np.float32)


def retrieve_shortlist(
    query: np.ndarray,
    keys: np.ndarray,
    actions: np.ndarray,
    *,
    top_k: int,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    query = query / (np.linalg.norm(query) + 1e-8)
    keys = keys / (np.linalg.norm(keys, axis=1, keepdims=True) + 1e-8)
    similarities = keys @ query
    k = min(int(top_k), len(similarities))
    order = np.argpartition(-similarities, k - 1)[:k]
    order = order[np.argsort(-similarities[order])]
    keep = similarities[order] >= threshold
    return actions[order[keep]], similarities[order[keep]]


def mix_start_state(prior: Tensor, noise: Tensor, t0: float) -> Tensor:
    """``x_t0 = (1 - t0) * prior + t0 * eps``. SmolVLA: t=1 noise, t=0 action."""
    start = float(t0)
    if start < 0.0 or start > 1.0:
        raise ValueError(f"t0 must be in [0, 1], got {t0}")
    if prior.shape != noise.shape:
        raise ValueError(f"prior {tuple(prior.shape)} != noise {tuple(noise.shape)}")
    return (1.0 - start) * prior + start * noise


def integrate_from_start_time(
    denoise_fn,
    x_t: Tensor,
    start_time: float,
    num_steps: int,
) -> tuple[Tensor, int]:
    """Euler from ``start_time`` to 0 with ``dt = -1/num_steps``, matching upstream."""
    if num_steps < 1:
        raise ValueError(f"num_steps must be positive, got {num_steps}")
    dt = -1.0 / num_steps
    time_value = float(start_time)
    steps = 0
    state = x_t
    while time_value >= -dt / 2:
        if time_value <= 1e-6:
            break
        time = torch.full((state.shape[0],), time_value, dtype=torch.float32, device=state.device)
        velocity = denoise_fn(state, time)
        state = state + dt * velocity
        time_value = time_value + dt
        steps += 1
        if steps > num_steps + 2:
            raise RuntimeError("integrate_from_start_time exceeded the step budget")
    return state, steps
