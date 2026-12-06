"""Retrieve-then-Steer components adapted from the official π0.5/LIBERO release.

Upstream: https://github.com/ZJC25127/Retrieve-then-Steer
commit ``c65a25f8fdb65345742d657356f60894eaf425da``.
Paper: https://arxiv.org/abs/2605.10094

This module ports retrieval, DTW consistency, elite-prior aggregation, and
confidence-adaptive sampler initialization. It does not copy the online VLAC
memory writer. Meta-World actions are 4-D (xyz + gripper), so SO(3) geodesic
aggregation is unused. ``HOLDOUT_RTS`` leaves the similarity threshold unset.
``PUBLISHED_RTS`` and ``plan_gated_action`` are the released-json gate used by
validation calibration, not by the PCA-8 holdout run.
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


HOLDOUT_RTS = dict(
    top_k=10,
    tau=0.05,
    dtw_filter=True,
    dtw_drop_fraction=0.5,
    dtw_min_candidates=3,
    t0=0.6,
    num_steps=10,
    n_action=4,
    adaptive_t0=False,
    phase_filter=False,
    threshold=None,
)

# Released experiments/resources/memory_configs/pi05_memory_dtw.json.
# Documented adaptations: SmolVLA's schedule has 10 Euler steps, not 8, and
# 4-D Meta-World actions use the linear mean. The phase filter stays off,
# matching that json. Keys are still the caller's responsibility.
PUBLISHED_RTS = dict(
    top_k=10,
    threshold=0.9992,
    tau=0.0002,
    dtw_filter=True,
    dtw_drop_fraction=0.3,
    dtw_min_candidates=3,
    adaptive_t0=True,
    t0=0.85,
    fixed_t0=0.85,
    t_min=0.42,
    t_max=1.0,
    t0_sim_ref=0.9992,
    t0_sim_scale=0.0005,
    t0_gamma=2.0,
    t0_alpha=1.0,
    t0_beta=0.05,
    t0_stat="mean",
    num_steps=10,
    n_action=4,
    phase_filter=False,
    fallback_t0=0.98,
)

FALLBACK_T0 = 0.98
THRESHOLD_QUANTILE = 0.10


def dtw_consistency(
    actions: np.ndarray,
    similarities: np.ndarray,
    config: dict[str, Any] | None = None,
    *,
    n_action: int | None = None,
):
    """Pairwise multivariate DTW; drop high-median-distance candidates.

    Copied from upstream ``dtw_consistency``: unrestricted monotone alignment,
    both endpoints included, Euclidean costs, similarity as the tie break.
    ``n_action`` limits the local cost to the real Meta-World dims (xyz+gripper).
    """
    config = UPSTREAM_DEFAULTS if config is None else config
    count = len(similarities)
    info = dict(before=count, after=count, removed=0, sigma=0.0, median=0.0, selected=np.arange(count))
    source = np.asarray(actions, dtype=np.float32)
    similarities = np.asarray(similarities, dtype=np.float32)
    if not config["dtw_filter"] or count < 2:
        return source, similarities, info
    real = source if n_action is None else source[..., : int(n_action)]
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
        selected=selected,
        scores=scores,
    )
    return source[selected], np.asarray(similarities, dtype=np.float32)[selected], info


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


def softmax_weights(similarities: np.ndarray, tau: float) -> np.ndarray:
    shifted = np.exp((np.asarray(similarities, dtype=np.float64) - float(np.max(similarities))) / float(tau))
    weights = shifted / shifted.sum()
    return weights.astype(np.float32)


def elite_prior(actions: np.ndarray, similarities: np.ndarray, tau: float) -> np.ndarray:
    """Similarity-weighted average after a max-shift softmax, matching upstream."""
    weights = softmax_weights(similarities, tau)
    return (np.asarray(actions, dtype=np.float32) * weights[:, None, None]).sum(axis=0).astype(np.float32)


def retrieve_topk(
    query: np.ndarray,
    keys: np.ndarray,
    actions: np.ndarray,
    *,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cosine top-k with no similarity gate. Banks smaller than k keep every row."""
    query = np.asarray(query, dtype=np.float32).reshape(-1)
    keys = np.asarray(keys, dtype=np.float32)
    query = query / (np.linalg.norm(query) + 1e-8)
    keys = keys / (np.linalg.norm(keys, axis=1, keepdims=True) + 1e-8)
    similarities = keys @ query
    if similarities.size < 1:
        empty = np.asarray(actions, dtype=np.float32)[:0]
        return empty, similarities, np.zeros((0,), dtype=np.int64)
    k = min(int(top_k), int(similarities.shape[0]))
    order = np.argsort(-similarities)[:k]
    return np.asarray(actions, dtype=np.float32)[order], similarities[order], order.astype(np.int64)


def plan_elite_action(
    query: np.ndarray,
    keys: np.ndarray,
    actions: np.ndarray,
    *,
    config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Top-k cosine, DTW consistency, then similarity-weighted elite chunk."""
    settings = {**HOLDOUT_RTS, **(config or {})}
    short_actions, short_sim, order = retrieve_topk(query, keys, actions, top_k=int(settings["top_k"]))
    dtw_config = {
        **UPSTREAM_DEFAULTS,
        "dtw_filter": bool(settings["dtw_filter"]),
        "dtw_drop_fraction": float(settings["dtw_drop_fraction"]),
        "dtw_min_candidates": int(settings["dtw_min_candidates"]),
    }
    kept_actions, kept_sim, info = dtw_consistency(
        short_actions,
        short_sim,
        dtw_config,
        n_action=int(settings["n_action"]),
    )
    if kept_actions.shape[0] < 1:
        raise ValueError("RtS retrieval returned no candidates")
    weights = softmax_weights(kept_sim, float(settings["tau"]))
    prior = (kept_actions * weights[:, None, None]).sum(axis=0).astype(np.float32)
    selected = np.asarray(info.get("selected", np.arange(len(kept_sim))), dtype=np.int64)
    return prior, {
        "shortlist_index": order,
        "shortlist_similarities": short_sim,
        "dtw_scores": None if "scores" not in info else np.asarray(info["scores"]),
        "kept_shortlist_index": order[selected],
        "kept_similarities": kept_sim,
        "weights": weights,
        "dtw": {key: info[key] for key in ("before", "after", "removed", "sigma", "median")},
        "t0": float(settings["t0"]),
    }


def plan_gated_action(
    query: np.ndarray,
    keys: np.ndarray,
    actions: np.ndarray,
    *,
    config: dict[str, Any],
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Published retrieval gate: threshold, DTW, adaptive start, then fallback.

    A missing prior means the caller should run the original sampler from t=1.
    That happens when every top-k cosine is below the threshold, or when the
    chosen start time is at least ``fallback_t0`` (0.98 in the official sampler).
    ``threshold=None`` keeps the shortlist. This is not the holdout planner.
    """
    settings = {**UPSTREAM_DEFAULTS, **config}
    short_actions, short_sim, order = retrieve_topk(query, keys, actions, top_k=int(settings["top_k"]))
    top1 = None if short_sim.size < 1 else float(short_sim[0])
    threshold = settings.get("threshold")
    if threshold is not None:
        keep = short_sim >= float(threshold)
        short_actions = short_actions[keep]
        short_sim = short_sim[keep]
        order = order[keep]
    empty_dtw = {"before": int(short_sim.shape[0]), "after": 0, "removed": 0, "sigma": 0.0, "median": 0.0}
    rejected = {
        "rejected": True,
        "reason": "below_threshold",
        "top1_cosine": top1,
        "t0": None,
        "shortlist_index": order,
        "shortlist_similarities": short_sim,
        "dtw_scores": None,
        "kept_shortlist_index": order[:0],
        "kept_similarities": short_sim[:0],
        "weights": np.zeros((0,), dtype=np.float32),
        "dtw": empty_dtw,
    }
    if short_actions.shape[0] < 1:
        return None, rejected
    dtw_config = {
        **UPSTREAM_DEFAULTS,
        "dtw_filter": bool(settings["dtw_filter"]),
        "dtw_drop_fraction": float(settings["dtw_drop_fraction"]),
        "dtw_min_candidates": int(settings["dtw_min_candidates"]),
    }
    kept_actions, kept_sim, info = dtw_consistency(
        short_actions,
        short_sim,
        dtw_config,
        n_action=int(settings["n_action"]),
    )
    if kept_actions.shape[0] < 1:
        rejected["reason"] = "dtw_empty"
        rejected["dtw"] = {key: info[key] for key in ("before", "after", "removed", "sigma", "median")}
        return None, rejected
    dtw_sigma = float(info.get("sigma", 0.0))
    if bool(settings["adaptive_t0"]):
        t0 = adaptive_t0(kept_sim, settings, dtw_sigma)
    else:
        t0 = float(settings.get("t0", settings["fixed_t0"]))
    selected = np.asarray(info.get("selected", np.arange(len(kept_sim))), dtype=np.int64)
    weights = softmax_weights(kept_sim, float(settings["tau"]))
    diagnostics = {
        "rejected": False,
        "reason": None,
        "top1_cosine": top1,
        "t0": float(t0),
        "shortlist_index": order,
        "shortlist_similarities": short_sim,
        "dtw_scores": None if "scores" not in info else np.asarray(info["scores"]),
        "kept_shortlist_index": order[selected],
        "kept_similarities": kept_sim,
        "weights": weights,
        "dtw": {key: info[key] for key in ("before", "after", "removed", "sigma", "median")},
    }
    if float(t0) >= float(settings.get("fallback_t0", FALLBACK_T0)):
        diagnostics["rejected"] = True
        diagnostics["reason"] = "t0_fallback"
        return None, diagnostics
    prior = (kept_actions * weights[:, None, None]).sum(axis=0).astype(np.float32)
    return prior, diagnostics


def favorable_adaptive_t0(similarity: float, config: dict[str, Any] | None = None) -> float:
    """Earliest adaptive start one cosine can produce.

    The mean of a shortlist is at most its top cosine, and a positive DTW
    penalty only pushes the start later. If this value is already at the
    fallback, every shortlist built from cosines this small falls back.
    """
    settings = dict(PUBLISHED_RTS if config is None else {**PUBLISHED_RTS, **config})
    settings["adaptive_t0"] = True
    return adaptive_t0(np.asarray([similarity], dtype=np.float64), settings, 0.0)


def retrieval_cannot_inject(
    max_top1: float,
    *,
    threshold: float | None,
    adaptive: bool,
    config: dict[str, Any] | None = None,
) -> bool:
    """True when top-1 cosines this small cannot change the sampler.

    The test uses the maximum cosine only. It does not look at success.
    """
    settings = PUBLISHED_RTS if config is None else {**PUBLISHED_RTS, **config}
    if threshold is not None and float(max_top1) < float(threshold):
        return True
    fallback = float(settings.get("fallback_t0", FALLBACK_T0))
    if adaptive and favorable_adaptive_t0(float(max_top1), settings) >= fallback:
        return True
    return False


def cosine_quantile_threshold(cosines: np.ndarray, quantile: float = THRESHOLD_QUANTILE) -> float:
    """Success-blind threshold. The caller must not pass rollout success."""
    values = np.asarray(cosines, dtype=np.float64).reshape(-1)
    if values.size < 1:
        raise ValueError("cannot calibrate a threshold from no retrievals")
    if not 0.0 <= float(quantile) <= 1.0:
        raise ValueError(f"quantile must be in [0, 1], got {quantile}")
    return float(np.quantile(values, float(quantile)))


def prefer_highest(scores: dict[str, float], preference: tuple[str, ...] | list[str]) -> str:
    """Highest score wins. An exact tie keeps the earliest preferred name."""
    order = tuple(preference)
    if not scores:
        raise ValueError("no scores to compare")
    missing = [name for name in order if name not in scores]
    extra = [name for name in scores if name not in order]
    if missing or extra:
        raise ValueError(f"score keys {sorted(scores)} do not match preference {list(order)}")
    best = max(scores.values())
    for name in order:
        if scores[name] == best:
            return name
    raise RuntimeError("prefer_highest did not select a name")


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


def expected_euler_steps(start_time: float, num_steps: int) -> int:
    """How many Euler steps ``integrate_from_start_time`` takes."""
    if num_steps < 1:
        raise ValueError(f"num_steps must be positive, got {num_steps}")
    dt = -1.0 / num_steps
    time_value = float(start_time)
    steps = 0
    while time_value >= -dt / 2:
        if time_value <= 1e-6:
            break
        time_value = time_value + dt
        steps += 1
        if steps > num_steps + 2:
            raise RuntimeError("expected_euler_steps exceeded the step budget")
    return steps


class EliteDTWRetriever:
    """PCA-key cosine top-10, DTW drop, softmax elite prior. No velocity mix."""

    def __init__(
        self,
        keys: np.ndarray | Tensor,
        actions: np.ndarray | Tensor,
        *,
        episode_ids: list[str] | None = None,
        task_ids: list[str] | None = None,
        timesteps: list[int] | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.embeddings = torch.as_tensor(keys, dtype=torch.float32).detach().cpu().contiguous()
        self.action_chunks = torch.as_tensor(actions, dtype=torch.float32).detach().cpu().contiguous()
        self.episode_ids = None if episode_ids is None else [str(value) for value in episode_ids]
        self.task_ids = None if task_ids is None else [str(value) for value in task_ids]
        self.timesteps = None if timesteps is None else [int(value) for value in timesteps]
        self.config = {**HOLDOUT_RTS, **(config or {})}
        self.center_mean = None
        self.last_embedding: Tensor | None = None
        self.last_diagnostics: dict[str, Any] | None = None
        self.last_selected_chunks: Tensor | None = None
        self.last_weights: Tensor | None = None

    def retrieve(self, embedding: Tensor) -> Tensor:
        query = embedding.detach().float().cpu().reshape(-1).numpy()
        prior, info = plan_elite_action(
            query,
            self.embeddings.numpy(),
            self.action_chunks.numpy(),
            config=self.config,
        )
        kept = np.asarray(info["kept_shortlist_index"], dtype=np.int64)
        kept_sim = np.asarray(info["kept_similarities"], dtype=np.float32)
        if kept.size < 1:
            raise RuntimeError("DTW elite retrieval kept no candidates")
        order = np.argsort(-kept_sim)
        kept = kept[order]
        kept_sim = kept_sim[order]
        weights = np.asarray(info["weights"], dtype=np.float32)[order]
        prior_tensor = torch.as_tensor(prior, dtype=torch.float32)
        self.last_embedding = self.embeddings[int(kept[0])]
        self.last_selected_chunks = self.action_chunks.index_select(0, torch.as_tensor(kept, dtype=torch.long))
        self.last_weights = torch.as_tensor(weights, dtype=torch.float32)
        scores = [float(value) for value in kept_sim.tolist()]
        episode_ids = None if self.episode_ids is None else [self.episode_ids[int(index)] for index in kept.tolist()]
        source_tasks = None if self.task_ids is None else [self.task_ids[int(index)] for index in kept.tolist()]
        chosen_times = None if self.timesteps is None else [self.timesteps[int(index)] for index in kept.tolist()]
        self.last_diagnostics = {
            "scores": scores,
            "indices": [int(index) for index in kept.tolist()],
            "episode_ids": episode_ids,
            "source_tasks": source_tasks,
            "timesteps": chosen_times,
            "weights": [float(value) for value in weights.tolist()],
            "n_distinct_episodes": None if episode_ids is None else len(set(episode_ids)),
            "mode": "elite_dtw",
            "top_k": int(self.config["top_k"]),
            "selected_cosine": scores[0],
            "top1_cosine": scores[0],
            "dtw": info["dtw"],
            "selected_source_task": None if not source_tasks else source_tasks[0],
            "selected_episode_id": None if not episode_ids else episode_ids[0],
            "selected_timestep": None if not chosen_times else chosen_times[0],
        }
        return prior_tensor
