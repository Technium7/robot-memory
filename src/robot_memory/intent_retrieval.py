"""Action-intention scores, restricted-oracle coverage, and asymmetric retrieval.

Distances stay on the four Meta-World command dimensions. Direction and
displacement are computed in environment command space. A near-zero summed
displacement has no direction: both sides still is agreement, and one side
still is left out of the cosine.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn

from robot_memory.action_metrics import (
    MEANINGFUL_DIMS,
    direction_cosine,
    gripper_abs_error,
    meaningful_actions,
    unnormalize_commands,
)
from robot_memory.compressors import l2_normalize
from robot_memory.heldout import candidate_mask

NEAR_ORACLE_ABS = 0.02
NEAR_ORACLE_REL = 0.10
STATIONARY_COMMAND_EPS = 1e-3
# Standardized direction inserted when the cosine is undefined.
DROPPED_DIRECTION = 0.0


def oracle_distance_recovery(
    d_top1: float,
    d_selected: float,
    d_global: float,
    *,
    atol: float = 1e-6,
) -> dict[str, float | bool | None]:
    """Fraction of the top-1-to-oracle gap closed by the selected candidate.

    A zero denominator means the cosine top-1 is already as close as the
    global oracle. Recovery is then 1 when the selected candidate matches
    that distance, and null when it does not.
    """
    top1 = float(d_top1)
    selected = float(d_selected)
    global_distance = float(d_global)
    if not all(map(math_isfinite, (top1, selected, global_distance))):
        raise ValueError("oracle distances must be finite")
    if selected < global_distance - atol:
        raise ValueError(
            f"selected distance {selected} is below the global oracle {global_distance}"
        )
    gap = top1 - global_distance
    if abs(gap) <= atol:
        matched = abs(selected - global_distance) <= atol
        return {
            "recovery": 1.0 if matched else None,
            "zero_denominator": True,
            "gap": gap,
        }
    return {
        "recovery": (top1 - selected) / gap,
        "zero_denominator": False,
        "gap": gap,
    }


def math_isfinite(value: float) -> bool:
    return value == value and abs(value) != float("inf")


def is_near_oracle(
    distance: float,
    d_global: float,
    *,
    abs_tol: float = NEAR_ORACLE_ABS,
    rel_tol: float = NEAR_ORACLE_REL,
) -> bool:
    """True when ``distance`` is within a small absolute or relative band of the oracle."""
    if abs_tol < 0 or rel_tol < 0:
        raise ValueError("near-oracle tolerances must be non-negative")
    allowance = max(float(abs_tol), float(rel_tol) * float(d_global))
    return float(distance) <= float(d_global) + allowance


def cosine_rank(scores: Tensor, index: int, allowed: Tensor) -> int:
    """1-based rank under cosine. Higher scores rank first. Ties take the better rank."""
    if scores.ndim != 1 or allowed.shape != scores.shape or allowed.dtype != torch.bool:
        raise ValueError("scores and allowed must be a vector and a bool mask of the same length")
    if index < 0 or index >= scores.shape[0] or not bool(allowed[index].item()):
        raise ValueError(f"index {index} is outside the allowed set")
    better = (scores > scores[index]) & allowed
    return int(better.sum().item()) + 1


def fit_standardizer(values: Tensor) -> dict[str, float | int | bool]:
    """Mean and population std of the finite entries. A zero std is flagged."""
    flat = values.detach().float().reshape(-1)
    finite = flat[torch.isfinite(flat)]
    if finite.numel() < 2:
        raise ValueError("a standardizer needs at least two finite values")
    mean = float(finite.mean().item())
    std = float(finite.std(unbiased=False).item())
    return {"mean": mean, "std": std, "n": int(finite.numel()), "zero_std": std < 1e-8}


def apply_standardizer(values: Tensor, stats: dict) -> Tensor:
    """``(x - mean) / std``. A zero-std component becomes zero, not a huge weight."""
    flat = values.float()
    if bool(stats["zero_std"]):
        return torch.zeros_like(flat)
    std = float(stats["std"])
    if std <= 0:
        raise ValueError("standardizer std must be positive when zero_std is false")
    return (flat - float(stats["mean"])) / std


def _command_displacement(actions: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    """Summed XYZ in environment command space. ``actions`` is normalized ``(..., time, dim)``."""
    commands = unnormalize_commands(meaningful_actions(actions), mean, std)
    return commands[..., :3].sum(dim=-2)


def prefix_signals(
    query: Tensor,
    candidates: Tensor,
    mean: Tensor,
    std: Tensor,
    *,
    horizon: int,
) -> dict[str, Tensor]:
    """Per-candidate five-step signals. ``query`` is ``(time, dim)`` and candidates are ``(n, time, dim)``.

    ``l2`` is the mean squared Euclidean distance on the normalized command.
    Direction and displacement magnitude use unnormalized XYZ. Gripper error
    is the mean absolute difference of the gripper channel. Direction is NaN
    when either side is stationary, except both-stationary windows, which
    score 1.
    """
    if query.ndim != 2 or candidates.ndim != 3:
        raise ValueError("prefix_signals expects query (time, dim) and candidates (n, time, dim)")
    if horizon < 1:
        raise ValueError(f"horizon must be positive, got {horizon}")
    if query.shape[0] < horizon or candidates.shape[1] < horizon:
        raise ValueError("the action prefix is shorter than the horizon")
    if candidates.shape[-1] < MEANINGFUL_DIMS or query.shape[-1] < MEANINGFUL_DIMS:
        raise ValueError("actions need four command dimensions")
    left = meaningful_actions(query[:horizon]).unsqueeze(0)
    right = meaningful_actions(candidates[:, :horizon])
    delta = left - right
    l2 = delta.pow(2).sum(dim=-1).mean(dim=-1)
    query_disp = _command_displacement(left, mean, std)
    memory_disp = _command_displacement(right, mean, std)
    query_norm = query_disp.norm(dim=-1)
    memory_norm = memory_disp.norm(dim=-1)
    query_still = query_norm < STATIONARY_COMMAND_EPS
    memory_still = memory_norm < STATIONARY_COMMAND_EPS
    cosine, valid = direction_cosine(
        unnormalize_commands(left.expand_as(right), mean, std),
        unnormalize_commands(right, mean, std),
        eps=STATIONARY_COMMAND_EPS,
    )
    both_still = query_still & memory_still
    cosine = torch.where(both_still, torch.ones_like(cosine), cosine)
    valid = valid | both_still
    cosine = cosine.masked_fill(~valid, float("nan"))
    magnitude = (query_norm - memory_norm).abs()
    gripper = gripper_abs_error(left.expand_as(right), right)
    return {
        "l2": l2,
        "direction": cosine,
        "direction_valid": valid,
        "displacement": magnitude,
        "gripper": gripper,
        "query_stationary": query_still.expand_as(valid),
        "memory_stationary": memory_still,
        "xyz_l2": delta[..., :3].norm(dim=-1).mean(dim=-1),
        "memory_magnitude": memory_norm,
        "memory_gripper": right[..., 3].mean(dim=-1),
    }


def net_command_displacement(actions: Tensor, mean: Tensor, std: Tensor, *, horizon: int = 5) -> Tensor:
    """Summed XYZ displacement in environment command space.

    ``actions`` is normalized, shaped ``(time, dim)`` or ``(n, time, dim)``.
    The return is ``(3,)`` or ``(n, 3)``.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be positive, got {horizon}")
    single = actions.ndim == 2
    batch = actions.unsqueeze(0) if single else actions
    if batch.ndim != 3:
        raise ValueError(f"actions must be (time, dim) or (n, time, dim), got {tuple(actions.shape)}")
    if batch.shape[1] < horizon:
        raise ValueError("the action prefix is shorter than the horizon")
    displacement = _command_displacement(meaningful_actions(batch[:, :horizon]), mean, std)
    return displacement[0] if single else displacement


def direction_candidate_indices(
    query_displacement: Tensor,
    memory_displacement: Tensor,
    allowed: Tensor,
    count: int,
    *,
    stationary_eps: float = STATIONARY_COMMAND_EPS,
) -> dict[str, Tensor | str]:
    """Top ``count`` memories by cosine of net XYZ displacement.

    A near-zero query skips direction search and ranks the stationary memories
    by how little they move. Same-task rows must already be false in ``allowed``.
    """
    if query_displacement.shape != (3,) or memory_displacement.ndim != 2 or memory_displacement.shape[1] != 3:
        raise ValueError("displacements must be (3,) and (n, 3)")
    if allowed.shape != (memory_displacement.shape[0],) or allowed.dtype != torch.bool:
        raise ValueError("allowed must be a bool mask over the memory rows")
    if count < 1:
        raise ValueError(f"count must be positive, got {count}")
    if stationary_eps < 0:
        raise ValueError(f"stationary epsilon must be non-negative, got {stationary_eps}")
    query_norm = query_displacement.float().norm()
    memory_norm = memory_displacement.float().norm(dim=-1)
    if float(query_norm) < stationary_eps:
        mode = "stationary"
        scores = -memory_norm
        scores = scores.masked_fill(~allowed | (memory_norm >= stationary_eps), float("-inf"))
    else:
        mode = "direction"
        denom = query_norm * memory_norm
        scores = (memory_displacement.float() * query_displacement.float()).sum(dim=-1) / denom.clamp_min(1e-8)
        scores = scores.masked_fill(~allowed | (memory_norm < stationary_eps), float("-inf"))
    available = int(torch.isfinite(scores).sum().item())
    if available < 1:
        empty = torch.zeros(0, dtype=torch.long)
        return {"index": empty, "score": torch.zeros(0), "mode": mode}
    chosen_score, chosen_index = torch.topk(scores, k=min(int(count), available), largest=True, sorted=True)
    return {"index": chosen_index, "score": chosen_score, "mode": mode}


def select_union_member(signals: dict[str, Tensor], selector: str) -> int:
    """Index of the realistic choice inside one candidate union.

    ``direction`` takes the largest finite direction cosine and falls back to
    the smallest normalized L2 when every direction is undefined. ``l2`` takes
    the smallest normalized L2. Neither selector sees the expert action.
    """
    if selector not in {"direction", "l2"}:
        raise ValueError(f"selector must be direction or l2, got {selector!r}")
    distance = signals["l2"]
    if distance.ndim != 1 or distance.numel() < 1:
        raise ValueError("l2 signal must be a non-empty vector")
    if selector == "l2":
        return int(torch.argmin(distance).item())
    direction = signals["direction"]
    if direction.shape != distance.shape:
        raise ValueError("direction and l2 signals must share a shape")
    scores = direction.float().masked_fill(~torch.isfinite(direction), float("-inf"))
    if not bool(torch.isfinite(scores).any()):
        return int(torch.argmin(distance).item())
    return int(torch.argmax(scores).item())


def union_candidate_records(
    paths: Sequence[tuple[str, Tensor, Tensor]],
) -> dict[str, list]:
    """Merge ranked paths. The first path to name an index keeps the source."""
    order: list[int] = []
    source: list[str] = []
    rank: list[int] = []
    score: list[float] = []
    seen: set[int] = set()
    for name, indices, scores in paths:
        if indices.ndim != 1 or scores.shape != indices.shape:
            raise ValueError(f"{name} indices and scores must be matching vectors")
        for place, (index, value) in enumerate(zip(indices.tolist(), scores.tolist(), strict=True), start=1):
            key = int(index)
            if key in seen:
                continue
            seen.add(key)
            order.append(key)
            source.append(str(name))
            rank.append(place)
            score.append(float(value))
    return {"index": order, "source": source, "rank_in_path": rank, "score": score}


def select_episode_slice(episode_ids: Sequence[str], offset: int, limit: int) -> list[str]:
    """Take a contiguous unused slice. Development is ``[0:30]``; validation starts at 30."""
    if offset < 0 or limit < 1:
        raise ValueError(f"offset and limit must be non-negative and positive, got {offset}, {limit}")
    stop = int(offset) + int(limit)
    if stop > len(episode_ids):
        raise ValueError(f"requested episodes [{offset}:{stop}) but only {len(episode_ids)} are available")
    chosen = [str(episode_ids[index]) for index in range(int(offset), stop)]
    if len(set(chosen)) != len(chosen):
        raise ValueError("the episode slice contains duplicates")
    return chosen


def combined_retrieval_score(
    cosine: Tensor,
    signals: dict[str, Tensor],
    stats: dict[str, dict],
    lambdas: dict[str, float],
    *,
    use_cosine: bool = True,
) -> Tensor:
    """``S = cosine~ - λ_d d~ + λ_c c~ - λ_e e~`` on calibration statistics.

    An undefined direction contributes nothing. Direction-only and L2-only
    presets turn ``use_cosine`` off so a tied embedding cosine cannot decide
    the rank.
    """
    if cosine.shape != signals["l2"].shape:
        raise ValueError("cosine and action signals must share a shape")
    if use_cosine:
        score = apply_standardizer(cosine, stats["cosine"])
    else:
        score = torch.zeros_like(cosine, dtype=torch.float32)
    if float(lambdas.get("l2", 0.0)):
        score = score - float(lambdas["l2"]) * apply_standardizer(signals["l2"], stats["l2"])
    if float(lambdas.get("direction", 0.0)):
        direction = signals["direction"].float()
        valid = signals["direction_valid"].bool()
        filled = torch.where(valid, direction, torch.full_like(direction, float(stats["direction"]["mean"])))
        standardized = apply_standardizer(filled, stats["direction"])
        standardized = torch.where(valid, standardized, torch.full_like(standardized, DROPPED_DIRECTION))
        score = score + float(lambdas["direction"]) * standardized
    if float(lambdas.get("displacement", 0.0)):
        score = score - float(lambdas["displacement"]) * apply_standardizer(
            signals["displacement"], stats["displacement"]
        )
    return score


def finite_softmax_weights(scores: Tensor, temperature: float) -> Tensor:
    """Softmax over finite scores. Non-finite scores get weight 0. The rest sum to 1."""
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if scores.ndim != 1 or scores.numel() < 1:
        raise ValueError("weights need a non-empty score vector")
    finite = torch.isfinite(scores)
    if not bool(finite.any()):
        raise ValueError("every score is non-finite")
    scaled = scores.float() / float(temperature)
    scaled = scaled.masked_fill(~finite, float("-inf"))
    weights = torch.softmax(scaled, dim=0)
    weights = torch.where(finite, weights, torch.zeros_like(weights))
    total = weights.sum()
    if float(total) <= 0:
        raise ValueError("softmax weights vanished")
    return weights / total


def blend_action_chunks(chunks: Tensor, weights: Tensor) -> Tensor:
    """Weighted sum of the four command dimensions. Padding is copied from the heaviest chunk."""
    if chunks.ndim != 3:
        raise ValueError(f"chunks must be (n, time, dim), got {tuple(chunks.shape)}")
    if weights.ndim != 1 or weights.shape[0] != chunks.shape[0]:
        raise ValueError("weights must have one entry per chunk")
    if not torch.isfinite(weights).all():
        raise ValueError("blend weights must be finite")
    total = float(weights.sum().item())
    if abs(total - 1.0) > 1e-4:
        raise ValueError(f"blend weights must sum to 1, got {total}")
    command = chunks[..., :MEANINGFUL_DIMS].float()
    mixed = (weights.float()[:, None, None] * command).sum(dim=0)
    carrier = int(torch.argmax(weights).item())
    prior = chunks[carrier].float().clone()
    prior[:, :MEANINGFUL_DIMS] = mixed
    return prior


def consensus_keep_mask(
    direction: Tensor,
    valid: Tensor,
    *,
    threshold: float,
    anchor: int,
) -> Tensor:
    """Keep the anchor and every other candidate whose direction agrees with it.

    A candidate with an undefined direction against the anchor is dropped.
    The anchor itself is kept so the caller can still abstain on other grounds.
    """
    if direction.shape != valid.shape or direction.ndim != 1:
        raise ValueError("direction and its mask must be vectors of the same length")
    if anchor < 0 or anchor >= direction.shape[0]:
        raise ValueError(f"anchor {anchor} is outside the candidate set")
    keep = torch.zeros(direction.shape[0], dtype=torch.bool)
    keep[anchor] = True
    others = torch.ones_like(keep)
    others[anchor] = False
    keep = keep | (others & valid & (direction >= float(threshold)))
    return keep


def abstain_from_intention(
    direction: float | None,
    displacement: float,
    *,
    direction_min: float,
    displacement_max: float | None,
    query_stationary: bool,
    memory_stationary: bool,
) -> bool:
    """True when the best candidate should not steer the chunk.

    Two stationary prefixes are compatible. A moving query against a
    stationary memory, or a direction below ``direction_min``, abstains.
    """
    if query_stationary and memory_stationary:
        return False
    if direction is None or direction < float(direction_min):
        return True
    if displacement_max is not None and displacement > float(displacement_max):
        return True
    return False


def cross_task_pair_mask(task_ids: Sequence[str], episode_ids: Sequence[str]) -> Tensor:
    """Pairs allowed as cross-task training candidates.

    The diagonal, same-episode pairs, and same-task pairs are removed.
    """
    if len(task_ids) != len(episode_ids):
        raise ValueError("task ids and episode ids have different lengths")
    count = len(task_ids)
    allowed = torch.ones(count, count, dtype=torch.bool)
    for left, (task, episode) in enumerate(zip(task_ids, episode_ids, strict=True)):
        for right in range(count):
            if left == right or episode_ids[right] == episode or task_ids[right] == task:
                allowed[left, right] = False
    return allowed


def mixed_pair_mask(task_ids: Sequence[str], episode_ids: Sequence[str]) -> Tensor:
    """Pairs allowed when same-task memories may supervise retrieval.

    Same-episode pairs and the diagonal are still removed.
    """
    if len(task_ids) != len(episode_ids):
        raise ValueError("task ids and episode ids have different lengths")
    count = len(task_ids)
    allowed = torch.ones(count, count, dtype=torch.bool)
    for left, episode in enumerate(episode_ids):
        for right in range(count):
            if left == right or episode_ids[right] == episode:
                allowed[left, right] = False
    if not any(task != task_ids[0] for task in task_ids):
        # A single-task batch is a valid mixed mask; it is not cross-task.
        pass
    return allowed


def assert_memory_held_out(task_ids: Sequence[str], query_task: str) -> None:
    """Reject a bank that still contains the query task."""
    mask = candidate_mask(task_ids, query_task, same_task=False)
    if any(task == query_task and keep for task, keep in zip(task_ids, mask, strict=True)):
        raise AssertionError(f"{query_task} remained in the cross-task candidate mask")
    if any(task == query_task for task, keep in zip(task_ids, mask, strict=True) if keep):
        raise AssertionError(query_task)


def assert_disjoint_ids(left: Sequence[str], right: Sequence[str], *, name: str) -> None:
    """Reject an evaluation id that also appears in training."""
    overlap = sorted(set(left) & set(right))
    if overlap:
        preview = ", ".join(overlap[:8])
        raise ValueError(f"{name} ids overlap training and evaluation, including {preview}")


def _masked_softmax(logits: Tensor, allowed: Tensor) -> Tensor:
    finite = allowed & torch.isfinite(logits)
    safe = logits.masked_fill(~finite, 0.0)
    weights = torch.softmax(safe, dim=-1) * finite.to(dtype=logits.dtype)
    denom = weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return weights / denom


def cross_encoder_contrastive_loss(
    query_embeddings: Tensor,
    memory_embeddings: Tensor,
    distances: Tensor,
    allowed: Tensor,
    *,
    tau_z: float,
    tau_a: float,
) -> Tensor:
    """Cross-entropy of embedding softmax under five-step expert-distance targets.

    ``allowed`` is false for same-task, same-episode, and diagonal pairs when
    the caller built it that way. Rows with no allowed memory are skipped.
    """
    if tau_z <= 0 or tau_a <= 0:
        raise ValueError("contrastive temperatures must be positive")
    if query_embeddings.ndim != 2 or memory_embeddings.ndim != 2:
        raise ValueError("embeddings must be (batch, dim)")
    if query_embeddings.shape[-1] != memory_embeddings.shape[-1]:
        raise ValueError("query and memory embedding widths differ")
    if distances.shape != allowed.shape:
        raise ValueError("distances and the candidate mask must share a shape")
    if distances.shape[0] != query_embeddings.shape[0] or distances.shape[1] != memory_embeddings.shape[0]:
        raise ValueError("distance rows must match queries and columns must match memories")
    target_logits = (-distances.float() / float(tau_a)).masked_fill(~allowed, float("-inf"))
    valid = torch.isfinite(target_logits).any(dim=-1)
    if not bool(valid.any()):
        raise ValueError("no query has an allowed memory")
    targets = _masked_softmax(target_logits, allowed)
    logits = query_embeddings.float() @ memory_embeddings.float().transpose(0, 1) / float(tau_z)
    log_probs = torch.log_softmax(logits.masked_fill(~allowed, float("-inf")), dim=-1)
    log_probs = log_probs.masked_fill(~allowed, 0.0)
    targets = targets.masked_fill(~allowed, 0.0)
    return -(targets * log_probs).sum(dim=-1)[valid].mean()


def pairwise_ranking_loss(positive: Tensor, negative: Tensor, margin: float) -> Tensor:
    """Mean hinge ``max(0, δ - s+ + s-)`` over paired scores."""
    if margin < 0:
        raise ValueError(f"ranking margin must be non-negative, got {margin}")
    if positive.shape != negative.shape:
        raise ValueError("positive and negative scores must share a shape")
    return torch.relu(float(margin) - positive.float() + negative.float()).mean()


def select_hard_negatives(
    cosine: Tensor,
    distance: Tensor,
    allowed: Tensor,
    *,
    shortlist: int,
    n_negatives: int,
    min_distance: float,
) -> Tensor:
    """Highest-cosine memories inside the shortlist whose action distance is too large.

    Positives are whatever the caller already removed from ``allowed``. The
    returned indices are ordered from most similar embedding to least.
    """
    if shortlist < 1 or n_negatives < 1:
        raise ValueError("shortlist and n_negatives must be positive")
    if cosine.shape != distance.shape or cosine.shape != allowed.shape or cosine.ndim != 1:
        raise ValueError("cosine, distance, and allowed must be vectors of the same length")
    scores = cosine.float().masked_fill(~allowed, float("-inf"))
    available = int(torch.isfinite(scores).sum().item())
    if available < 1:
        return torch.zeros(0, dtype=torch.long)
    chosen_scores, chosen = torch.topk(scores, k=min(int(shortlist), available), largest=True, sorted=True)
    del chosen_scores
    far = distance[chosen] >= float(min_distance)
    picked = chosen[far][: int(n_negatives)]
    return picked.long()


def intention_horizon_metrics(
    estimate: Tensor,
    expert: Tensor,
    mean: Tensor,
    std: Tensor,
    horizons: Sequence[int],
) -> dict[str, dict[str, float | bool | None]]:
    """One-shot intention against the expert prefix at each horizon."""
    from robot_memory.action_metrics import chunk_distance_record

    if estimate.ndim != 2 or expert.ndim != 2:
        raise ValueError("intention metrics expect one (time, dim) pair")
    rows: dict[str, dict[str, float | bool | None]] = {}
    for horizon in horizons:
        width = int(horizon)
        if width < 1 or estimate.shape[0] < width or expert.shape[0] < width:
            continue
        record = chunk_distance_record(estimate[:width], expert[:width], mean=mean, std=std)
        signals = prefix_signals(estimate, expert.unsqueeze(0), mean, std, horizon=width)
        record["displacement_magnitude_error"] = float(signals["displacement"][0].item())
        record["xyz_per_step_l2"] = float(signals["xyz_l2"][0].item())
        record["gripper_sequence"] = float(signals["gripper"][0].item())
        rows[str(width)] = record
    if not rows:
        raise ValueError("no horizon fit inside the estimated and expert chunks")
    return rows


class RetrievalTower(nn.Module):
    """Scene and action MLP used on one side of an asymmetric retriever."""

    def __init__(
        self,
        *,
        mode: str,
        scene_dim: int = 960,
        action_steps: int = 16,
        action_dim: int = 4,
        embed_dim: int = 64,
    ) -> None:
        super().__init__()
        if mode not in {"scene", "action", "both"}:
            raise ValueError(f"mode must be scene, action, or both, got {mode!r}")
        if min(scene_dim, action_steps, action_dim, embed_dim) < 1:
            raise ValueError("tower sizes must be positive")
        self.mode = mode
        self.scene_dim = int(scene_dim)
        self.action_steps = int(action_steps)
        self.action_dim = int(action_dim)
        self.embed_dim = int(embed_dim)
        flat = self.action_steps * self.action_dim
        self.scene_encoder = nn.Sequential(
            nn.LayerNorm(self.scene_dim),
            nn.Linear(self.scene_dim, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
        )
        self.action_encoder = nn.Sequential(
            nn.LayerNorm(flat),
            nn.Linear(flat, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
        )
        fused = 256 if mode == "both" else 128
        self.fusion = nn.Sequential(
            nn.LayerNorm(fused),
            nn.Linear(fused, 128),
            nn.GELU(),
            nn.Linear(128, self.embed_dim),
        )

    def forward(self, scene: Tensor | None = None, actions: Tensor | None = None) -> Tensor:
        parts = []
        if self.mode in {"scene", "both"}:
            if scene is None or scene.ndim != 2 or scene.shape[-1] != self.scene_dim:
                raise ValueError(f"scene must be (batch, {self.scene_dim})")
            parts.append(self.scene_encoder(scene.float()))
        if self.mode in {"action", "both"}:
            if actions is None or actions.ndim != 3 or actions.shape[1] < self.action_steps:
                raise ValueError(f"actions must be (batch, >= {self.action_steps}, dim)")
            if actions.shape[-1] < self.action_dim:
                raise ValueError("actions are missing command dimensions")
            flat = actions[:, : self.action_steps, : self.action_dim].reshape(actions.shape[0], -1).float()
            parts.append(self.action_encoder(flat))
        fused = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        return l2_normalize(self.fusion(fused))


class AsymmetricCompressor(nn.Module):
    """Separate query and memory encoders. Weights are not shared."""

    def __init__(
        self,
        *,
        query_mode: str = "both",
        memory_mode: str = "both",
        query_steps: int = 16,
        memory_steps: int = 5,
        scene_dim: int = 960,
        action_dim: int = 4,
        embed_dim: int = 64,
    ) -> None:
        super().__init__()
        self.query_encoder = RetrievalTower(
            mode=query_mode,
            scene_dim=scene_dim,
            action_steps=query_steps,
            action_dim=action_dim,
            embed_dim=embed_dim,
        )
        self.memory_encoder = RetrievalTower(
            mode=memory_mode,
            scene_dim=scene_dim,
            action_steps=memory_steps,
            action_dim=action_dim,
            embed_dim=embed_dim,
        )
        self.embed_dim = int(embed_dim)

    def encode_query(self, scene: Tensor | None, actions: Tensor | None) -> Tensor:
        return self.query_encoder(scene, actions)

    def encode_memory(self, scene: Tensor | None, actions: Tensor | None) -> Tensor:
        return self.memory_encoder(scene, actions)


SIGNAL_LAMBDAS = {
    "cosine": {"l2": 0.0, "direction": 0.0, "displacement": 0.0},
    "direction": {"l2": 0.0, "direction": 1.0, "displacement": 0.0},
    "l2": {"l2": 1.0, "direction": 0.0, "displacement": 0.0},
    "cosine_direction": {"l2": 0.0, "direction": 1.0, "displacement": 0.0},
    "cosine_l2": {"l2": 1.0, "direction": 0.0, "displacement": 0.0},
    "cosine_direction_displacement": {"l2": 0.0, "direction": 1.0, "displacement": 1.0},
}


def signal_preset(name: str) -> dict:
    if name not in SIGNAL_LAMBDAS:
        raise ValueError(f"unknown signal preset {name!r}")
    return {
        "use_cosine": name == "cosine" or name.startswith("cosine_"),
        "lambdas": dict(SIGNAL_LAMBDAS[name]),
    }


def constrain_cosine_shortlist(
    indices: Tensor,
    cosines: Tensor,
    delta: float,
    cap: int = 50,
) -> tuple[Tensor, Tensor, Tensor, int]:
    """Keep candidates within ``delta`` of the best cosine, then cap the list.

    The best prefix candidate is always retained. ``cap`` is applied after the
    threshold, and the returned count is the number that passed the threshold
    before that cap. Ranks are 1-based positions in descending cosine order.
    """
    if indices.ndim != 1 or cosines.shape != indices.shape:
        raise ValueError("indices and cosines must be aligned 1-d tensors")
    if int(indices.numel()) < 1:
        raise ValueError("similarity shortlist needs at least one candidate")
    if float(delta) < 0.0 or int(cap) < 1:
        raise ValueError(f"delta must be non-negative and cap positive, got {delta}, {cap}")
    order = torch.argsort(cosines, descending=True, stable=True)
    rank_of = torch.empty(int(cosines.shape[0]), dtype=torch.long)
    rank_of[order] = torch.arange(1, int(cosines.shape[0]) + 1)
    best = cosines[int(order[0].item())]
    keep = cosines >= (best - float(delta))
    keep[int(order[0].item())] = True
    chosen = [int(position) for position in order.tolist() if bool(keep[int(position)].item())]
    uncapped = len(chosen)
    chosen = chosen[: int(cap)]
    chosen_index = torch.tensor(chosen, dtype=torch.long)
    return indices[chosen_index], cosines[chosen_index], rank_of[chosen_index], uncapped
