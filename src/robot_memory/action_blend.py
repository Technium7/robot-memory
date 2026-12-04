"""Blend a few retrieved action chunks into one flow-matching prior.

The prior is a single chunk. Denoising still runs once. Padding past the four
Meta-World command dimensions is copied from the top-ranked chunk and is not
averaged. Direction checks use unnormalized environment commands.
"""

from __future__ import annotations

import torch
from torch import Tensor

from robot_memory.action_metrics import subwindow_direction, unnormalize_commands
from robot_memory.retrieved_steering import CosineRetriever, aggregate_chunks, retrieval_weights

GRIPPER_MODES = ("both", "xyz", "top1_gripper")
BLEND_MODES = ("top1", "uniform", "softmax", "consensus")
REFERENCES = ("top1", "intent")


def distinct_episode_order(order: list[int], episode_ids: list[str], k: int) -> list[int]:
    """Keep the best row of each episode, preserving cosine rank."""
    if k < 1:
        raise ValueError(f"k must be positive, got {k}")
    chosen: list[int] = []
    seen: set[str] = set()
    for index in order:
        episode = episode_ids[int(index)]
        if episode in seen:
            continue
        seen.add(episode)
        chosen.append(int(index))
        if len(chosen) == int(k):
            break
    if not chosen:
        raise RuntimeError("diversity filter kept no candidates")
    return chosen


def _as_vector(scores: Tensor) -> Tensor:
    flat = scores.detach().float().cpu().reshape(-1)
    if flat.numel() < 1:
        raise ValueError("blending needs at least one score")
    return flat


def base_weights(scores: Tensor, mode: str, temperature: float) -> Tensor:
    """Weights before consensus or intent rejection."""
    if mode not in BLEND_MODES:
        raise ValueError(f"blend mode must be one of {BLEND_MODES}, got {mode!r}")
    if mode == "consensus":
        return retrieval_weights(scores, "softmax", temperature)
    if mode == "top1":
        return retrieval_weights(scores, "top1", temperature)
    return retrieval_weights(scores, mode, temperature)


def _cosine(left: Tensor, right: Tensor, eps: float) -> float | None:
    left_norm = float(left.norm().item())
    right_norm = float(right.norm().item())
    if left_norm < eps or right_norm < eps:
        return None
    return float(torch.dot(left, right).item() / (left_norm * right_norm))


def _step_agreement(left: Tensor, right: Tensor, eps: float) -> tuple[float | None, float | None]:
    """Mean cosine and opposing fraction over steps where both sides move."""
    if left.shape != right.shape or left.shape[-1] != 3:
        raise ValueError(f"step agreement expects matching (time, 3) tensors, got {tuple(left.shape)} and {tuple(right.shape)}")
    left_norm = left.norm(dim=-1)
    right_norm = right.norm(dim=-1)
    valid = (left_norm >= eps) & (right_norm >= eps)
    if int(valid.sum().item()) == 0:
        return None, None
    cosine = (left * right).sum(dim=-1) / (left_norm * right_norm).clamp_min(1e-8)
    used = cosine[valid]
    opposing = float((used < 0).to(dtype=torch.float32).mean().item())
    return float(used.mean().item()), opposing


def _weighted_variance(prefix: Tensor, weights: Tensor) -> float:
    """``mean_k sum_i w_i ||a_i,k - bar_k||^2``."""
    bar = (weights[:, None, None] * prefix).sum(dim=0)
    residual = (prefix - bar.unsqueeze(0)).square().sum(dim=-1)
    return float((weights[:, None] * residual).sum(dim=0).mean().item())


def _commands(chunks: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    return unnormalize_commands(chunks[..., :4], mean, std)


def blend_candidates(
    chunks: Tensor,
    scores: Tensor,
    *,
    mode: str,
    temperature: float,
    prefix_steps: int,
    mean: Tensor,
    std: Tensor,
    gripper_mode: str = "both",
    threshold: float = 0.5,
    stationary_eps: float = 1e-3,
    reference: str = "top1",
    intent_steps: Tensor | None = None,
    subwindow: int = 5,
) -> dict:
    """Blend ``(n, time, dim)`` normalized chunks. Index 0 is the top cosine.

    Consensus rejects other chunks whose net prefix displacement disagrees
    with the top chunk, then renormalizes the surviving softmax weights. A
    stationary chunk is not given a cosine and is not treated as compatible.
    The top chunk itself stays as the fallback when nothing else agrees.
    Intent uses the VLA prefix instead of that top chunk and drops every
    incompatible candidate, including the top one. If none remain, the caller
    executes the unsteered chunk.
    """
    if gripper_mode not in GRIPPER_MODES:
        raise ValueError(f"gripper mode must be one of {GRIPPER_MODES}, got {gripper_mode!r}")
    if reference not in REFERENCES:
        raise ValueError(f"reference must be one of {REFERENCES}, got {reference!r}")
    if chunks.ndim != 3 or chunks.shape[0] < 1:
        raise ValueError(f"chunks must be (n, time, dim), got {tuple(chunks.shape)}")
    scores = _as_vector(scores)
    if scores.shape[0] != chunks.shape[0]:
        raise ValueError(f"{scores.shape[0]} scores for {chunks.shape[0]} chunks")
    prefix = int(prefix_steps)
    if prefix < 1 or prefix > chunks.shape[1]:
        raise ValueError(f"prefix_steps must be in 1..{chunks.shape[1]}, got {prefix_steps}")
    if stationary_eps <= 0:
        raise ValueError(f"stationary epsilon must be positive, got {stationary_eps}")
    commands = _commands(chunks, mean, std)
    prefix_cmd = commands[:, :prefix]
    displacement = prefix_cmd[..., :3].sum(dim=1)
    intent = None
    intent_xyz = None
    if reference == "intent":
        if intent_steps is None:
            raise ValueError("intent reference needs the estimated prefix")
        intent = intent_steps.detach().float().cpu()
        if intent.ndim == 1:
            intent_xyz = intent.reshape(3)
            intent_steps_xyz = None
        else:
            if intent.shape[-1] != 3:
                raise ValueError(f"intent steps must end in 3, got {tuple(intent.shape)}")
            intent_xyz = intent.reshape(-1, 3).sum(dim=0)
            intent_steps_xyz = intent.reshape(-1, 3)
            if intent_steps_xyz.shape[0] != prefix:
                raise ValueError(f"intent prefix {intent_steps_xyz.shape[0]} != {prefix}")
    else:
        intent_steps_xyz = None
    reference_vector = displacement[0] if reference == "top1" else intent_xyz
    assert reference_vector is not None
    reference_stationary = float(reference_vector.norm().item()) < float(stationary_eps)
    cosines: list[float | None] = []
    stationary: list[bool] = []
    keep = torch.zeros(chunks.shape[0], dtype=torch.bool)
    for index in range(chunks.shape[0]):
        vector = displacement[index]
        stationary.append(float(vector.norm().item()) < float(stationary_eps))
        if reference == "top1" and index == 0:
            cosines.append(None if stationary[0] else 1.0)
            keep[index] = True
            continue
        if reference_stationary or stationary[-1]:
            cosines.append(None)
            continue
        cosines.append(_cosine(vector, reference_vector, stationary_eps))
        if cosines[-1] is not None and cosines[-1] >= float(threshold):
            keep[index] = True
    filter_weights = mode == "consensus" or reference == "intent"
    weights = base_weights(scores, "softmax" if mode == "consensus" else mode, temperature)
    if filter_weights:
        weights = weights * keep.to(dtype=weights.dtype)
        total = float(weights.sum().item())
        use_memory = total > 0.0
        if use_memory:
            weights = weights / weights.sum()
        else:
            weights = torch.zeros_like(weights)
    else:
        use_memory = True
        keep = torch.ones(chunks.shape[0], dtype=torch.bool)
    fallback_top1 = bool(filter_weights and reference == "top1" and int(keep.sum().item()) == 1 and bool(keep[0].item()))
    prior = chunks[0].detach().float().clone()
    if use_memory:
        mixed = aggregate_chunks(chunks[..., :4].float(), weights)
        if gripper_mode == "both":
            prior[..., :4] = mixed
        else:
            prior[..., :3] = mixed[..., :3]
            prior[..., 3] = chunks[0, :, 3]
        # Padded dimensions stay on the top-ranked chunk.
    uniform = torch.full_like(weights, 1.0 / weights.numel())
    xyz = prefix_cmd[..., :3]
    grip = prefix_cmd[..., 3:4]
    reference_steps = xyz[0] if reference == "top1" else intent_steps_xyz
    step_cosine: list[float | None] = []
    step_opposing: list[float | None] = []
    sub_cosines: list[float | None] = []
    sub_opposing: list[float | None] = []
    for index in range(chunks.shape[0]):
        if reference_steps is None or reference_steps.shape[0] != xyz.shape[1]:
            step_cosine.append(None)
            step_opposing.append(None)
            sub_cosines.append(None)
            sub_opposing.append(None)
            continue
        mean_cosine, opposing = _step_agreement(xyz[index], reference_steps, stationary_eps)
        step_cosine.append(mean_cosine)
        step_opposing.append(opposing)
        left = torch.zeros(1, prefix, 4)
        right = torch.zeros(1, prefix, 4)
        left[0, :, :3] = reference_steps
        right[0, :, :3] = xyz[index]
        cosine, agree = subwindow_direction(left, right, window=subwindow, eps=stationary_eps)
        if bool(cosine[0].isnan().item()):
            sub_cosines.append(None)
            sub_opposing.append(None)
        else:
            sub_cosines.append(float(cosine[0].item()))
            sub_opposing.append(None if bool(agree[0].isnan().item()) else float(1.0 - float(agree[0].item())))
    pairwise = _pairwise(prefix_cmd, displacement, stationary_eps)
    variance_xyz = _weighted_variance(xyz, weights) if use_memory else None
    variance_gripper = _weighted_variance(grip, weights) if use_memory else None
    raw_xyz = _weighted_variance(xyz, uniform)
    raw_gripper = _weighted_variance(grip, uniform)
    weight_list = [float(value) for value in weights.tolist()]
    energy = float(sum(value * value for value in weight_list))
    return {
        "prior": None if not use_memory else prior,
        "weights": weights,
        "keep": [bool(value) for value in keep.tolist()],
        "use_memory": bool(use_memory),
        "cosines": cosines,
        "stationary": stationary,
        "reference_stationary": bool(reference_stationary),
        "fallback_top1": bool(fallback_top1),
        "variance_xyz": variance_xyz,
        "variance_gripper": variance_gripper,
        "retrieved_variance_xyz": raw_xyz,
        "retrieved_variance_gripper": raw_gripper,
        "effective_n": 0.0 if energy <= 0.0 else float(1.0 / energy),
        "rejected_fraction": float(1.0 - (sum(keep.tolist()) / len(keep))),
        "subwindow_cosine": sub_cosines,
        "subwindow_opposing_fraction": sub_opposing,
        "step_cosine": step_cosine,
        "step_opposing_fraction": step_opposing,
        "pairwise": pairwise,
        "displacements": displacement.tolist(),
        "gripper_mode": gripper_mode,
        "command_space": "unnormalized_env",
    }


def _pairwise(prefix_cmd: Tensor, displacement: Tensor, eps: float) -> dict:
    distances = []
    gripper = []
    directions = []
    for left in range(prefix_cmd.shape[0]):
        for right in range(left + 1, prefix_cmd.shape[0]):
            delta = prefix_cmd[left, :, :3] - prefix_cmd[right, :, :3]
            distances.append(float(delta.norm(dim=-1).mean().item()))
            gripper.append(float((prefix_cmd[left, :, 3] - prefix_cmd[right, :, 3]).abs().mean().item()))
            directions.append(_cosine(displacement[left], displacement[right], eps))
    finite = [value for value in directions if value is not None]
    return {
        "action_distance": distances,
        "gripper_distance": gripper,
        "direction_cosine": directions,
        "mean_action_distance": None if not distances else float(sum(distances) / len(distances)),
        "min_direction_cosine": None if not finite else float(min(finite)),
        "mean_direction_cosine": None if not finite else float(sum(finite) / len(finite)),
    }


class BlendedRetriever(CosineRetriever):
    """Cross-task retriever that returns one blended chunk and records the candidates."""

    def __init__(
        self,
        embeddings: Tensor,
        action_chunks: Tensor,
        *,
        top_k: int = 1,
        mode: str = "top1",
        temperature: float = 0.05,
        prefix_steps: int = 10,
        gripper_mode: str = "both",
        consensus_threshold: float = 0.5,
        one_per_episode: bool = False,
        action_mean: Tensor | None = None,
        action_std: Tensor | None = None,
        stationary_eps: float = 1e-3,
        **kwargs,
    ) -> None:
        if mode not in BLEND_MODES:
            raise ValueError(f"blend mode must be one of {BLEND_MODES}, got {mode!r}")
        if action_mean is None or action_std is None:
            raise ValueError("blended retrieval needs the action mean and std")
        parent_mode = "top1" if mode == "top1" else ("uniform" if mode == "uniform" else "softmax")
        parent_k = 1 if parent_mode == "top1" else int(top_k)
        super().__init__(
            embeddings,
            action_chunks,
            top_k=parent_k,
            mode=parent_mode,
            temperature=temperature,
            **kwargs,
        )
        self.blend_mode = mode
        self.requested_k = int(top_k)
        self.prefix_steps = int(prefix_steps)
        self.gripper_mode = gripper_mode
        self.consensus_threshold = float(consensus_threshold)
        self.one_per_episode = bool(one_per_episode)
        self.action_mean = action_mean.detach().float().cpu()
        self.action_std = action_std.detach().float().cpu()
        self.stationary_eps = float(stationary_eps)
        self._selected_index: Tensor | None = None
        self._selected_scores: Tensor | None = None
        self._top1_cosine: float | None = None

    def retrieve(self, embedding: Tensor) -> Tensor:
        indices, scores = self._select(embedding)
        result = self._blend(indices, scores, reference="top1", intent_steps=None)
        if result["prior"] is None:
            raise RuntimeError("top-1 reference blending always keeps the top chunk")
        return result["prior"]

    def apply_intent(self, intent_steps: Tensor) -> tuple[Tensor | None, bool]:
        """Re-blend against the VLA prefix estimated at the first denoising step."""
        if self._selected_index is None or self._selected_scores is None:
            raise RuntimeError("apply_intent requires retrieve() on this observation first")
        result = self._blend(
            self._selected_index,
            self._selected_scores,
            reference="intent",
            intent_steps=intent_steps,
        )
        return result["prior"], bool(result["use_memory"])

    def _select(self, embedding: Tensor) -> tuple[Tensor, Tensor]:
        pool = self.requested_k
        if self.one_per_episode:
            pool = min(int(self.embeddings.shape[0]), max(self.requested_k * 50, 100))
        indices, scores = self.rank(embedding, pool)
        if self.one_per_episode:
            if self.episode_ids is None:
                raise RuntimeError("one candidate per episode requires episode ids")
            picked = distinct_episode_order(indices.tolist(), self.episode_ids, self.requested_k)
            score_of = {int(index): float(score) for index, score in zip(indices.tolist(), scores.tolist(), strict=True)}
            indices = torch.tensor(picked, dtype=torch.long)
            scores = torch.tensor([score_of[index] for index in picked], dtype=torch.float32)
        else:
            indices = indices[: self.requested_k]
            scores = scores[: self.requested_k]
        self._top1_cosine = float(scores[0].item())
        return indices, scores

    def _blend(self, indices: Tensor, scores: Tensor, *, reference: str, intent_steps: Tensor | None) -> dict:
        self._selected_index = indices.detach().cpu().long()
        self._selected_scores = scores.detach().float().cpu()
        chunks = self.action_chunks[self._selected_index]
        result = blend_candidates(
            chunks,
            self._selected_scores,
            mode=self.blend_mode if reference == "top1" else self.blend_mode,
            temperature=self.temperature,
            prefix_steps=self.prefix_steps,
            mean=self.action_mean,
            std=self.action_std,
            gripper_mode=self.gripper_mode,
            threshold=self.consensus_threshold,
            stationary_eps=self.stationary_eps,
            reference=reference,
            intent_steps=intent_steps,
        )
        prior = result["prior"] if result["prior"] is not None else chunks[0]
        self.last_embedding = self.embeddings[int(self._selected_index[0].item())]
        self._remember(self._selected_index, self._selected_scores, result["weights"], prior.detach().cpu())
        diagnostics = self.last_diagnostics
        assert diagnostics is not None
        for key, value in result.items():
            if key in {"prior", "weights"}:
                continue
            diagnostics[key] = value
        diagnostics["weights"] = [float(value) for value in result["weights"].tolist()]
        diagnostics["top1_cosine"] = self._top1_cosine
        diagnostics["blend_mode"] = self.blend_mode
        diagnostics["reference"] = reference
        self._add_identity_stats(diagnostics)
        return result

    def _add_identity_stats(self, diagnostics: dict) -> None:
        indices = [int(value) for value in self._selected_index.tolist()] if self._selected_index is not None else []
        episodes = None if self.episode_ids is None else [self.episode_ids[index] for index in indices]
        tasks = None if self.task_ids is None else [self.task_ids[index] for index in indices]
        times = None if self.timesteps is None else [self.timesteps[index] for index in indices]
        diagnostics["n_distinct_tasks"] = None if tasks is None else len(set(tasks))
        separations = []
        if episodes is not None and times is not None:
            for left in range(len(indices)):
                for right in range(left + 1, len(indices)):
                    if episodes[left] == episodes[right]:
                        separations.append(abs(int(times[left]) - int(times[right])))
        diagnostics["temporal_separation"] = separations
        diagnostics["mean_temporal_separation"] = None if not separations else float(sum(separations) / len(separations))
