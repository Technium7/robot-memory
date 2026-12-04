"""Restricted-oracle steering and intention reranking for a frozen SmolVLA.

The expert chunk selects a memory. It is never the action that runs.
The first flow velocity is the one already required at ``t = 1``.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from robot_memory.compressors import compressor_input
from robot_memory.flow_steering import OracleActionSteerer, action_chunk, normalize_env_actions
from robot_memory.heldout import candidate_mask
from robot_memory.intent_retrieval import (
    abstain_from_intention,
    blend_action_chunks,
    combined_retrieval_score,
    consensus_keep_mask,
    constrain_cosine_shortlist,
    direction_candidate_indices,
    finite_softmax_weights,
    intention_horizon_metrics,
    net_command_displacement,
    prefix_signals,
    select_union_member,
    signal_preset,
    union_candidate_records,
)
from robot_memory.kv_cache import pool_hidden
from robot_memory.online_oracle import LiveOracleSteerer
from robot_memory.oracle_retrieval import argmin_dtw, dtw_distances
from robot_memory.residual_memory import first_step_clean_action


def best_union_row(query: Tensor, bank_prefix: Tensor, indices: Tensor) -> tuple[int, float, int]:
    """Index, distance, and position of the closest prefix inside ``indices``."""
    if query.ndim != 2 or bank_prefix.ndim != 3:
        raise ValueError("best_union_row expects query (time, dim) and bank (n, time, dim)")
    if indices.ndim != 1 or indices.numel() < 1:
        raise ValueError("best_union_row needs at least one candidate")
    subset = bank_prefix.index_select(0, indices.long())
    distances = dtw_distances(query.unsqueeze(0), subset).reshape(-1)
    local = int(torch.argmin(distances).item())
    return int(indices[local].item()), float(distances[local].item()), local


def _time_aligned_l2(query: Tensor, bank: Tensor) -> Tensor:
    """Mean squared L2 of ``query`` ``(time, dim)`` against ``bank`` ``(n, time, dim)``."""
    delta = query.float().unsqueeze(0) - bank.float()
    return delta.pow(2).sum(dim=-1).mean(dim=-1)


class RestrictedOracleSteerer(LiveOracleSteerer):
    """Steer toward the best expert-action match inside the compressor's top M.

    ``candidate_m`` is the cosine shortlist. The distance inside that
    shortlist is DTW or time-aligned squared L2 on the steered prefix.
    The task exponent is whatever schedule the caller passed. Cosine does
    not change it.
    """

    def __init__(
        self,
        policy,
        env,
        bank_chunks: Tensor,
        task_ids: list[str],
        query_task: str,
        normalizer,
        retriever,
        compressor: nn.Module,
        *,
        beta: float,
        schedule: str,
        candidate_m: int,
        steer_steps: int | None = None,
        encoder: str = "last_h",
        distance: str = "dtw",
        memory_scale: float = 1.0,
        mask_type: str = "hard",
        intervention_every: int = 1,
        record_plans: bool = False,
        dim_mask: Tensor | None = None,
    ) -> None:
        super().__init__(
            policy,
            env,
            bank_chunks,
            task_ids,
            query_task,
            normalizer,
            beta=beta,
            schedule=schedule,
            steer_steps=steer_steps,
            distance_block=4096,
            mask_type=mask_type,
            intervention_every=intervention_every,
            record_plans=record_plans,
            dim_mask=dim_mask,
        )
        if int(candidate_m) < 1:
            raise ValueError(f"candidate_m must be positive, got {candidate_m}")
        if distance not in {"dtw", "l2"}:
            raise ValueError(f"distance must be dtw or l2, got {distance!r}")
        if encoder not in {"last_h", "last_kv", "all_kv"}:
            raise ValueError(f"encoder must be a trained compressor, got {encoder!r}")
        if memory_scale < 0.0 or memory_scale > 1.0:
            raise ValueError(f"memory_scale must be in [0, 1], got {memory_scale}")
        self.memory_scale = float(memory_scale)
        self.retriever = retriever
        self.compressor = compressor
        self.candidate_m = int(candidate_m)
        self.encoder = encoder
        self.distance = distance

    def install(self) -> None:
        super().install()
        device = next(self.policy.parameters()).device
        self.compressor.to(device)
        self.compressor.eval()
        for parameter in self.compressor.parameters():
            parameter.requires_grad_(False)

    def _query_embedding(self) -> Tensor:
        tokens = getattr(self, "_prefix_tokens", None)
        mask = getattr(self, "_prefix_pad_masks", None)
        if tokens is None or mask is None:
            raise RuntimeError("restricted oracle retrieval ran before the VLM prefix")
        pooled = pool_hidden(tokens, mask)
        embedding = self.compressor(compressor_input(pooled.unsqueeze(1), self.encoder))
        return embedding[0]

    def _prior_chunk(self, chunk_size: int) -> Tensor:
        horizon = chunk_size if self.steer_steps is None else min(int(self.steer_steps), int(chunk_size))
        embedding = self._query_embedding()
        indices, cosines = self.retriever.rank(embedding, self.candidate_m)
        commands = self._expert_commands(horizon)
        normalized = normalize_env_actions(torch.as_tensor(commands), self.normalizer)
        query = normalized[:, :4].to(dtype=torch.float32)
        if query.shape[0] < horizon:
            query = action_chunk(query, 0, horizon)
        device = embedding.device
        subset = self.bank.index_select(0, indices.cpu())[:, :horizon, :4].to(device)
        if self.distance == "dtw":
            allowed = torch.ones(subset.shape[0], dtype=torch.bool, device=device)
            local, distance = argmin_dtw(query.to(device), subset, allowed, block=max(subset.shape[0], 1))
            distances = dtw_distances(query.to(device).unsqueeze(0), subset).reshape(-1)
        else:
            distances = _time_aligned_l2(query.to(device), subset)
            local = int(torch.argmin(distances).item())
            distance = float(distances[local].item())
        top1_distance = float(distances[0].item())
        index = int(indices[local].item())
        chosen_cosine = float(cosines[local].item())
        self.retrieval_log.append(
            {
                "scores": [float(value) for value in cosines.tolist()],
                "indices": [int(value) for value in indices.tolist()],
                "source_tasks": [self.task_ids[int(value)] for value in indices.tolist()],
                "weights": [1.0 if int(value) == index else 0.0 for value in indices.tolist()],
                "disagreement": 0.0,
                "n_distinct_episodes": len({self.task_ids[int(value)] for value in indices.tolist()}),
                "mode": f"oracle_top{self.candidate_m}_{self.distance}",
                "top_k": int(indices.numel()),
                "temperature": None,
                "dtw": float(distance),
                "dtw_top1": top1_distance,
                "selected_rank": int(local) + 1,
                "candidate_m": self.candidate_m,
                "top1_cosine": float(cosines[0].item()),
                "selected_cosine": chosen_cosine,
                "expert_complete": None
                if self.last_expert_info is None
                else bool(self.last_expert_info.get("complete")),
                "horizon": horizon,
                "memory_scale": self.memory_scale,
                "selected_index": index,
            }
        )
        source = getattr(self, "prior_bank", None)
        return (self.bank if source is None else source)[index]


class DualPathOracleSteerer(RestrictedOracleSteerer):
    """Expert selects inside the union of a visual shortlist and an intention search.

    The action path ranks the whole eligible bank by the one-shot intention's
    five-step XYZ displacement. The expert chunk only chooses among those
    candidates. It is not executed. The first flow velocity is the deployed
    ``t = 1`` evaluation and is not repeated.
    """

    def __init__(
        self,
        *args,
        action_mean: Tensor,
        action_std: Tensor,
        visual_m: int,
        action_m: int,
        selector: str = "oracle",
        **kwargs,
    ) -> None:
        kwargs.pop("candidate_m", None)
        super().__init__(*args, candidate_m=max(int(visual_m), 1), **kwargs)
        if int(visual_m) < 0 or int(action_m) < 0:
            raise ValueError(f"candidate counts must be non-negative, got {visual_m}, {action_m}")
        if int(visual_m) + int(action_m) < 1:
            raise ValueError("the dual path needs at least one visual or action candidate")
        if selector not in {"oracle", "direction", "l2"}:
            raise ValueError(f"selector must be oracle, direction, or l2, got {selector!r}")
        self.selector = selector
        self.visual_m = int(visual_m)
        self.action_m = int(action_m)
        self.command_mean = action_mean.detach().float().cpu()
        self.command_std = action_std.detach().float().cpu()
        self._memory_displacement = net_command_displacement(
            self.bank[:, :5, :4].detach().float().cpu(),
            self.command_mean,
            self.command_std,
            horizon=5,
        )
        self._allowed = torch.tensor(
            candidate_mask(self.task_ids, self.query_task, same_task=False),
            dtype=torch.bool,
        )
        self.on_first_velocity = self._select_from_intention
        self._visual_index = torch.zeros(0, dtype=torch.long)
        self._visual_score = torch.zeros(0)

    def _prior_chunk(self, chunk_size: int) -> Tensor:
        width = int(self.policy.model.config.max_action_dim)
        if self.visual_m > 0:
            embedding = self._query_embedding()
            indices, scores = self.retriever.rank(embedding, self.visual_m)
            self._visual_index = indices.detach().cpu().long()
            self._visual_score = scores.detach().float().cpu()
        else:
            self._visual_index = torch.zeros(0, dtype=torch.long)
            self._visual_score = torch.zeros(0)
        return torch.zeros(chunk_size, width)

    def _select_from_intention(self, x_t: Tensor, v_base: Tensor, prior: Tensor, mask: Tensor | None):
        estimate = first_step_clean_action(x_t, v_base)[0].detach().float().cpu()
        displacement = net_command_displacement(estimate[:, :4], self.command_mean, self.command_std, horizon=5)
        if self.action_m > 0:
            action = direction_candidate_indices(
                displacement,
                self._memory_displacement,
                self._allowed,
                self.action_m,
            )
            action_index = action["index"]
            action_score = action["score"]
            action_mode = str(action["mode"])
        else:
            action_index = torch.zeros(0, dtype=torch.long)
            action_score = torch.zeros(0)
            action_mode = "skipped"
        merged = union_candidate_records(
            [
                ("visual", self._visual_index, self._visual_score),
                ("action", action_index, action_score),
            ]
        )
        if not merged["index"]:
            self.retrieval_log.append({"mode": "dual_path_empty", "expert_complete": False, "selector": self.selector})
            return prior, mask
        horizon = 5 if self.steer_steps is None else min(5, int(self.steer_steps))
        indices = torch.tensor(merged["index"], dtype=torch.long)
        distance = None
        if self.selector == "oracle":
            commands = preserve_global_rng(lambda: self._expert_commands(horizon))
            normalized = normalize_env_actions(torch.as_tensor(commands), self.normalizer)
            query = normalized[:, :4].to(dtype=torch.float32)
            if query.shape[0] < horizon:
                query = action_chunk(query, 0, horizon)
            index, distance, local = best_union_row(query, self.bank[:, :horizon, :4].float(), indices)
        else:
            signals = prefix_signals(
                estimate[:, :4],
                self.bank.index_select(0, indices)[:, :horizon, :4].float(),
                self.command_mean,
                self.command_std,
                horizon=horizon,
            )
            local = select_union_member(signals, self.selector)
            index = int(indices[local].item())
        chosen = self.bank[index].to(device=prior.device, dtype=prior.dtype)
        if chosen.ndim == 2:
            chosen = chosen.unsqueeze(0).expand(prior.shape[0], -1, -1).clone()
        if chosen.shape != prior.shape:
            fitted = torch.zeros_like(prior)
            time = min(chosen.shape[-2], prior.shape[-2])
            dim = min(chosen.shape[-1], prior.shape[-1])
            fitted[..., :time, :dim] = chosen[..., :time, :dim]
            chosen = fitted
        visual_set = set(self._visual_index.tolist())
        action_set = set(action_index.tolist())
        union = visual_set | action_set
        self.retrieval_log.append(
            {
                "mode": "dual_path_" + self.selector,
                "action_mode": action_mode,
                "visual_m": self.visual_m,
                "action_m": self.action_m,
                "unique": len(union),
                "overlap": (len(visual_set & action_set) / len(union)) if union else None,
                "selected_index": index,
                "selected_source": merged["source"][local],
                "source_tasks": [self.task_ids[index]],
                "dtw": distance,
                "expert_complete": (
                    None
                    if self.selector != "oracle" or self.last_expert_info is None
                    else bool(self.last_expert_info.get("complete"))
                ),
                "memory_scale": self.memory_scale,
                "horizon": horizon,
            }
        )
        return chosen, mask


class IntentionReranker:
    """Rerank a cosine shortlist with the one-shot action intention.

    ``retrieve`` returns the cosine top-1 so the integrator has a prior.
    ``rerank_clean_action`` replaces it from the first velocity.
    """

    def __init__(
        self,
        retriever,
        *,
        signal: str,
        stats: dict[str, dict],
        mean: Tensor,
        std: Tensor,
        horizon: int = 5,
        candidate_m: int = 20,
        blend: str = "top1",
        temperature: float = 1.0,
        abstain: bool = False,
        direction_min: float = 0.0,
        displacement_max: float | None = None,
        consensus_threshold: float = 0.0,
        lambdas: dict[str, float] | None = None,
        score_chunks: Tensor | None = None,
        prior_chunks: Tensor | None = None,
        clip_intention: bool = False,
        similarity_delta: float | None = None,
        similarity_cap: int = 50,
        n_eligible: int | None = None,
    ) -> None:
        preset = signal_preset(signal)
        if blend not in {"top1", "uniform", "softmax"}:
            raise ValueError(f"blend must be top1, uniform, or softmax, got {blend!r}")
        if horizon < 1 or candidate_m < 1:
            raise ValueError("horizon and candidate_m must be positive")
        self.retriever = retriever
        self.signal = signal
        self.use_cosine = bool(preset["use_cosine"])
        self.lambdas = dict(preset["lambdas"] if lambdas is None else lambdas)
        self.stats = stats
        self.mean = mean.detach().float().cpu()
        self.std = std.detach().float().cpu()
        self.horizon = int(horizon)
        self.candidate_m = int(candidate_m)
        self.blend = blend
        self.temperature = float(temperature)
        self.abstain = bool(abstain)
        self.direction_min = float(direction_min)
        self.displacement_max = None if displacement_max is None else float(displacement_max)
        self.consensus_threshold = float(consensus_threshold)
        self.score_chunks = None if score_chunks is None else score_chunks.detach().float().cpu()
        self.prior_chunks = None if prior_chunks is None else prior_chunks.detach().float().cpu()
        self.clip_intention = bool(clip_intention)
        if self.clip_intention and self.score_chunks is None:
            raise ValueError("clipped intention reranking needs clipped candidate chunks")
        if similarity_delta is not None and float(similarity_delta) < 0.0:
            raise ValueError(f"similarity delta must be non-negative, got {similarity_delta}")
        self.similarity_delta = None if similarity_delta is None else float(similarity_delta)
        self.similarity_cap = int(similarity_cap)
        self.n_eligible = None if n_eligible is None else int(n_eligible)
        self.last_diagnostics: dict | None = None
        self.last_selected_chunks: Tensor | None = None
        self.last_weights: Tensor | None = None
        self.last_embedding: Tensor | None = None
        self._indices: Tensor | None = None
        self._cosine: Tensor | None = None
        self._chunks: Tensor | None = None
        self._prefix_ranks: Tensor | None = None
        self._uncapped_shortlist = 0

    def retrieve(self, embedding: Tensor) -> Tensor:
        indices, cosine = self.retriever.rank(embedding, self.candidate_m)
        prefix_ranks = torch.arange(1, int(indices.numel()) + 1)
        uncapped = int(indices.numel())
        if self.similarity_delta is not None:
            indices, cosine, prefix_ranks, uncapped = constrain_cosine_shortlist(
                indices,
                cosine,
                self.similarity_delta,
                self.similarity_cap,
            )
        self._indices = indices
        self._cosine = cosine
        self._prefix_ranks = prefix_ranks
        self._uncapped_shortlist = int(uncapped)
        score_bank = self.retriever.action_chunks if self.score_chunks is None else self.score_chunks
        prior_bank = score_bank if self.prior_chunks is None else self.prior_chunks
        self._chunks = score_bank.index_select(0, indices)
        self._prior_rows = prior_bank.index_select(0, indices)
        self.last_embedding = self.retriever.embeddings[int(indices[0].item())]
        self.last_selected_chunks = self._prior_rows[:1]
        self.last_weights = torch.ones(1)
        self.last_diagnostics = self._base_diagnostics()
        return self._prior_rows[0]

    def rerank_clean_action(self, estimate: Tensor) -> Tensor | None:
        if self._chunks is None or self._cosine is None or self._indices is None:
            raise RuntimeError("reranking ran before cosine retrieval")
        estimate = estimate.detach().float().cpu()
        if self.clip_intention:
            from robot_memory.action_clip import clipped_normalized_actions

            estimate = clipped_normalized_actions(estimate, self.mean, self.std)
        signals = prefix_signals(
            estimate,
            self._chunks,
            self.mean,
            self.std,
            horizon=min(self.horizon, int(estimate.shape[0]), int(self._chunks.shape[1])),
        )
        scores = combined_retrieval_score(
            self._cosine,
            signals,
            self.stats,
            self.lambdas,
            use_cosine=self.use_cosine,
        )
        if not self.use_cosine and float(self.lambdas.get("direction", 0.0)) > 0.0 and float(self.lambdas.get("l2", 0.0)) == 0.0:
            scores = scores.masked_fill(~signals["direction_valid"], float("-inf"))
        finite = torch.isfinite(scores)
        if not bool(finite.any()):
            self._finish(None, scores, signals, abstained=True)
            return None
        order = torch.argsort(scores, descending=True)
        anchor = int(order[0].item())
        direction_to_anchor, anchor_valid = self._direction_to_anchor(signals, anchor)
        keep = consensus_keep_mask(
            direction_to_anchor,
            anchor_valid,
            threshold=self.consensus_threshold,
            anchor=anchor,
        )
        if self.blend == "top1":
            keep = torch.zeros_like(keep)
            keep[anchor] = True
        kept_index = torch.nonzero(keep, as_tuple=False).flatten()
        kept_scores = scores[kept_index]
        if self.blend == "uniform":
            weights = torch.full((kept_index.numel(),), 1.0 / kept_index.numel())
        elif self.blend == "top1":
            weights = torch.ones(1)
            kept_index = kept_index[:1]
        else:
            weights = finite_softmax_weights(kept_scores, self.temperature)
        best_direction = signals["direction"][anchor]
        direction_value = None if not bool(signals["direction_valid"][anchor].item()) else float(best_direction.item())
        abstained = False
        if self.abstain and abstain_from_intention(
            direction_value,
            float(signals["displacement"][anchor].item()),
            direction_min=self.direction_min,
            displacement_max=self.displacement_max,
            query_stationary=bool(signals["query_stationary"][anchor].item()),
            memory_stationary=bool(signals["memory_stationary"][anchor].item()),
        ):
            abstained = True
            prior = None
        else:
            prior = blend_action_chunks(self._prior_rows.index_select(0, kept_index), weights)
        self._finish(prior, scores, signals, abstained=abstained, kept=keep, weights=weights, anchor=anchor)
        return prior

    def _record_selected(self, diagnostics: dict, signals: dict[str, Tensor], anchor: int) -> None:
        """Store the chosen memory's identity and five-step compatibility."""
        valid = bool(signals["direction_valid"][anchor].item())
        direction = signals["direction"][anchor]
        diagnostics["selected_direction_valid"] = valid
        diagnostics["selected_direction"] = None if not valid else float(direction.item())
        diagnostics["selected_displacement"] = float(signals["displacement"][anchor].item())
        diagnostics["selected_magnitude"] = float(signals["memory_magnitude"][anchor].item())
        gripper = float(signals["memory_gripper"][anchor].item())
        diagnostics["selected_gripper"] = float(self.mean[3]) + float(self.std[3]) * gripper
        diagnostics["selected_cosine"] = float(self._cosine[anchor].item())
        top = diagnostics.get("top1_cosine")
        if top is not None:
            diagnostics["cosine_gap"] = float(top) - float(diagnostics["selected_cosine"])
        if self._prefix_ranks is not None:
            diagnostics["selected_prefix_rank"] = int(self._prefix_ranks[anchor].item())
        diagnostics["rerank_horizon"] = int(self.horizon)
        source = diagnostics.get("source_tasks")
        episodes = diagnostics.get("episode_ids")
        times = diagnostics.get("timesteps")
        if source is not None:
            diagnostics["selected_source_task"] = source[anchor]
        if episodes is not None:
            diagnostics["selected_episode_id"] = episodes[anchor]
        if times is not None:
            diagnostics["selected_timestep"] = times[anchor]

    def _direction_to_anchor(self, signals: dict[str, Tensor], anchor: int) -> tuple[Tensor, Tensor]:
        """Direction of every candidate against the anchor, in command space."""
        anchor_chunk = self._chunks[anchor : anchor + 1]
        paired = prefix_signals(
            self._chunks[anchor],
            self._chunks,
            self.mean,
            self.std,
            horizon=min(self.horizon, int(self._chunks.shape[1])),
        )
        del anchor_chunk
        return paired["direction"], paired["direction_valid"]

    def _base_diagnostics(self) -> dict:
        indices = self._indices
        assert indices is not None and self._cosine is not None
        task_ids = getattr(self.retriever, "task_ids", None)
        episode_ids = getattr(self.retriever, "episode_ids", None)
        timesteps = getattr(self.retriever, "timesteps", None)
        return {
            "scores": [float(value) for value in self._cosine.tolist()],
            "indices": [int(value) for value in indices.tolist()],
            "source_tasks": None if task_ids is None else [task_ids[int(value)] for value in indices.tolist()],
            "episode_ids": None if episode_ids is None else [episode_ids[int(value)] for value in indices.tolist()],
            "timesteps": None
            if not timesteps
            else [int(timesteps[int(value)]) for value in indices.tolist()],
            "weights": [1.0] + [0.0] * (int(indices.numel()) - 1),
            "disagreement": 0.0,
            "n_distinct_episodes": None
            if episode_ids is None
            else len({episode_ids[int(value)] for value in indices.tolist()}),
            "mode": self.signal,
            "top_k": int(indices.numel()),
            "temperature": None if self.blend != "softmax" else self.temperature,
            "top1_cosine": float(self._cosine[0].item()),
            "signal": self.signal,
            "candidate_m": self.candidate_m,
            "abstain": False,
            "intent_kept": True,
            "shortlist_size": int(indices.numel()),
            "shortlist_size_uncapped": int(self._uncapped_shortlist),
            "n_eligible": self.n_eligible,
            "shortlist_fraction": None
            if not self.n_eligible
            else int(indices.numel()) / int(self.n_eligible),
            "similarity_delta": self.similarity_delta,
        }

    def _finish(self, prior, scores, signals, *, abstained: bool, kept=None, weights=None, anchor: int | None = None) -> None:
        diagnostics = self._base_diagnostics()
        diagnostics["rerank_scores"] = [
            None if value != value or abs(value) == float("inf") else float(value) for value in scores.tolist()
        ]
        diagnostics["abstain"] = bool(abstained)
        diagnostics["intent_kept"] = not abstained
        if anchor is not None:
            diagnostics["selected_rank"] = int(anchor) + 1
            diagnostics["selected_index"] = int(self._indices[anchor].item())
            if self._prefix_ranks is not None:
                diagnostics["selected_prefix_rank"] = int(self._prefix_ranks[anchor].item())
            self._record_selected(diagnostics, signals, anchor)
        if self._chunks is not None and int(self._chunks.shape[0]) >= 1:
            from robot_memory.retrieved_steering import action_disagreement

            count = int(self._chunks.shape[0])
            spread = torch.full((count,), 1.0 / count)
            diagnostics["disagreement"] = float(action_disagreement(self._chunks.detach().float().cpu(), spread).item())
        if self._indices is not None:
            aligned = [0.0] * int(self._indices.numel())
            if weights is not None and not abstained and kept is not None:
                positions = [index for index, flag in enumerate(kept.tolist()) if flag]
                if len(positions) != len(weights):
                    raise RuntimeError(
                        f"blend weights ({len(weights)}) do not match kept candidates ({len(positions)})"
                    )
                for position, weight in zip(positions, weights.tolist(), strict=True):
                    aligned[position] = float(weight)
            diagnostics["weights"] = aligned
        if kept is not None:
            diagnostics["keep"] = [bool(value) for value in kept.tolist()]
        diagnostics["direction"] = [
            None if not bool(valid.item()) else float(value.item())
            for value, valid in zip(signals["direction"], signals["direction_valid"], strict=True)
        ]
        self.last_diagnostics = diagnostics
        if prior is None:
            self.last_selected_chunks = None
            self.last_weights = None
        else:
            self.last_selected_chunks = prior.unsqueeze(0)
            self.last_weights = torch.ones(1) if weights is None else weights.detach().float().cpu()


class IntentionProbeSteerer(OracleActionSteerer):
    """Unsteered rollout that records the one-shot intention against the live expert.

    ``memory_scale`` is 0, so the executed field is the base velocity and the
    first velocity evaluation is the one the integrator already performs.
    """

    def __init__(
        self,
        policy,
        env,
        query_task: str,
        normalizer,
        mean: Tensor,
        std: Tensor,
        *,
        horizons: tuple[int, ...] = (1, 5, 10, 16, 25),
        full_denoise_replans: int = 0,
        noise_samples: int = 1,
        expert=None,
    ) -> None:
        width = int(policy.model.config.max_action_dim)
        super().__init__(
            policy,
            torch.zeros(1, width),
            beta=1.0,
            schedule="early",
            steer_steps=1,
            memory_scale=0.0,
            record_plans=True,
        )
        self.env = env
        self.query_task = str(query_task)
        self.normalizer = normalizer
        self.mean = mean.detach().float().cpu()
        self.std = std.detach().float().cpu()
        self.horizons = tuple(int(value) for value in horizons)
        self.full_denoise_replans = int(full_denoise_replans)
        self.noise_samples = int(noise_samples)
        self.expert = expert
        self.retrieval_log: list[dict] = []
        self.on_first_velocity = self._record
        self.after_integrate = self._compare_full
        self._expert_actions: Tensor | None = None
        self._estimate: Tensor | None = None
        self._full_reference: Tensor | None = None
        self._denoise_calls = 0

    def _reset(self) -> None:
        super()._reset()
        self.retrieval_log = []
        self._expert_actions = None
        self._full_reference = None

    def _expert_prefix(self, n_steps: int) -> Tensor | None:
        from robot_memory.online_oracle import expert_action_chunk, live_raw_env

        if self.expert is None:
            from lerobot.envs.metaworld import TASK_POLICY_MAPPING

            self.expert = TASK_POLICY_MAPPING[self.query_task]()
        raw = live_raw_env(self.env)

        def _roll():
            return expert_action_chunk(raw, self.expert, n_steps)

        commands, info = preserve_global_rng(_roll)
        if commands.shape[0] < 1 or not info.get("complete", False):
            self._expert_info = info
            return None
        self._expert_info = info
        normalized = normalize_env_actions(torch.as_tensor(commands), self.normalizer)
        return normalized[:, :4].float().cpu()

    def _prior_chunk(self, chunk_size: int) -> Tensor:
        width = int(self.policy.model.config.max_action_dim)
        return torch.zeros(chunk_size, width)

    def _fill_horizons(self, row: dict) -> None:
        row["expert_complete"] = self._expert_actions is not None
        if self._expert_actions is None or self._estimate is None:
            return
        metrics = intention_horizon_metrics(self._estimate, self._expert_actions, self.mean, self.std, self.horizons)
        row["horizons"] = {
            key: {
                "per_step_l2": value["per_step_l2"],
                "xyz_per_step_l2": value["xyz_per_step_l2"],
                "xyz_displacement_l2": value["xyz_displacement_l2"],
                "displacement_magnitude_error": value["displacement_magnitude_error"],
                "direction_cosine": value["direction_cosine"],
                "gripper_abs": value["gripper_abs"],
                "direction_valid": value["direction_valid"],
            }
            for key, value in metrics.items()
        }

    def _record(self, x_t: Tensor, v_base: Tensor, prior: Tensor, mask: Tensor | None):
        self._denoise_calls += 1
        estimate = first_step_clean_action(x_t, v_base)[0].detach().float().cpu()
        self._pending = {
            "mode": "intention_probe",
            "memory_scale": 0.0,
            "expert_complete": False,
            "abstain": True,
            "intent_kept": False,
            "scores": [None],
            "weights": [0.0],
            "indices": None,
            "source_tasks": None,
        }
        self._estimate = estimate
        self._probe_noise = x_t.detach()
        return prior, mask

    def _noise_variance(self, denoise_fn, noise: Tensor) -> dict:
        if self._expert_actions is None or self._estimate is None:
            return {}
        directions = []
        magnitudes = []
        base = intention_horizon_metrics(self._estimate, self._expert_actions, self.mean, self.std, (5,))
        directions.append(base["5"]["direction_cosine"])
        magnitudes.append(base["5"]["displacement_magnitude_error"])
        generator = torch.Generator(device=noise.device)
        generator.manual_seed(0)
        for offset in range(self.noise_samples - 1):
            generator.manual_seed(10_000 + offset)
            sample = torch.randn(noise.shape, device=noise.device, dtype=noise.dtype, generator=generator)
            time = torch.ones(sample.shape[0], dtype=torch.float32, device=sample.device)
            velocity = denoise_fn(sample, time)
            self._denoise_calls += 1
            estimate = first_step_clean_action(sample, velocity)[0].detach().float().cpu()
            metrics = intention_horizon_metrics(estimate, self._expert_actions, self.mean, self.std, (5,))
            directions.append(metrics["5"]["direction_cosine"])
            magnitudes.append(metrics["5"]["displacement_magnitude_error"])

        def _std(values: list) -> float | None:
            finite = [float(value) for value in values if value is not None]
            if len(finite) < 2:
                return None
            return float(torch.tensor(finite).std(unbiased=False).item())

        return {"direction_std_h5": _std(directions), "magnitude_std_h5": _std(magnitudes)}

    def _compare_full(self, denoise_fn, noise: Tensor, actions: Tensor) -> None:
        del actions
        self._denoise_fn = denoise_fn
        row = getattr(self, "_pending", None)
        if row is None:
            return
        # The executed chunk is already complete. Measure the expert only after that,
        # so the scripted rollout cannot change this action.
        self._expert_actions = preserve_global_rng(lambda: self._expert_prefix(max(self.horizons)))
        self._fill_horizons(row)
        if self.noise_samples > 1 and self.n_chunks == 0:
            row["noise_variance"] = preserve_global_rng(lambda: self._noise_variance(denoise_fn, noise))
        if self.full_denoise_replans > 0 and self.n_chunks < self.full_denoise_replans and self._expert_actions is not None:
            from lerobot.policies.common.flow_matching import FlowConvention, euler_integrate

            reference = preserve_global_rng(
                lambda: euler_integrate(
                    denoise_fn,
                    noise,
                    self.policy.model.config.num_steps,
                    convention=FlowConvention.NOISE_AT_ONE,
                )
            )
            self._denoise_calls += int(self.policy.model.config.num_steps)
            metrics = intention_horizon_metrics(
                reference[0].detach().float().cpu(),
                self._expert_actions,
                self.mean,
                self.std,
                self.horizons,
            )
            row["full_denoise"] = {
                key: {
                    "per_step_l2": value["per_step_l2"],
                    "direction_cosine": value["direction_cosine"],
                    "xyz_displacement_l2": value["xyz_displacement_l2"],
                    "displacement_magnitude_error": value["displacement_magnitude_error"],
                }
                for key, value in metrics.items()
            }
        self.retrieval_log.append(row)
        self._pending = None


def preserve_global_rng(fn):
    """Run ``fn`` and put NumPy and torch RNG back, including CUDA."""
    import numpy as np

    cpu_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    numpy_state = np.random.get_state()
    try:
        return fn()
    finally:
        torch.random.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
        np.random.set_state(numpy_state)


def count_velocity_evaluations(num_steps: int, *, extra_full_passes: int = 0, extra_first_steps: int = 0) -> int:
    """Deployed steering stays at ``num_steps``. Diagnostics add the extras."""
    if min(num_steps, extra_full_passes, extra_first_steps) < 0:
        raise ValueError("evaluation counts must be non-negative")
    return int(num_steps) + int(extra_full_passes) * int(num_steps) + int(extra_first_steps)
