"""Steer SmolVLA with an action chunk retrieved from a compressed memory bank.

The velocity mix is ``guided_velocity`` / ``integrate_noise_at_one``. The
VLM prefix cache that conditions the action expert is the ordinary prefill.
Last-H and full-H pool that prefill's prefix output, the residual after the
final norm. Last-KV and All-KV pool the prefix KV cache. Neither path crops
the cache or runs a second prefill.

``CosineRetriever`` is shared by Last-H, Last-KV, and All-KV. The default
is the single nearest chunk. ``uniform`` and ``softmax`` replace that chunk
with a weighted aggregate of the same shape.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from torch import Tensor, nn

from robot_memory.compressors import compressor_input
from robot_memory.embedding_geometry import apply_mean_center, mean_center_embeddings
from robot_memory.flow_steering import (
    cosine_gamma_exponent,
    integrate_noise_at_one,
    require_schedule,
    similarity_steering_beta,
)
from robot_memory.residual_memory import integrate_toward_target
from robot_memory.kv_cache import pool_prefix_kv, prefill_prefix

RETRIEVAL_MODES = ("top1", "uniform", "softmax")


def retrieval_result_suffix(top_k: int, mode: str, temperature: float) -> str:
    """File tag such as ``k1_top1`` or ``k5_softmax_t0p05``."""
    if mode not in RETRIEVAL_MODES:
        raise ValueError(f"retrieval mode must be one of {RETRIEVAL_MODES}, got {mode!r}")
    if mode == "top1":
        return f"k{int(top_k)}_top1"
    if mode == "uniform":
        return f"k{int(top_k)}_uniform"
    formatted = f"{float(temperature):.2f}".replace(".", "p")
    return f"k{int(top_k)}_softmax_t{formatted}"


def retrieval_weights(scores: Tensor, mode: str, temperature: float) -> Tensor:
    """Weights over an already selected neighbor set. ``scores`` is ``(K,)``."""
    if scores.ndim != 1 or scores.numel() < 1:
        raise ValueError(f"scores must be a non-empty vector, got {tuple(scores.shape)}")
    if mode == "top1":
        weights = torch.zeros_like(scores, dtype=torch.float32)
        weights[int(scores.argmax().item())] = 1.0
        return weights
    if mode == "uniform":
        return torch.full((scores.numel(),), 1.0 / scores.numel(), dtype=torch.float32)
    if mode == "softmax":
        if temperature <= 0:
            raise ValueError(f"retrieval temperature must be positive, got {temperature}")
        return torch.softmax(scores.float() / float(temperature), dim=0)
    raise ValueError(f"retrieval mode must be one of {RETRIEVAL_MODES}, got {mode!r}")


def aggregate_chunks(chunks: Tensor, weights: Tensor) -> Tensor:
    """Weighted sum of ``(K, time, dim)`` chunks. The result is ``(time, dim)``."""
    if chunks.ndim != 3:
        raise ValueError(f"chunks must be (K, time, dim), got {tuple(chunks.shape)}")
    if weights.ndim != 1 or weights.shape[0] != chunks.shape[0]:
        raise ValueError(f"weights must be ({chunks.shape[0]},), got {tuple(weights.shape)}")
    return (weights.to(dtype=chunks.dtype, device=chunks.device)[:, None, None] * chunks).sum(dim=0)


def action_disagreement(chunks: Tensor, weights: Tensor, aggregate: Tensor | None = None) -> Tensor:
    """``sum_j w_j ||A_j - A_c||_F^2`` for chunks ``(K, time, dim)``."""
    if aggregate is None:
        aggregate = aggregate_chunks(chunks, weights)
    if aggregate.shape != chunks.shape[1:]:
        raise ValueError(f"aggregate shape {tuple(aggregate.shape)} != chunk shape {tuple(chunks.shape[1:])}")
    residual = (chunks - aggregate.unsqueeze(0)).square().sum(dim=(1, 2))
    return (weights.to(dtype=residual.dtype, device=residual.device) * residual).sum()


class CosineRetriever:
    """Cosine retrieval over one memory bank.

    ``mode='top1'`` returns the argmax chunk and is the historical behavior.
    ``uniform`` averages the top ``top_k`` chunks. ``softmax`` weights those
    same chunks by ``exp(score / temperature)``.
    """

    def __init__(
        self,
        embeddings: Tensor,
        action_chunks: Tensor,
        *,
        episode_ids: list[str] | None = None,
        task_ids: list[str] | None = None,
        timesteps: list[int] | None = None,
        allowed_tasks: set[str] | list[str] | None = None,
        top_k: int = 1,
        mode: str = "top1",
        temperature: float = 0.05,
        center: bool = False,
        center_mean: Tensor | None = None,
    ) -> None:
        if embeddings.ndim != 2:
            raise ValueError(f"embeddings must be (n, dim), got {tuple(embeddings.shape)}")
        if action_chunks.shape[0] != embeddings.shape[0]:
            raise ValueError("action chunks and embeddings have different lengths")
        if action_chunks.ndim != 3:
            raise ValueError(f"action chunks must be (n, time, dim), got {tuple(action_chunks.shape)}")
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"retrieval mode must be one of {RETRIEVAL_MODES}, got {mode!r}")
        if int(top_k) < 1:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if mode == "top1" and int(top_k) != 1:
            raise ValueError("top1 retrieval returns one chunk; top_k must be 1")
        if mode == "softmax" and float(temperature) <= 0:
            raise ValueError(f"retrieval temperature must be positive, got {temperature}")
        if episode_ids is not None and len(episode_ids) != embeddings.shape[0]:
            raise ValueError("episode ids and embeddings have different lengths")
        if task_ids is not None and len(task_ids) != embeddings.shape[0]:
            raise ValueError("task ids and embeddings have different lengths")
        if timesteps is not None and len(timesteps) != embeddings.shape[0]:
            raise ValueError("timesteps and embeddings have different lengths")
        self.embeddings = torch.nn.functional.normalize(embeddings.float(), dim=-1)
        self.center_mean: Tensor | None = None
        if center_mean is not None:
            mean = center_mean.detach().float().reshape(-1).cpu()
            if mean.numel() != self.embeddings.shape[-1]:
                raise ValueError(
                    f"center mean has {mean.numel()} dimensions, embeddings have {self.embeddings.shape[-1]}"
                )
            self.center_mean = mean
            self.embeddings = apply_mean_center(self.embeddings, self.center_mean)
        elif center:
            self.embeddings, self.center_mean = mean_center_embeddings(self.embeddings)
        self.action_chunks = action_chunks.float()
        self.episode_ids = None if episode_ids is None else [str(episode_id) for episode_id in episode_ids]
        self.task_ids = None if task_ids is None else [str(task) for task in task_ids]
        self.timesteps = None if timesteps is None else [int(value) for value in timesteps]
        self.allowed_tasks = None if allowed_tasks is None else {str(task) for task in allowed_tasks}
        if self.allowed_tasks is not None and self.task_ids is None:
            raise ValueError("a task filter requires a task id on every memory entry")
        if self.allowed_tasks is not None and not any(task in self.allowed_tasks for task in self.task_ids or []):
            raise ValueError(f"task filter {sorted(self.allowed_tasks)} matches no memory entries")
        self.top_k = int(top_k)
        self.mode = mode
        self.temperature = float(temperature)
        self.last_embedding: Tensor | None = None
        self.last_query: Tensor | None = None
        self.last_diagnostics: dict | None = None
        self.last_selected_chunks: Tensor | None = None
        self.last_selected_embeddings: Tensor | None = None
        self.last_weights: Tensor | None = None

    def retrieve(self, embedding: Tensor) -> Tensor:
        query = torch.nn.functional.normalize(embedding.float().reshape(1, -1), dim=-1)
        if self.center_mean is not None:
            query = apply_mean_center(query, self.center_mean)
        self.last_query = query.detach()
        scores = query @ self.embeddings.to(device=query.device).transpose(0, 1)
        flat_scores = scores.reshape(-1)
        if self.allowed_tasks is not None:
            keep = torch.tensor(
                [task in self.allowed_tasks for task in self.task_ids or []],
                device=flat_scores.device,
            )
            flat_scores = flat_scores.masked_fill(~keep, float("-inf"))
        if self.mode == "top1":
            index = int(flat_scores.argmax(dim=-1).item())
            self.last_embedding = self.embeddings[index]
            prior = self.action_chunks[index]
            chosen_index = torch.tensor([index], dtype=torch.long)
            chosen_scores = flat_scores[index].detach().float().cpu().reshape(1)
            weights = torch.ones(1, dtype=torch.float32)
        else:
            k = min(self.top_k, int(flat_scores.numel()))
            chosen_scores, chosen_index = torch.topk(flat_scores, k=k, largest=True, sorted=True)
            chosen_index = chosen_index.detach().cpu().long()
            chosen_scores = chosen_scores.detach().float().cpu()
            weights = retrieval_weights(chosen_scores, self.mode, self.temperature)
            chunks = self.action_chunks[chosen_index]
            prior = aggregate_chunks(chunks, weights)
            self.last_embedding = self.embeddings[int(chosen_index[0].item())]
        self._remember(chosen_index, chosen_scores, weights, prior)
        return prior

    def _remember(self, indices: Tensor, scores: Tensor, weights: Tensor, prior: Tensor) -> None:
        selected = indices.detach().cpu().long().reshape(-1)
        chunks = self.action_chunks[selected]
        selected_embeddings = self.embeddings[selected]
        disagreement = float(action_disagreement(chunks, weights, prior.detach().cpu()).item())
        episode_ids = None
        n_distinct = None
        if self.episode_ids is not None:
            episode_ids = [self.episode_ids[int(index)] for index in selected.tolist()]
            n_distinct = len(set(episode_ids))
        source_tasks = None
        if self.task_ids is not None:
            source_tasks = [self.task_ids[int(index)] for index in selected.tolist()]
        chosen_times = None
        if self.timesteps is not None:
            chosen_times = [self.timesteps[int(index)] for index in selected.tolist()]
        self.last_selected_chunks = chunks
        self.last_selected_embeddings = selected_embeddings
        self.last_weights = weights.detach().cpu().float()
        self.last_diagnostics = {
            "scores": [float(value) for value in scores.detach().cpu().reshape(-1).tolist()],
            "indices": [int(value) for value in selected.tolist()],
            "episode_ids": episode_ids,
            "source_tasks": source_tasks,
            "timesteps": chosen_times,
            "weights": [float(value) for value in self.last_weights.tolist()],
            "disagreement": disagreement,
            "n_distinct_episodes": n_distinct,
            "mode": self.mode,
            "top_k": int(selected.numel()),
            "temperature": None if self.mode != "softmax" else self.temperature,
        }


class RandomRetriever:
    """Uniform draw over stored action chunks. Uses NumPy so the flow noise is unchanged."""

    def __init__(
        self,
        action_chunks: Tensor,
        rng: np.random.Generator,
        *,
        episode_ids: list[str] | None = None,
        task_ids: list[str] | None = None,
        timesteps: list[int] | None = None,
    ) -> None:
        if action_chunks.shape[0] < 1:
            raise ValueError("random retrieval needs at least one memory entry")
        if episode_ids is not None and len(episode_ids) != action_chunks.shape[0]:
            raise ValueError("episode ids and action chunks have different lengths")
        if task_ids is not None and len(task_ids) != action_chunks.shape[0]:
            raise ValueError("task ids and action chunks have different lengths")
        self.action_chunks = action_chunks.float()
        self.rng = rng
        self.episode_ids = None if episode_ids is None else [str(episode_id) for episode_id in episode_ids]
        self.task_ids = None if task_ids is None else [str(task) for task in task_ids]
        self.timesteps = None if timesteps is None else [int(value) for value in timesteps]
        self.last_diagnostics: dict | None = None

    def retrieve(self, embedding: Tensor) -> Tensor:
        del embedding
        index = int(self.rng.integers(0, self.action_chunks.shape[0]))
        self.last_diagnostics = {
            "scores": [None],
            "indices": [index],
            "episode_ids": None if self.episode_ids is None else [self.episode_ids[index]],
            "source_tasks": None if self.task_ids is None else [self.task_ids[index]],
            "timesteps": None if self.timesteps is None else [self.timesteps[index]],
            "weights": [1.0],
            "disagreement": 0.0,
            "n_distinct_episodes": 1 if self.episode_ids is not None else None,
            "mode": "random",
            "top_k": 1,
            "temperature": None,
        }
        return self.action_chunks[index]


class RetrievedActionSteerer:
    """Drop-in ``sample_actions`` replacement that retrieves a flow prior."""

    def __init__(
        self,
        policy,
        compressor: nn.Module,
        encoder: str,
        retriever,
        *,
        beta: float,
        schedule: str,
        transform: nn.Module | None = None,
        action_mean: Tensor | None = None,
        action_std: Tensor | None = None,
        similarity_beta: bool = False,
        cosine_gamma: bool = False,
        representation: str = "vlm_prefix_output",
        schedule_from_cosine: Callable[[float], float] | None = None,
        steer_steps: int | None = None,
        prior_builder=None,
        dim_mask: Tensor | None = None,
        action_fuse: nn.Module | None = None,
    ) -> None:
        schedule = require_schedule(schedule)
        if encoder not in ("last_kv", "all_kv", "last_h", "full_h"):
            raise ValueError(f"encoder must be last_kv, all_kv, last_h, or full_h, got {encoder!r}")
        if encoder == "full_h" and compressor is not None:
            raise ValueError("full_h retrieval uses the pooled hidden state and no compressor")
        if encoder != "full_h" and compressor is None:
            raise ValueError("a compressor is required unless the encoder is full_h")
        self.policy = policy
        self.compressor = compressor
        if representation not in {"vlm_prefix_output", "last_layer_qkv_attention_output"}:
            raise ValueError(f"unknown hidden representation {representation!r}")
        self.encoder = encoder
        self.representation = representation
        self.retriever = retriever
        self.beta = float(beta)
        self.similarity_beta = bool(similarity_beta)
        self.cosine_gamma = bool(cosine_gamma)
        if self.similarity_beta and self.cosine_gamma:
            raise ValueError("similarity beta and cosine gamma cannot both be used")
        self.schedule_from_cosine = schedule_from_cosine
        if self.schedule_from_cosine is not None and (self.similarity_beta or self.cosine_gamma):
            raise ValueError("a per-retrieval exponent cannot be combined with similarity beta or cosine gamma")
        self.schedule = schedule
        if steer_steps is not None and int(steer_steps) < 1:
            raise ValueError(f"steer_steps must be positive, got {steer_steps}")
        self.steer_steps = None if steer_steps is None else int(steer_steps)
        self.prior_builder = prior_builder
        self.dim_mask = dim_mask
        self.action_fuse = action_fuse
        if action_fuse is not None and encoder not in {"last_h", "full_h"}:
            raise ValueError("action-conditioned retrieval reads the pooled VLM prefix")
        self.transform = transform
        self.action_mean = None if action_mean is None else action_mean.float()
        self.action_std = None if action_std is None else action_std.float()
        if self.transform is not None and (self.action_mean is None or self.action_std is None):
            raise ValueError("applying the action transform requires the action mean and std")
        self.n_chunks = 0
        self.retrieval_log: list[dict] = []
        self._installed = False
        self._original_sample = None
        self._original_reset = None

    def install(self) -> None:
        if self._installed:
            return
        model = self.policy.model
        if model._rtc_enabled():
            raise RuntimeError("retrieved steering does not support real-time chunking")
        device = next(self.policy.parameters()).device
        if self.compressor is not None:
            self.compressor.to(device)
            self.compressor.eval()
            for parameter in self.compressor.parameters():
                parameter.requires_grad_(False)
        if self.action_fuse is not None and self.action_fuse is not self.compressor:
            self.action_fuse.to(device)
            self.action_fuse.eval()
            for parameter in self.action_fuse.parameters():
                parameter.requires_grad_(False)
        if self.transform is not None:
            self.transform.to(device)
            self.transform.eval()
            for parameter in self.transform.parameters():
                parameter.requires_grad_(False)
        self._original_sample = model.sample_actions
        self._original_reset = self.policy.reset
        model.sample_actions = self._sample_actions
        self.policy.reset = self._reset
        self._installed = True

    def uninstall(self) -> None:
        if not self._installed:
            return
        self.policy.model.sample_actions = self._original_sample
        self.policy.reset = self._original_reset
        self._installed = False

    def __enter__(self) -> RetrievedActionSteerer:
        self.install()
        return self

    def __exit__(self, *exc) -> None:
        self.uninstall()

    def _reset(self) -> None:
        self._original_reset()
        self.n_chunks = 0
        # Clear in place. The residual builder keeps this list and reads the
        # index appended during the same rollout.
        self.retrieval_log.clear()

    def _fused_query(
        self,
        pooled_h: Tensor,
        model,
        prefix_pad_masks: Tensor,
        past_key_values,
        noise: Tensor,
    ) -> Tensor:
        """Embed the live prefix and, when the mode asks for it, the first-step action.

        The first-step action is ``x_1 - v(x_1, t=1)`` on the same noise the
        later integration starts from. Scene-only mode skips that denoise.
        """
        fuse = self.action_fuse
        scene = pooled_h.float()
        if scene.ndim != 2 or scene.shape[-1] != fuse.scene_dim:
            raise RuntimeError(
                f"pooled prefix shape {tuple(scene.shape)} does not match scene dim {fuse.scene_dim}"
            )
        actions = None
        if fuse.mode in {"action", "both"}:
            from robot_memory.residual_memory import first_step_clean_action

            time = torch.ones(noise.shape[0], dtype=torch.float32, device=noise.device)
            velocity = model.denoise_step(
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                x_t=noise,
                timestep=time,
            )
            actions = first_step_clean_action(noise, velocity)
        return fuse(None if fuse.mode == "action" else scene, actions)

    def _transform_query(self, raw_query: Tensor) -> Tensor:
        """Use the centered query when retrieval subtracted the training mean."""
        centered = getattr(self.retriever, "last_query", None)
        if getattr(self.retriever, "center_mean", None) is None or centered is None:
            return raw_query
        return centered.to(device=raw_query.device, dtype=raw_query.dtype).reshape(raw_query.shape)

    def _transform_neighbors(self, query: Tensor, device, dtype) -> Tensor:
        """Apply the learned scale and rotation to each neighbor, then recombine."""
        from robot_memory.action_invariant import apply_padded_prior

        weights = self.retriever.last_weights.to(device=device, dtype=dtype)
        transformed = []
        for chunk, memory in zip(
            self.retriever.last_selected_chunks,
            self.retriever.last_selected_embeddings,
            strict=True,
        ):
            scale, theta = self.transform(self._transform_query(query).detach(), memory.to(device=device).detach())
            transformed.append(
                apply_padded_prior(
                    chunk.to(device=device, dtype=dtype),
                    scale.reshape(()),
                    theta.reshape(()),
                    self.action_mean,
                    self.action_std,
                )
            )
        stacked = torch.stack(transformed, dim=0)
        return (weights[:, None, None] * stacked).sum(dim=0)

    def _sample_actions(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state,
        noise=None,
        **kwargs,
    ) -> Tensor:
        del kwargs
        model = self.policy.model
        bsize = state.shape[0]
        device = state.device
        chunk_size = model.config.chunk_size
        action_dim = model.config.max_action_dim
        if noise is None:
            noise = model.sample_noise((bsize, chunk_size, action_dim), device)
        else:
            noise = noise.to(device=device, dtype=torch.float32)

        if self.encoder in {"last_h", "full_h"}:
            from robot_memory.kv_cache import pool_hidden, pooled_prefix_output, prefill_last_attention

            if self.representation == "last_layer_qkv_attention_output":
                past_key_values, prefix_pad_masks, hidden = prefill_last_attention(
                    model, images, img_masks, lang_tokens, lang_masks, state
                )
                pooled_h = pool_hidden(hidden, prefix_pad_masks)
            else:
                past_key_values, prefix_pad_masks, pooled_h = pooled_prefix_output(
                    model, images, img_masks, lang_tokens, lang_masks, state
                )
            if self.action_fuse is not None:
                embedding = self._fused_query(
                    pooled_h, model, prefix_pad_masks, past_key_values, noise
                )
            elif self.encoder == "full_h":
                embedding = torch.nn.functional.normalize(pooled_h.float(), dim=-1)
            else:
                embedding = self.compressor(compressor_input(pooled_h.unsqueeze(1), self.encoder))
        else:
            past_key_values, prefix_pad_masks, _prefix_out = prefill_prefix(
                model, images, img_masks, lang_tokens, lang_masks, state
            )
            pooled = pool_prefix_kv(past_key_values, prefix_pad_masks, expect_smolvla=True)
            embedding = self.compressor(compressor_input(pooled.features, self.encoder))
        prior = self.retriever.retrieve(embedding[0]).to(device=device, dtype=noise.dtype)
        diagnostics = getattr(self.retriever, "last_diagnostics", None)
        beta = self.beta
        cosine = None
        schedule = self.schedule
        if self.schedule_from_cosine is not None:
            if not diagnostics or not diagnostics.get("scores") or diagnostics["scores"][0] is None:
                raise RuntimeError("a per-retrieval exponent needs the retrieved cosine")
            retrieved_cosine = float(diagnostics["scores"][0])
            exponent = float(self.schedule_from_cosine(retrieved_cosine))
            if exponent < 0.0:
                raise RuntimeError(f"per-retrieval exponent must be non-negative, got {exponent}")
            schedule = "constant" if exponent == 0.0 else require_schedule(f"pow:{exponent:.8f}")
            diagnostics = dict(diagnostics)
            diagnostics["gamma_exponent"] = exponent
            diagnostics["retrieval_cosine"] = retrieved_cosine
        elif self.similarity_beta or self.cosine_gamma:
            if not diagnostics or not diagnostics.get("scores"):
                raise RuntimeError("cosine steering needs the retrieved cosine")
            diagnostics = dict(diagnostics)
            if self.similarity_beta:
                beta = similarity_steering_beta(diagnostics["scores"][0])
                diagnostics["steering_beta"] = beta
            else:
                cosine = float(diagnostics["scores"][0])
                diagnostics["gamma_exponent"] = cosine_gamma_exponent(cosine)
        if diagnostics is not None:
            self.retrieval_log.append(diagnostics)
        if self.transform is not None and getattr(self.transform, "predicts_trajectory_correction", False):
            from robot_memory.trajectory_correction import (
                apply_padded_trajectory_correction,
                prepare_correction_embeddings,
                valid_action_length,
            )

            query = self._transform_query(embedding[0]).detach()
            memory = self.retriever.last_embedding.detach().to(device=query.device, dtype=query.dtype)
            query, memory = prepare_correction_embeddings(
                query,
                memory,
                getattr(self.retriever, "center_mean", None),
                already_centered=True,
            )
            translation, theta, gate = self.transform(query, memory)
            original = prior
            prior, info = apply_padded_trajectory_correction(
                prior,
                translation.reshape(3),
                theta.reshape(()),
                self.action_mean,
                self.action_std,
                valid_length=valid_action_length(prior),
                action_scale=float(getattr(self.transform, "action_scale", 0.01)),
                translation_limit=self.transform.translation_limit,
                rotation_limit=float(self.transform.rotation_limit),
            )
            if info["fallback"]:
                prior = original
            if diagnostics is not None:
                diagnostics = dict(diagnostics)
                diagnostics["trajectory_correction"] = info
                diagnostics["trajectory_gate"] = float(gate.detach().cpu())
                self.retrieval_log[-1] = diagnostics
            prior = prior.to(dtype=noise.dtype)
        elif self.transform is not None:
            from robot_memory.action_invariant import apply_padded_prior
            from robot_memory.command_correction import apply_padded_command_correction

            selected = getattr(self.retriever, "last_weights", None)
            if selected is not None and int(selected.shape[0]) > 1 and not getattr(self.transform, "predicts_command_correction", False):
                prior = self._transform_neighbors(embedding[0], device, noise.dtype)
            else:
                memory = self.retriever.last_embedding.to(device=device)
                predicted = self.transform(self._transform_query(embedding[0]).detach(), memory.detach())
                if getattr(self.transform, "predicts_command_correction", False):
                    correction, theta, scale = predicted
                    prior = apply_padded_command_correction(
                        prior,
                        correction.reshape(3),
                        theta.reshape(()),
                        scale.reshape(()),
                        self.action_mean,
                        self.action_std,
                    )
                    if diagnostics is not None:
                        diagnostics = dict(diagnostics)
                        diagnostics["command_correction"] = [float(value) for value in correction.detach().cpu().reshape(-1).tolist()]
                        diagnostics["command_theta"] = float(theta.detach().cpu())
                        diagnostics["command_scale"] = float(scale.detach().cpu())
                        self.retrieval_log[-1] = diagnostics
                else:
                    scale, theta = predicted
                    prior = apply_padded_prior(prior, scale.reshape(()), theta.reshape(()), self.action_mean, self.action_std)
                prior = prior.to(dtype=noise.dtype)
        if prior.ndim != 2 or prior.shape[-1] != noise.shape[-1]:
            raise ValueError(f"retrieved prior shape {tuple(prior.shape)} != noise chunk {tuple(noise.shape[1:])}")
        if self.steer_steps is not None and prior.shape[0] < self.steer_steps:
            raise ValueError(
                f"retrieved prior has {prior.shape[0]} steps, shorter than steer_steps {self.steer_steps}"
            )

        def denoise_fn(x_t: Tensor, time_tensor: Tensor) -> Tensor:
            return model.denoise_step(
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                x_t=x_t,
                timestep=time_tensor,
            )

        if self.prior_builder is not None:
            retrieved_prior = prior

            def target(x_t: Tensor, v_base: Tensor, retrieved: Tensor = retrieved_prior) -> Tensor:
                return self.prior_builder(retrieved, x_t, v_base)

            actions = integrate_toward_target(
                denoise_fn,
                noise,
                target,
                model.config.num_steps,
                beta=beta,
                schedule=schedule,
                steer_steps=self.steer_steps,
                dim_mask=self.dim_mask,
            )
        else:
            if self.steer_steps is None and prior.shape[0] != noise.shape[1]:
                raise ValueError(f"retrieved prior shape {tuple(prior.shape)} != noise chunk {tuple(noise.shape[1:])}")
            if self.steer_steps is not None:
                prior = prior[: self.steer_steps]
            prior = prior.unsqueeze(0).expand(bsize, -1, -1)
            actions = integrate_noise_at_one(
                denoise_fn,
                noise,
                prior,
                model.config.num_steps,
                beta=beta,
                schedule=schedule,
                cosine=cosine,
                steer_steps=self.steer_steps,
                dim_mask=self.dim_mask,
            )
        self.n_chunks += 1
        return actions
