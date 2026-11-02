"""Steer SmolVLA with an action chunk retrieved from a compressed memory bank.

The velocity mix is ``guided_velocity`` / ``integrate_noise_at_one``. The
VLM prefix cache that conditions the action expert is the ordinary prefill.
Pooling that cache for retrieval does not crop it and does not run a second
prefill.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn

from robot_memory.compressors import compressor_input
from robot_memory.flow_steering import SCHEDULES, integrate_noise_at_one
from robot_memory.kv_cache import pool_prefix_kv, prefill_prefix


class CosineRetriever:
    """Nearest memory entry by cosine similarity of 64-D embeddings."""

    def __init__(self, embeddings: Tensor, action_chunks: Tensor) -> None:
        if embeddings.ndim != 2:
            raise ValueError(f"embeddings must be (n, dim), got {tuple(embeddings.shape)}")
        if action_chunks.shape[0] != embeddings.shape[0]:
            raise ValueError("action chunks and embeddings have different lengths")
        self.embeddings = torch.nn.functional.normalize(embeddings.float(), dim=-1)
        self.action_chunks = action_chunks.float()

    def retrieve(self, embedding: Tensor) -> Tensor:
        query = torch.nn.functional.normalize(embedding.float().reshape(1, -1), dim=-1)
        scores = query @ self.embeddings.to(device=query.device).transpose(0, 1)
        index = int(scores.argmax(dim=-1).item())
        self.last_embedding = self.embeddings[index]
        return self.action_chunks[index]


class RandomRetriever:
    """Uniform draw over stored action chunks. Uses NumPy so the flow noise is unchanged."""

    def __init__(self, action_chunks: Tensor, rng: np.random.Generator) -> None:
        if action_chunks.shape[0] < 1:
            raise ValueError("random retrieval needs at least one memory entry")
        self.action_chunks = action_chunks.float()
        self.rng = rng

    def retrieve(self, embedding: Tensor) -> Tensor:
        del embedding
        index = int(self.rng.integers(0, self.action_chunks.shape[0]))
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
    ) -> None:
        if schedule not in SCHEDULES:
            raise ValueError(f"schedule must be one of {SCHEDULES}, got {schedule!r}")
        if encoder not in ("last_kv", "all_kv", "last_h"):
            raise ValueError(f"encoder must be last_kv, all_kv, or last_h, got {encoder!r}")
        self.policy = policy
        self.compressor = compressor
        self.encoder = encoder
        self.retriever = retriever
        self.beta = float(beta)
        self.schedule = schedule
        self.transform = transform
        self.action_mean = None if action_mean is None else action_mean.float()
        self.action_std = None if action_std is None else action_std.float()
        if self.transform is not None and (self.action_mean is None or self.action_std is None):
            raise ValueError("applying the action transform requires the action mean and std")
        self.n_chunks = 0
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
        self.compressor.to(device)
        self.compressor.eval()
        for parameter in self.compressor.parameters():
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

        if self.encoder == "last_h":
            from robot_memory.kv_cache import pool_hidden, prefill_last_attention

            past_key_values, prefix_pad_masks, hidden = prefill_last_attention(
                model, images, img_masks, lang_tokens, lang_masks, state
            )
            pooled_h = pool_hidden(hidden, prefix_pad_masks).unsqueeze(1)
            embedding = self.compressor(compressor_input(pooled_h, self.encoder))
        else:
            past_key_values, prefix_pad_masks = prefill_prefix(
                model, images, img_masks, lang_tokens, lang_masks, state
            )
            pooled = pool_prefix_kv(past_key_values, prefix_pad_masks, expect_smolvla=True)
            embedding = self.compressor(compressor_input(pooled.features, self.encoder))
        prior = self.retriever.retrieve(embedding[0]).to(device=device, dtype=noise.dtype)
        if self.transform is not None:
            from robot_memory.action_invariant import apply_padded_prior

            memory = self.retriever.last_embedding.to(device=device)
            scale, theta = self.transform(embedding[0].detach(), memory.detach())
            prior = apply_padded_prior(prior, scale.reshape(()), theta.reshape(()), self.action_mean, self.action_std)
            prior = prior.to(dtype=noise.dtype)
        if prior.shape != noise.shape[1:]:
            raise ValueError(f"retrieved prior shape {tuple(prior.shape)} != noise chunk {tuple(noise.shape[1:])}")
        prior = prior.unsqueeze(0).expand(bsize, -1, -1)

        def denoise_fn(x_t: Tensor, time_tensor: Tensor) -> Tensor:
            return model.denoise_step(
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                x_t=x_t,
                timestep=time_tensor,
            )

        actions = integrate_noise_at_one(
            denoise_fn,
            noise,
            prior,
            model.config.num_steps,
            beta=self.beta,
            schedule=self.schedule,
        )
        self.n_chunks += 1
        return actions
