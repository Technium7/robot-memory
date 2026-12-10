"""SmolVLA sample_actions hook for RtS-adapted intermediate initialization.

Memory influences generation only through the elite-action start state.
Velocity guidance, intention reranking, and the 25-step steering mask stay off.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import torch
from torch import Tensor

from robot_memory.retrieve_then_steer import (
    HOLDOUT_RTS,
    expected_euler_steps,
    integrate_from_start_time,
    mix_start_state,
    plan_elite_action,
    plan_gated_action,
)


class RetrieveThenSteerAdapter:
    """Replace ``sample_actions`` with PCA-key retrieval and t0 initialization."""

    def __init__(
        self,
        policy,
        keys: np.ndarray,
        actions: np.ndarray,
        *,
        key_transform: Callable[[Tensor], Tensor],
        episode_ids: list[str],
        timesteps: list[int],
        t0: float = HOLDOUT_RTS["t0"],
        num_steps: int = HOLDOUT_RTS["num_steps"],
        config: dict | None = None,
        published_gate: bool = False,
    ) -> None:
        self.policy = policy
        self.keys = np.asarray(keys, dtype=np.float32)
        self.actions = np.asarray(actions, dtype=np.float32)
        self.key_transform = key_transform
        self.episode_ids = [str(value) for value in episode_ids]
        self.timesteps = [int(value) for value in timesteps]
        self.t0 = float(t0)
        self.num_steps = int(num_steps)
        self.published_gate = bool(published_gate)
        self.config = {**HOLDOUT_RTS, **(config or {})}
        self.expected_steps = expected_euler_steps(self.t0, self.num_steps)
        self.n_chunks = 0
        self.n_flow_evals = 0
        self.plan_log: list[dict] = []
        self.query_embeddings: list[Tensor] = []
        self.executed_actions: list[Tensor] = []
        self._installed = False
        self._original_sample = None
        self._original_reset = None

    def install(self) -> None:
        if self._installed:
            return
        model = self.policy.model
        if model._rtc_enabled():
            raise RuntimeError("RtS does not support real-time chunking")
        if int(model.config.num_steps) != self.num_steps:
            raise RuntimeError(f"SmolVLA num_steps is {model.config.num_steps}, expected {self.num_steps}")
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

    def __enter__(self) -> RetrieveThenSteerAdapter:
        self.install()
        return self

    def __exit__(self, *exc) -> None:
        self.uninstall()

    def _reset(self) -> None:
        self._original_reset()
        self.n_chunks = 0
        self.plan_log.clear()
        self.query_embeddings.clear()
        self.executed_actions.clear()

    def _sync(self, device) -> None:
        if torch.cuda.is_available() and str(device).startswith("cuda"):
            torch.cuda.synchronize(device)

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
        from robot_memory.kv_cache import pooled_prefix_output

        model = self.policy.model
        bsize = state.shape[0]
        device = state.device
        chunk_size = model.config.chunk_size
        action_dim = model.config.max_action_dim
        started = time.perf_counter()
        self._sync(device)
        if noise is None:
            noise = model.sample_noise((bsize, chunk_size, action_dim), device)
        else:
            noise = noise.to(device=device, dtype=torch.float32)
        vlm_started = time.perf_counter()
        past_key_values, prefix_pad_masks, pooled_h = pooled_prefix_output(
            model, images, img_masks, lang_tokens, lang_masks, state
        )
        self._sync(device)
        embedding = self.key_transform(pooled_h.float())
        query_tensor = embedding[0].detach().float().cpu().reshape(-1).clone()
        self.query_embeddings.append(query_tensor)
        query = query_tensor.numpy()
        if self.published_gate:
            return self._sample_gated(
                noise,
                past_key_values,
                prefix_pad_masks,
                query,
                started,
                vlm_started,
                device,
            )
        retrieval_started = time.perf_counter()
        prior_np, diagnostics = plan_elite_action(query, self.keys, self.actions, config=self.config)
        self._sync(device)
        retrieval_s = time.perf_counter() - retrieval_started
        dtw_s = retrieval_s
        prior = torch.as_tensor(prior_np, device=device, dtype=noise.dtype)
        if prior.ndim != 2 or prior.shape[0] != noise.shape[1] or prior.shape[-1] != noise.shape[-1]:
            raise ValueError(f"elite prior {tuple(prior.shape)} != noise chunk {tuple(noise.shape[1:])}")
        x_t = mix_start_state(prior.unsqueeze(0), noise, self.t0)
        flow_evals = {"n": 0}

        def denoise_fn(x_state: Tensor, time_tensor: Tensor) -> Tensor:
            flow_evals["n"] += 1
            return model.denoise_step(
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                x_t=x_state,
                timestep=time_tensor,
            )

        flow_started = time.perf_counter()
        actions, steps = integrate_from_start_time(denoise_fn, x_t, self.t0, self.num_steps)
        self._sync(device)
        if steps != self.expected_steps or flow_evals["n"] != self.expected_steps:
            raise RuntimeError(
                f"RtS expected {self.expected_steps} Euler/denoise steps, got steps={steps} denoise={flow_evals['n']}"
            )
        self.n_flow_evals += flow_evals["n"]
        kept = diagnostics["kept_shortlist_index"]
        self.plan_log.append(
            {
                "t0": self.t0,
                "n_euler_steps": steps,
                "n_flow_evals": flow_evals["n"],
                "retrieval_s": retrieval_s,
                "dtw_s": dtw_s,
                "planning_s": time.perf_counter() - started,
                "flow_s": time.perf_counter() - flow_started,
                "vlm_s": retrieval_started - vlm_started,
                "retrieved_ids": [
                    {"episode_id": self.episode_ids[int(index)], "timestep": self.timesteps[int(index)]}
                    for index in diagnostics["shortlist_index"].tolist()
                ],
                "top10_cosine": [float(value) for value in diagnostics["shortlist_similarities"].tolist()],
                "median_dtw": None
                if diagnostics["dtw_scores"] is None
                else [float(value) for value in diagnostics["dtw_scores"].tolist()],
                "retained_ids": [
                    {"episode_id": self.episode_ids[int(index)], "timestep": self.timesteps[int(index)]}
                    for index in kept.tolist()
                ],
                "elite_weights": [float(value) for value in diagnostics["weights"].tolist()],
                "dtw": diagnostics["dtw"],
            }
        )
        self.n_chunks += 1
        self.executed_actions.append(actions.detach().float().cpu().clone())
        return actions

    def _sample_gated(
        self,
        noise: Tensor,
        past_key_values,
        prefix_pad_masks,
        query: np.ndarray,
        started: float,
        vlm_started: float,
        device,
    ) -> Tensor:
        """Threshold, DTW, and adaptive start. A rejection integrates from t=1."""
        model = self.policy.model
        retrieval_started = time.perf_counter()
        prior_np, diagnostics = plan_gated_action(query, self.keys, self.actions, config=self.config)
        self._sync(device)
        retrieval_s = time.perf_counter() - retrieval_started
        rejected = bool(diagnostics["rejected"])
        start_time = 1.0 if rejected else float(diagnostics["t0"])
        if rejected:
            x_t = noise
        else:
            prior = torch.as_tensor(prior_np, device=device, dtype=noise.dtype)
            if prior.ndim != 2 or prior.shape[0] != noise.shape[1] or prior.shape[-1] != noise.shape[-1]:
                raise ValueError(f"elite prior {tuple(prior.shape)} != noise chunk {tuple(noise.shape[1:])}")
            x_t = mix_start_state(prior.unsqueeze(0), noise, start_time)
        expected = expected_euler_steps(start_time, self.num_steps)
        flow_evals = {"n": 0}

        def denoise_fn(x_state: Tensor, time_tensor: Tensor) -> Tensor:
            flow_evals["n"] += 1
            return model.denoise_step(
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                x_t=x_state,
                timestep=time_tensor,
            )

        flow_started = time.perf_counter()
        actions, steps = integrate_from_start_time(denoise_fn, x_t, start_time, self.num_steps)
        self._sync(device)
        if steps != expected or flow_evals["n"] != expected:
            raise RuntimeError(
                f"RtS expected {expected} Euler/denoise steps from t={start_time}, "
                f"got steps={steps} denoise={flow_evals['n']}"
            )
        self.n_flow_evals += flow_evals["n"]
        self.plan_log.append(
            {
                "rejected": rejected,
                "reason": diagnostics["reason"],
                "injected": not rejected,
                "t0": None if diagnostics["t0"] is None else float(diagnostics["t0"]),
                "start_time": start_time,
                "top1_cosine": diagnostics["top1_cosine"],
                "n_euler_steps": steps,
                "n_flow_evals": flow_evals["n"],
                "retrieval_s": retrieval_s,
                "planning_s": time.perf_counter() - started,
                "flow_s": time.perf_counter() - flow_started,
                "vlm_s": retrieval_started - vlm_started,
            }
        )
        self.n_chunks += 1
        self.executed_actions.append(actions.detach().float().cpu().clone())
        return actions
