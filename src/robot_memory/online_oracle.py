"""Privileged online retrieval from the live simulator state.

The expert chunk starts at the current state. It is used only to choose a
stored memory. The live environment is restored before the steered chunk runs.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch
from torch import Tensor

from robot_memory.flow_steering import OracleActionSteerer, action_chunk, normalize_env_actions
from robot_memory.geometric_alignment import align_normalized_chunk
from robot_memory.heldout import candidate_mask
from robot_memory.oracle_retrieval import argmin_dtw
from robot_memory.residual_memory import first_step_clean_action
from robot_memory.sim_state import expert_action_chunk, live_raw_env

ExpertChunkFn = Callable[[Any, Any, int], tuple[np.ndarray, dict[str, Any]]]


class LiveOracleSteerer(OracleActionSteerer):
    """Steer toward the memory closest to the expert chunk at the current state."""

    def __init__(
        self,
        policy,
        env,
        bank_chunks: Tensor,
        task_ids: list[str],
        query_task: str,
        normalizer,
        *,
        beta: float,
        schedule: str,
        steer_steps: int | None = None,
        same_task: bool = False,
        expert=None,
        expert_chunk_fn: ExpertChunkFn | None = None,
        distance_block: int = 4096,
        align_mode: str = "none",
        action_mean: Tensor | None = None,
        action_std: Tensor | None = None,
        dim_mask: Tensor | None = None,
        mask_type: str = "hard",
        intervention_every: int = 1,
        record_plans: bool = False,
        memory_scale: float = 1.0,
        prior_chunks: Tensor | None = None,
        expert_representation: str = "raw",
        distance: str = "dtw",
    ) -> None:
        width = int(bank_chunks.shape[-1])
        super().__init__(
            policy,
            torch.zeros(1, width),
            beta=beta,
            schedule=schedule,
            steer_steps=steer_steps,
            dim_mask=dim_mask,
            mask_type=mask_type,
            intervention_every=intervention_every,
            record_plans=record_plans,
            memory_scale=memory_scale,
        )
        if align_mode not in {"none", "scale", "rotation", "both"}:
            raise ValueError(f"align_mode must be none, scale, rotation, or both, got {align_mode!r}")
        if align_mode != "none" and (action_mean is None or action_std is None):
            raise ValueError("geometric alignment needs the action mean and std")
        self.align_mode = align_mode
        self.action_mean = None if action_mean is None else action_mean.detach().float().cpu()
        self.action_std = None if action_std is None else action_std.detach().float().cpu()
        if bank_chunks.ndim != 3 or bank_chunks.shape[0] < 1:
            raise ValueError(f"bank chunks must be (n, time, dim), got {tuple(bank_chunks.shape)}")
        if len(task_ids) != bank_chunks.shape[0]:
            raise ValueError("task ids and bank chunks have different lengths")
        self.env = env
        self.bank = bank_chunks.detach().to(dtype=torch.float32, device="cpu").contiguous()
        if expert_representation not in {"raw", "clipped"}:
            raise ValueError(f"expert representation must be raw or clipped, got {expert_representation!r}")
        if distance not in {"dtw", "l2"}:
            raise ValueError(f"oracle distance must be dtw or l2, got {distance!r}")
        self.expert_representation = expert_representation
        self.distance = distance
        if prior_chunks is None:
            self.prior_bank = self.bank
        else:
            if prior_chunks.shape[0] != self.bank.shape[0] or prior_chunks.shape[-1] != self.bank.shape[-1]:
                raise ValueError("the steering prior bank must have one row per distance-bank memory")
            self.prior_bank = prior_chunks.detach().to(dtype=torch.float32, device="cpu").contiguous()
        self.task_ids = [str(task) for task in task_ids]
        self.query_task = str(query_task)
        self.normalizer = normalizer
        self.same_task = bool(same_task)
        self.expert = expert
        self.expert_chunk_fn = expert_chunk_fn or expert_action_chunk
        self.distance_block = int(distance_block)
        self.retrieval_log: list[dict] = []
        self.last_expert_info: dict[str, Any] | None = None
        self._xyz_cache: Tensor | None = None
        self._xyz_device: str | None = None
        # Same-task search excludes a synthetic episode id so the mask helper
        # can require one. Online queries are not rows of the bank.
        self._query_episode = "__live_query__"

    def set_episode(self, demo_actions: Tensor | None = None) -> None:
        if demo_actions is None:
            demo_actions = torch.zeros(1, self.bank.shape[-1])
        super().set_episode(demo_actions)
        self.retrieval_log = []
        self.last_expert_info = None

    def _reset(self) -> None:
        super()._reset()
        self.retrieval_log = []
        self.last_expert_info = None

    def _expert_commands(self, n_steps: int) -> np.ndarray:
        if self.expert is None and self.expert_chunk_fn is expert_action_chunk:
            from lerobot.envs.metaworld import TASK_POLICY_MAPPING

            self.expert = TASK_POLICY_MAPPING[self.query_task]()
        raw = live_raw_env(self.env)
        if self.expert_representation == "clipped":
            commands, info = expert_action_chunk(raw, self.expert, n_steps, representation="clipped")
        else:
            commands, info = self.expert_chunk_fn(raw, self.expert, n_steps)
        self.last_expert_info = info
        if commands.shape[0] < 1:
            raise RuntimeError(f"online expert chunk failed: {info.get('error')}")
        return commands

    def _prior_chunk(self, chunk_size: int) -> Tensor:
        horizon = chunk_size if self.steer_steps is None else min(int(self.steer_steps), int(chunk_size))
        commands = self._expert_commands(horizon)
        normalized = normalize_env_actions(torch.as_tensor(commands), self.normalizer)
        if normalized.shape[-1] < 4:
            raise RuntimeError(f"normalized expert chunk has shape {tuple(normalized.shape)}")
        query = normalized[:, :4].to(dtype=torch.float32)
        if query.shape[0] < horizon:
            query = action_chunk(query, 0, horizon)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if self._xyz_cache is None or self._xyz_device != device:
            self._xyz_cache = self.bank[:, :, :4].to(device)
            self._xyz_device = device
        bank = self._xyz_cache[:, :horizon]
        allowed_list = candidate_mask(
            self.task_ids,
            self.query_task,
            same_task=self.same_task,
            episode_ids=["__bank__"] * len(self.task_ids) if self.same_task else None,
            query_episode=self._query_episode if self.same_task else None,
        )
        allowed = torch.tensor(allowed_list, dtype=torch.bool, device=device)
        if self.distance == "dtw":
            index, distance = argmin_dtw(
                query.to(device),
                bank,
                allowed,
                block=self.distance_block,
            )
        else:
            scores = (bank - query.to(device).unsqueeze(0)).pow(2).sum(dim=-1).mean(dim=-1)
            scores = scores.masked_fill(~allowed, float("inf"))
            index = int(torch.argmin(scores).item())
            distance = float(scores[index].item())
        self.retrieval_log.append(
            {
                "scores": [float(-distance)],
                "indices": [index],
                "episode_ids": None,
                "source_tasks": [self.task_ids[index]],
                "weights": [1.0],
                "disagreement": 0.0,
                "n_distinct_episodes": 1,
                "mode": "oracle_same_task" if self.same_task else "oracle_cross_task",
                "top_k": 1,
                "temperature": None,
                "dtw": float(distance),
                "expert_complete": None if self.last_expert_info is None else bool(self.last_expert_info.get("complete")),
                "horizon": horizon,
                "expert_representation": self.expert_representation,
                "distance_name": self.distance,
            }
        )
        chosen = self.prior_bank[index]
        if self.align_mode == "none":
            return chosen
        prefix = min(horizon, chosen.shape[0], query.shape[0])
        reference = torch.zeros_like(chosen)
        reference[:prefix, :4] = query[:prefix]
        aligned, info = align_normalized_chunk(
            chosen[:prefix],
            reference[:prefix],
            self.action_mean,
            self.action_std,
            self.align_mode,
        )
        steered = chosen.clone()
        steered[:prefix] = aligned
        self.retrieval_log[-1]["align_rejected"] = bool(info["rejected"])
        self.retrieval_log[-1]["align_scale"] = float(info["scale"])
        self.retrieval_log[-1]["align_angle_deg"] = float(info["angle_deg"])
        self.retrieval_log[-1]["align_clip_fraction"] = float(info["clip_fraction_after"])
        return steered


class ActionDistanceSteerer(OracleActionSteerer):
    """Retrieve by DTW between the first-step VLA action and the memory bank.

    The query is the clean-action estimate from the first unsteered velocity.
    No second denoising pass is run. The evaluated task's own memories are
    excluded.
    """

    def __init__(
        self,
        policy,
        bank_chunks: Tensor,
        task_ids: list[str],
        query_task: str,
        *,
        beta: float,
        schedule: str,
        steer_steps: int | None = None,
        distance_block: int = 4096,
        dim_mask: Tensor | None = None,
    ) -> None:
        width = int(bank_chunks.shape[-1])
        super().__init__(
            policy,
            torch.zeros(1, width),
            beta=beta,
            schedule=schedule,
            steer_steps=steer_steps,
            dim_mask=dim_mask,
        )
        if bank_chunks.ndim != 3 or bank_chunks.shape[0] < 1:
            raise ValueError(f"bank chunks must be (n, time, dim), got {tuple(bank_chunks.shape)}")
        if len(task_ids) != bank_chunks.shape[0]:
            raise ValueError("task ids and bank chunks have different lengths")
        self.bank = bank_chunks.detach().to(dtype=torch.float32, device="cpu").contiguous()
        self.task_ids = [str(task) for task in task_ids]
        self.query_task = str(query_task)
        self.distance_block = int(distance_block)
        self.retrieval_log: list[dict] = []
        self._xyz_cache: Tensor | None = None
        self._xyz_device: str | None = None

    def set_episode(self, demo_actions: Tensor | None = None) -> None:
        if demo_actions is None:
            demo_actions = torch.zeros(1, self.bank.shape[-1])
        super().set_episode(demo_actions)
        self.retrieval_log = []

    def _reset(self) -> None:
        super()._reset()
        self.retrieval_log = []

    def retrieve_chunk(self, estimate: Tensor, chunk_size: int) -> Tensor:
        horizon = chunk_size if self.steer_steps is None else min(int(self.steer_steps), int(chunk_size))
        query = estimate[:horizon, :4].to(dtype=torch.float32)
        if query.shape[0] < horizon:
            query = action_chunk(query, 0, horizon)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if self._xyz_cache is None or self._xyz_device != device:
            self._xyz_cache = self.bank[:, :, :4].to(device)
            self._xyz_device = device
        allowed = torch.tensor(
            [task != self.query_task for task in self.task_ids],
            dtype=torch.bool,
            device=device,
        )
        index, distance = argmin_dtw(
            query.to(device),
            self._xyz_cache[:, :horizon],
            allowed,
            block=self.distance_block,
        )
        self.retrieval_log.append(
            {
                "scores": [float(-distance)],
                "indices": [index],
                "source_tasks": [self.task_ids[index]],
                "dtw": float(distance),
                "horizon": horizon,
                "mode": "action_distance",
            }
        )
        return self.prior_bank[index]

    def build_target_from_velocity(self, noise: Tensor, velocity: Tensor, chunk_size: int) -> Tensor:
        estimate = first_step_clean_action(noise[0], velocity[0])
        return self.retrieve_chunk(estimate, chunk_size)
