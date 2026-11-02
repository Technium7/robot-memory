"""Steer SmolVLA with action chunks retrieved from a memory of expert demos.

Each plan pools the VLM prefix output, which depends on the observation but not
on the flow noise, and asks a selector for a prior. Selection therefore finishes
before denoising starts, so steering cannot affect the query.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor

from robot_memory.flow_steering import OracleActionSteerer, integrate_noise_at_one
from robot_memory.hidden_states import pool_prefix
from robot_memory.kv_cache import pool_prefix_kv


class ActionMemory:
    """Keys, raw action chunks, and the task each entry came from."""

    def __init__(self, keys: Tensor, chunks: Tensor, tasks: list[str], steps: list[int]) -> None:
        if not len(keys) == len(chunks) == len(tasks) == len(steps):
            raise ValueError("keys, chunks, tasks, and steps must have the same length")
        self.keys = F.normalize(keys.to(dtype=torch.float32), dim=-1)
        self.chunks = chunks
        self.tasks = tasks
        self.steps = steps

    def nearest(self, query: Tensor) -> tuple[int, float]:
        """Return the most cosine-similar entry and its similarity."""
        similarities = self.keys @ F.normalize(query.to(dtype=torch.float32), dim=-1)
        index = int(similarities.argmax())
        return index, float(similarities[index])

    def random_from_task(self, task: str, generator: torch.Generator) -> int:
        """Pick a uniform entry from ``task`` without touching the global RNG."""
        candidates = [index for index, name in enumerate(self.tasks) if name == task]
        if not candidates:
            raise ValueError(f"no memories for task {task!r}")
        return candidates[int(torch.randint(len(candidates), (1,), generator=generator))]


class RetrievalSteerer(OracleActionSteerer):
    """Steer each plan toward the chunk chosen by ``select``.

    ``select`` takes the pooled query with shape (width,) and returns a
    (chunk, action_dim) prior in the policy's normalized action space, plus a
    dict logged for that plan. ``query`` is "prefix" for the VLM prefix output or
    "last_kv" for the final layer of the prefix KV cache.
    """

    def __init__(
        self,
        policy,
        select: Callable[[Tensor], tuple[Tensor, dict]],
        *,
        beta: float,
        schedule: str,
        query: str = "prefix",
    ) -> None:
        if query not in ("prefix", "last_kv"):
            raise ValueError(f"query must be 'prefix' or 'last_kv', got {query!r}")
        super().__init__(policy, torch.zeros(1, 1), beta=beta, schedule=schedule)
        self.select = select
        self.query = query
        self.plans: list[dict] = []

    def _reset(self) -> None:
        super()._reset()
        self.plans = []

    def _sample_actions(self, images, img_masks, lang_tokens, lang_masks, state, noise=None, **kwargs) -> Tensor:
        del kwargs
        from lerobot.policies.common.vla_utils import make_att_2d_masks

        model = self.policy.model
        bsize = state.shape[0]
        if bsize != 1:
            raise ValueError(f"retrieval steering holds one prior per plan, got batch size {bsize}")
        device = state.device
        chunk_size = model.config.chunk_size
        if noise is None:
            noise = model.sample_noise((bsize, chunk_size, model.config.max_action_dim), device)
        else:
            noise = noise.to(device=device, dtype=torch.float32)

        prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        outputs, past_key_values = model.vlm_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=model.config.use_cache,
        )
        if self.query == "prefix":
            pooled = pool_prefix(outputs[0].detach().to(dtype=torch.float32), prefix_att_2d_masks)[0].cpu()
        else:
            pooled = pool_prefix_kv(past_key_values, prefix_pad_masks).features[0, -1].cpu()
        chosen, info = self.select(pooled)
        self.plans.append(info)
        prior = chosen.to(device=device, dtype=noise.dtype).unsqueeze(0)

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
