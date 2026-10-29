"""Oracle flow steering for a frozen SmolVLA policy.

This is the proposal's inference step without a compressor. A recorded
demonstration supplies the action prior A_c directly. SmolVLA still denoises
with its own vector field, mixed with the field that flows toward A_c:

    x_t = t * noise + (1 - t) * A
    v_c(x_t, t) = (x_t - A_c) / t
    v = (1 - gamma(t)) * v_base + gamma(t) * v_c
    gamma(t) = beta * s_flow(t)

t = 1 is noise and t = 0 is the clean action, matching SmolVLA. ``square``
uses s_flow(t) = t^2, which falls off faster than ``early``. ``early`` uses
s_flow(t) = t. ``sqrt`` uses s_flow(t) = sqrt(t), which stays stronger than
``early`` through the later denoising steps. ``constant`` uses s_flow(t) = 1.
With beta = 1 that schedule lands on A_c, which is an open-loop replay of the
demo through the same sampler.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

DenoiseFn = Callable[[Tensor, Tensor], Tensor]

SCHEDULES = ("square", "early", "sqrt", "constant")


def steering_strength(time: Tensor, schedule: str) -> Tensor:
    """Return s_flow(t) with the same shape as ``time``."""
    if schedule == "square":
        return time.square()
    if schedule == "early":
        return time
    if schedule == "sqrt":
        return time.clamp(min=0).sqrt()
    if schedule == "constant":
        return torch.ones_like(time)
    raise ValueError(f"schedule must be one of {SCHEDULES}, got {schedule!r}")


def guided_velocity(
    v_base: Tensor,
    x_t: Tensor,
    prior: Tensor,
    time: Tensor,
    *,
    beta: float,
    schedule: str,
) -> Tensor:
    """Mix the policy velocity with the field pointing at ``prior``.

    ``time`` has shape (batch,). ``x_t``, ``v_base``, and ``prior`` share
    (batch, chunk, action_dim).
    """
    if beta < 0:
        raise ValueError(f"beta must be >= 0, got {beta}")
    if time.ndim != 1 or time.shape[0] != x_t.shape[0]:
        raise ValueError(f"time must have shape ({x_t.shape[0]},), got {tuple(time.shape)}")
    safe_time = time.clamp_min(1e-5)
    v_prior = (x_t - prior) / safe_time[:, None, None]
    gamma = (beta * steering_strength(time, schedule)).clamp(0, 1)
    gamma = gamma[:, None, None]
    return (1.0 - gamma) * v_base + gamma * v_prior


def integrate_noise_at_one(
    denoise_fn: DenoiseFn,
    noise: Tensor,
    prior: Tensor,
    num_steps: int,
    *,
    beta: float,
    schedule: str,
) -> Tensor:
    """Euler integration from t = 1 to t = 0 with the guided velocity.

    The grid matches LeRobot's ``euler_integrate`` for ``NOISE_AT_ONE``:
    ``dt = -1/num_steps`` and the velocity is evaluated at
    ``t = 1 + step * dt``. With ``beta == 1`` and ``schedule == "constant"``
    the last step lands on ``prior`` for any denoiser.
    """
    if num_steps < 1:
        raise ValueError(f"num_steps must be positive, got {num_steps}")
    if prior.shape != noise.shape:
        raise ValueError(f"prior shape {tuple(prior.shape)} != noise shape {tuple(noise.shape)}")
    bsize = noise.shape[0]
    device = noise.device
    dt = -1.0 / num_steps
    x_t = noise
    for step in range(num_steps):
        time = torch.full((bsize,), 1.0 + step * dt, dtype=torch.float32, device=device)
        v_base = denoise_fn(x_t, time)
        v_guided = guided_velocity(v_base, x_t, prior, time, beta=beta, schedule=schedule)
        x_t = x_t + dt * v_guided
    return x_t


def action_chunk(actions: Tensor, start: int, chunk_size: int) -> Tensor:
    """Slice a (T, dim) demo, repeating the last action past the end."""
    if actions.ndim != 2:
        raise ValueError(f"actions must have shape (T, dim), got {tuple(actions.shape)}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    length = actions.shape[0]
    if length < 1:
        raise ValueError("demo actions are empty")
    start = max(int(start), 0)
    index = torch.arange(chunk_size) + start
    index = index.clamp(max=length - 1)
    return actions[index]


def normalize_env_actions(actions: Tensor, normalizer) -> Tensor:
    """Map environment actions into the policy's normalized action space."""
    if not isinstance(actions, Tensor):
        actions = torch.as_tensor(actions)
    actions = actions.to(dtype=torch.float32)
    return normalizer._normalize_action(actions, inverse=False)


class OracleActionSteerer:
    """Replace SmolVLA sampling with demo-action flow steering.

    The demonstration is indexed by environment step. Each time the policy
    asks for a new chunk, the prior is the demo's next ``chunk_size`` actions
    starting at the step about to be executed. The cursor then advances by
    ``n_action_steps``, which is how many of those actions the policy queue
    will run before asking again.
    """

    def __init__(self, policy, demo_actions: Tensor, *, beta: float, schedule: str) -> None:
        if schedule not in SCHEDULES:
            raise ValueError(f"schedule must be one of {SCHEDULES}, got {schedule!r}")
        self.policy = policy
        self.beta = float(beta)
        self.schedule = schedule
        self.demo_actions = self._as_demo(demo_actions)
        self.cursor = 0
        self.n_chunks = 0
        self._installed = False
        self._original_sample = None
        self._original_reset = None

    def set_episode(self, demo_actions: Tensor) -> None:
        self.demo_actions = self._as_demo(demo_actions)
        self.cursor = 0
        self.n_chunks = 0

    def install(self) -> None:
        if self._installed:
            return
        model = self.policy.model
        if model._rtc_enabled():
            raise RuntimeError("oracle steering does not support real-time chunking")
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

    def __enter__(self) -> OracleActionSteerer:
        self.install()
        return self

    def __exit__(self, *exc) -> None:
        self.uninstall()

    def _as_demo(self, demo_actions: Tensor) -> Tensor:
        demo = demo_actions.detach().to(dtype=torch.float32, device="cpu").contiguous()
        if demo.ndim != 2:
            raise ValueError(f"demo actions must have shape (T, dim), got {tuple(demo.shape)}")
        return demo

    def _reset(self) -> None:
        self._original_reset()
        self.cursor = 0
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
        from lerobot.policies.common.vla_utils import make_att_2d_masks

        model = self.policy.model
        bsize = state.shape[0]
        device = state.device
        chunk_size = model.config.chunk_size
        action_dim = model.config.max_action_dim
        if noise is None:
            noise = model.sample_noise((bsize, chunk_size, action_dim), device)
        else:
            noise = noise.to(device=device, dtype=torch.float32)
        prior = action_chunk(self.demo_actions, self.cursor, chunk_size)
        prior = prior.to(device=device, dtype=noise.dtype).unsqueeze(0).expand(bsize, -1, -1)

        prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        _, past_key_values = model.vlm_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=model.config.use_cache,
        )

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
        self.cursor += self.policy.config.n_action_steps
        self.n_chunks += 1
        return actions
