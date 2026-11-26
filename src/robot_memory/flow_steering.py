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


def require_schedule(schedule: str) -> str:
    """Accept a named schedule or ``pow:<exponent>`` for ``gamma(t) = t^exponent``."""
    if schedule in SCHEDULES:
        return schedule
    if schedule.startswith("pow:"):
        exponent = float(schedule.split(":", 1)[1])
        if exponent <= 0:
            raise ValueError(f"power schedule exponent must be positive, got {exponent}")
        return f"pow:{exponent:g}"
    raise ValueError(f"schedule must be one of {SCHEDULES} or pow:<exponent>, got {schedule!r}")


def steering_strength(time: Tensor, schedule: str) -> Tensor:
    """Return s_flow(t) with the same shape as ``time``."""
    schedule = require_schedule(schedule)
    if schedule == "square":
        return time.square()
    if schedule == "early":
        return time
    if schedule == "sqrt":
        return time.clamp(min=0).sqrt()
    if schedule == "constant":
        return torch.ones_like(time)
    exponent = float(schedule.split(":", 1)[1])
    return time.clamp(min=0).pow(exponent)


def similarity_steering_beta(cosine: float) -> float:
    """Proposal steering strength: ``beta = max(0, cos(z_now, z_r))``."""
    return max(0.0, float(cosine))


def cosine_gamma_exponent(cosine: float) -> float:
    """Exponent in ``gamma(t) = t ** (1 + max(0, cosine))``."""
    return 1.0 + max(0.0, float(cosine))


def guided_velocity(
    v_base: Tensor,
    x_t: Tensor,
    prior: Tensor,
    time: Tensor,
    *,
    beta: float,
    schedule: str,
    cosine: float | None = None,
    mask: Tensor | None = None,
) -> Tensor:
    """Mix the policy velocity with the field pointing at ``prior``.

    ``time`` has shape (batch,). ``x_t``, ``v_base``, and ``prior`` share
    (batch, chunk, action_dim). When ``cosine`` is set, ``gamma(t) = t **
    (1 + max(0, cosine))`` and ``beta`` is not applied. ``mask`` broadcasts
    over the chunk and is multiplied into gamma, so a prefix of ones steers
    only those action steps.
    """
    if beta < 0:
        raise ValueError(f"beta must be >= 0, got {beta}")
    if time.ndim != 1 or time.shape[0] != x_t.shape[0]:
        raise ValueError(f"time must have shape ({x_t.shape[0]},), got {tuple(time.shape)}")
    if prior.shape != x_t.shape or v_base.shape != x_t.shape:
        raise ValueError(
            f"v_base {tuple(v_base.shape)}, x_t {tuple(x_t.shape)}, and prior {tuple(prior.shape)} must match"
        )
    safe_time = time.clamp_min(1e-5)
    v_prior = (x_t - prior) / safe_time[:, None, None]
    if cosine is None:
        gamma = (beta * steering_strength(time, schedule)).clamp(0, 1)
    else:
        gamma = time.clamp(min=0).pow(cosine_gamma_exponent(cosine)).clamp(0, 1)
    gamma = gamma[:, None, None]
    if mask is not None:
        gamma = gamma * mask.to(device=gamma.device, dtype=gamma.dtype)
    return (1.0 - gamma) * v_base + gamma * v_prior


def prepare_masked_prior(
    prior: Tensor,
    noise: Tensor,
    steer_steps: int | None,
) -> tuple[Tensor, Tensor | None]:
    """Fit ``prior`` to ``noise`` and optionally keep only a steered prefix.

    A prior shorter than the sampled chunk is zero-padded. ``steer_steps``
    copies only that prefix and returns a mask that is 1 on those steps.
    The tail is not read, so a bank can store just that prefix.
    """
    if prior.ndim != 3 or noise.ndim != 3:
        raise ValueError(f"prior and noise must be (batch, time, dim), got {tuple(prior.shape)} and {tuple(noise.shape)}")
    if prior.shape[0] != noise.shape[0] or prior.shape[2] != noise.shape[2]:
        raise ValueError(f"prior shape {tuple(prior.shape)} does not match noise shape {tuple(noise.shape)}")
    chunk = int(noise.shape[1])
    stored = int(prior.shape[1])
    if steer_steps is None and stored == chunk:
        return prior, None
    steps = stored if steer_steps is None else int(steer_steps)
    if steps < 1 or steps > chunk:
        raise ValueError(f"steer_steps must be in 1..{chunk}, got {steps}")
    if stored < steps:
        raise ValueError(f"prior has {stored} steps, shorter than the steered horizon {steps}")
    if stored == chunk and steps == chunk:
        return prior, None
    fitted = torch.zeros_like(noise)
    fitted[:, :steps] = prior[:, :steps]
    mask = torch.zeros(noise.shape[0], chunk, 1, device=noise.device, dtype=noise.dtype)
    mask[:, :steps] = 1.0
    return fitted, mask


def steering_prior_weight(time: Tensor, step_mask: Tensor, exponent: float) -> Tensor:
    """Prior weight ``m_k * t^a`` for the existing velocity mix.

    The mix is ``(1 - gamma) * v_base + gamma * v_prior``. ``step_mask`` is 1
    on action steps that may follow the retrieved chunk. A step with mask 0
    has prior weight 0, so that step is the base velocity. On a mask of all
    ones this is the published schedule ``gamma(t) = t^a``.
    """
    if exponent <= 0:
        raise ValueError(f"steering exponent must be positive, got {exponent}")
    weight = time.clamp(min=0).pow(float(exponent))
    while weight.ndim < step_mask.ndim:
        weight = weight.unsqueeze(-1)
    return weight * step_mask.to(dtype=weight.dtype, device=weight.device)


def apply_dimension_mask(mask: Tensor | None, dim_mask: Tensor | None, noise: Tensor) -> Tensor | None:
    """Keep steering on selected action dimensions.

    ``dim_mask`` is 0 or 1 with one entry per action dimension. XYZ and the
    gripper can therefore be steered for different horizons. A missing time
    mask means every step is eligible.
    """
    if dim_mask is None:
        return mask
    dim = dim_mask.to(device=noise.device, dtype=noise.dtype).reshape(-1)
    if dim.numel() != noise.shape[-1]:
        raise ValueError(f"dim_mask length {dim.numel()} != action dim {noise.shape[-1]}")
    if not torch.all((dim == 0) | (dim == 1)):
        raise ValueError("dim_mask entries must be 0 or 1")
    view = dim.reshape(1, 1, -1)
    if mask is None:
        mask = torch.ones(noise.shape[0], noise.shape[1], 1, device=noise.device, dtype=noise.dtype)
    return mask * view


def integrate_noise_at_one(
    denoise_fn: DenoiseFn,
    noise: Tensor,
    prior: Tensor,
    num_steps: int,
    *,
    beta: float,
    schedule: str,
    cosine: float | None = None,
    steer_steps: int | None = None,
    dim_mask: Tensor | None = None,
) -> Tensor:
    """Euler integration from t = 1 to t = 0 with the guided velocity.

    The grid matches LeRobot's ``euler_integrate`` for ``NOISE_AT_ONE``:
    ``dt = -1/num_steps`` and the velocity is evaluated at
    ``t = 1 + step * dt``. With ``beta == 1`` and ``schedule == "constant"``
    the last step lands on ``prior`` for any denoiser. ``steer_steps`` keeps
    that landing on the prefix and leaves the remaining steps on ``v_base``.
    ``dim_mask`` further limits which action dimensions receive that prior.
    """
    if num_steps < 1:
        raise ValueError(f"num_steps must be positive, got {num_steps}")
    prior, mask = prepare_masked_prior(prior, noise, steer_steps)
    mask = apply_dimension_mask(mask, dim_mask, noise)
    bsize = noise.shape[0]
    device = noise.device
    dt = -1.0 / num_steps
    x_t = noise
    for step in range(num_steps):
        time = torch.full((bsize,), 1.0 + step * dt, dtype=torch.float32, device=device)
        v_base = denoise_fn(x_t, time)
        v_guided = guided_velocity(
            v_base, x_t, prior, time, beta=beta, schedule=schedule, cosine=cosine, mask=mask
        )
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

    def __init__(
        self,
        policy,
        demo_actions: Tensor,
        *,
        beta: float,
        schedule: str,
        steer_steps: int | None = None,
        dim_mask: Tensor | None = None,
    ) -> None:
        self.policy = policy
        self.beta = float(beta)
        self.schedule = require_schedule(schedule)
        if steer_steps is not None and int(steer_steps) < 1:
            raise ValueError(f"steer_steps must be positive, got {steer_steps}")
        self.steer_steps = None if steer_steps is None else int(steer_steps)
        self.dim_mask = dim_mask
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
        velocity_target = getattr(self, "build_target_from_velocity", None)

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

        if velocity_target is None:
            prior = self._prior_chunk(chunk_size)
            prior = prior.to(device=device, dtype=noise.dtype).unsqueeze(0).expand(bsize, -1, -1)
            actions = integrate_noise_at_one(
                denoise_fn,
                noise,
                prior,
                model.config.num_steps,
                beta=self.beta,
                schedule=self.schedule,
                steer_steps=self.steer_steps,
                dim_mask=self.dim_mask,
            )
        else:
            from robot_memory.residual_memory import integrate_toward_target

            actions = integrate_toward_target(
                denoise_fn,
                noise,
                lambda x_t, v_base, _chunk=chunk_size: velocity_target(x_t, v_base, _chunk),
                model.config.num_steps,
                beta=self.beta,
                schedule=self.schedule,
                steer_steps=self.steer_steps,
                dim_mask=self.dim_mask,
            )
        self.cursor += self.policy.config.n_action_steps
        self.n_chunks += 1
        return actions

    def _prior_chunk(self, chunk_size: int) -> Tensor:
        return action_chunk(self.demo_actions, self.cursor, chunk_size)


def nearest_action_index(bank: Tensor, query: Tensor) -> tuple[int, Tensor]:
    """Index of the stored chunk with the smallest squared distance to ``query``."""
    if bank.ndim != 3 or query.shape != bank.shape[1:]:
        raise ValueError(f"query shape {tuple(query.shape)} does not match bank rows {tuple(bank.shape[1:])}")
    distance = (bank - query.unsqueeze(0)).flatten(1).square().sum(dim=-1)
    return int(distance.argmin().item()), distance


class ClosestActionSteerer(OracleActionSteerer):
    """Steer with the memory chunk nearest the expert chunk at this cursor.

    The expert trajectory is privileged. It is used only to choose which stored
    chunk is closest. The flow field still targets that stored chunk, not the
    expert chunk itself.
    """

    def __init__(
        self,
        policy,
        demo_actions: Tensor,
        bank_chunks: Tensor,
        *,
        beta: float,
        schedule: str,
        episode_ids: list[str] | None = None,
        steer_steps: int | None = None,
    ) -> None:
        super().__init__(policy, demo_actions, beta=beta, schedule=schedule, steer_steps=steer_steps)
        if bank_chunks.ndim != 3 or bank_chunks.shape[0] < 1:
            raise ValueError(f"bank chunks must be (n, time, dim), got {tuple(bank_chunks.shape)}")
        if episode_ids is not None and len(episode_ids) != bank_chunks.shape[0]:
            raise ValueError("episode ids and bank chunks have different lengths")
        self.bank = bank_chunks.detach().to(dtype=torch.float32, device="cpu").contiguous()
        self.episode_ids = None if episode_ids is None else [str(value) for value in episode_ids]
        self.retrieval_log: list[dict] = []

    def set_episode(self, demo_actions: Tensor) -> None:
        super().set_episode(demo_actions)
        self.retrieval_log = []

    def _reset(self) -> None:
        super()._reset()
        self.retrieval_log = []

    def _prior_chunk(self, chunk_size: int) -> Tensor:
        query = action_chunk(self.demo_actions, self.cursor, chunk_size)
        index, distance = nearest_action_index(self.bank, query)
        episode_id = None if self.episode_ids is None else self.episode_ids[index]
        self.retrieval_log.append(
            {
                "scores": [float(-distance[index].item())],
                "indices": [index],
                "episode_ids": None if episode_id is None else [episode_id],
                "weights": [1.0],
                "disagreement": 0.0,
                "n_distinct_episodes": None if episode_id is None else 1,
                "mode": "closest_action",
                "top_k": 1,
                "temperature": None,
                "l2": float(distance[index].sqrt().item()),
            }
        )
        return self.bank[index]
