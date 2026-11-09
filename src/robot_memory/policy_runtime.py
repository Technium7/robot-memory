"""Load the frozen Meta-World SmolVLA stack used by the oracle steerer."""

from __future__ import annotations

from typing import Any

from robot_memory.kv_cache import assert_frozen, freeze_module


def load_runtime(task: str, policy_id: str, device: str) -> dict[str, Any]:
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs import make_env, make_env_config, make_env_pre_post_processors
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.processor.normalize_processor import NormalizerProcessorStep

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested and torch.cuda.is_available() is false.")

    rename_map = {"observation.image": "observation.images.camera1"}
    env_cfg = make_env_config("metaworld", task=task)
    policy_cfg = PreTrainedConfig.from_pretrained(policy_id)
    policy_cfg.pretrained_path = policy_id
    policy_cfg.device = device
    policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg, rename_map=rename_map)
    freeze_module(policy)
    assert_frozen(policy)
    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
    env = next(iter(next(iter(envs.values())).values()))
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=policy_id,
        preprocessor_overrides={
            "device_processor": {"device": device},
            "rename_observations_processor": {"rename_map": rename_map},
        },
    )
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(
        env_cfg=env_cfg, policy_cfg=policy.config
    )
    normalizer = next(step for step in preprocessor.steps if isinstance(step, NormalizerProcessorStep))
    return {
        "torch": torch,
        "policy": policy,
        "env": env,
        "envs": envs,
        "preprocessor": preprocessor,
        "postprocessor": postprocessor,
        "env_preprocessor": env_preprocessor,
        "env_postprocessor": env_postprocessor,
        "normalizer": normalizer,
        "policy_id": policy_id,
        "task": task,
        "device": device,
        "rename_map": rename_map,
    }


def action_norm_signature(normalizer) -> dict[str, list[float]]:
    from lerobot.utils.constants import ACTION

    stats = normalizer._tensor_stats[ACTION]
    mean = stats["mean"].detach().cpu().flatten().float()
    std = stats["std"].detach().cpu().flatten().float()
    return {"mean": [float(value) for value in mean.tolist()], "std": [float(value) for value in std.tolist()]}


def prepare_policy_batch(runtime: dict[str, Any], images, agent_pos, task_description: str):
    """Match the observation path in ``lerobot_eval.rollout`` for a stored batch.

    ``images`` is uint8 ``(batch, height, width, 3)``. ``agent_pos`` is
    ``(batch, 4)``. The returned batch is what ``select_action`` receives.
    """
    import numpy as np
    from lerobot.envs.utils import preprocess_observation

    observation = {
        "pixels": np.asarray(images),
        "agent_pos": np.asarray(agent_pos, dtype=np.float32),
    }
    batch = preprocess_observation(observation)
    batch["task"] = [task_description] * int(np.asarray(images).shape[0])
    batch = runtime["env_preprocessor"](batch)
    batch = runtime["preprocessor"](batch)
    return batch


def parity_check(runtime: dict[str, Any], images, agent_pos, task_description: str) -> dict[str, float]:
    """Compare a standalone prefill against KV captured inside ``sample_actions``.

    Also checks that cloning the cache during prefill does not change the
    actions produced with the same noise.
    """
    import torch

    from robot_memory.kv_cache import pool_kv_tensors, pool_prefix_kv, prefill_prefix

    policy = runtime["policy"]
    batch = prepare_policy_batch(runtime, images, agent_pos, task_description)
    images_t, img_masks, lang_tokens, lang_masks, state = prefix_inputs_from_batch(policy, batch)
    model = policy.model
    device = state.device
    noise = model.sample_noise(
        (state.shape[0], model.config.chunk_size, model.config.max_action_dim),
        device,
    )
    with torch.inference_mode():
        offline_cache, offline_mask, _prefix_out = prefill_prefix(
            model, images_t, img_masks, lang_tokens, lang_masks, state
        )
        offline = pool_prefix_kv(offline_cache, offline_mask, expect_smolvla=True)
        captured: dict[str, Any] = {}
        original = model.vlm_with_expert.forward

        def wrapped(*args, **kwargs):
            result = original(*args, **kwargs)
            if kwargs.get("past_key_values") is None and "keys" not in captured:
                cache = result[1]
                captured["keys"] = [layer.keys.detach().clone() for layer in cache.layers]
                captured["values"] = [layer.values.detach().clone() for layer in cache.layers]
                captured["seq"] = [int(layer.keys.shape[-2]) for layer in cache.layers]
            return result

        model.vlm_with_expert.forward = wrapped
        try:
            hooked = model.sample_actions(
                images_t, img_masks, lang_tokens, lang_masks, state, noise=noise.clone()
            )
        finally:
            model.vlm_with_expert.forward = original
        plain = model.sample_actions(
            images_t, img_masks, lang_tokens, lang_masks, state, noise=noise.clone()
        )
    live = pool_kv_tensors(captured["keys"], captured["values"], offline_mask, expect_smolvla=True)
    feature_error = float((offline.features - live.features).abs().max().item())
    action_error = float((hooked - plain).abs().max().item())
    if feature_error > 1e-4:
        raise AssertionError(f"offline KV pooling differs from live prefill by {feature_error}")
    if action_error > 1e-5:
        raise AssertionError(f"capturing KV changed SmolVLA actions by {action_error}")
    prefix_len = int(offline_mask.shape[1])
    if any(length != prefix_len for length in captured["seq"]):
        raise AssertionError(
            f"prefill cache seq {captured['seq']} is not the prefix length {prefix_len}"
        )
    return {
        "feature_max_abs": feature_error,
        "action_max_abs": action_error,
        "n_layers": offline.n_layers,
        "n_heads": offline.n_heads,
        "head_dim": offline.head_dim,
        "layer_dim": int(offline.features.shape[-1]),
        "prefix_tokens": offline.n_prefix_tokens,
        "valid_tokens": int(offline.n_valid_tokens[0].item()),
    }


def prefix_inputs_from_batch(policy, batch):
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    images, img_masks = policy.prepare_images(batch)
    state = policy.prepare_state(batch)
    return images, img_masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK], state
