#!/usr/bin/env python3
"""Load lerobot/smolvla_metaworld and run one preprocessed Meta-World observation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env  # noqa: E402
from robot_memory.versions import collect_versions  # noqa: E402


def _shape(value) -> str:
    shape = getattr(value, "shape", None)
    if shape is not None:
        return str(tuple(shape))
    return type(value).__name__


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default="lerobot/smolvla_metaworld")
    parser.add_argument("--task", default="push-wall-v3")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--use-amp", action="store_true")
    args = parser.parse_args()
    apply_default_env()

    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs import (
        close_envs,
        make_env,
        make_env_config,
        make_env_pre_post_processors,
        preprocess_observation,
    )
    from lerobot.policies.factory import make_policy, make_pre_post_processors

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA was requested and torch.cuda.is_available() is false.")
        return 1

    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        free, total = torch.cuda.mem_get_info()
        print(f"GPU {torch.cuda.get_device_name(0)} free/total MiB {free / 2**20:.0f}/{total / 2**20:.0f}")

    rename_map = {"observation.image": "observation.images.camera1"}
    env_cfg = make_env_config("metaworld", task=args.task)
    policy_cfg = PreTrainedConfig.from_pretrained(args.policy)
    policy_cfg.pretrained_path = args.policy
    policy_cfg.device = args.device
    if args.use_amp:
        policy_cfg.use_amp = True

    policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg, rename_map=rename_map)
    policy.eval()
    n_params = sum(parameter.numel() for parameter in policy.parameters())
    print(f"policy {args.policy}")
    print(f"parameters {n_params:,}")
    print(f"device {policy.config.device} use_amp {policy.config.use_amp}")
    print("input features:")
    for key, feature in policy.config.input_features.items():
        print(f"  {key}: type={feature.type} shape={tuple(feature.shape)}")
    print("output features:")
    for key, feature in policy.config.output_features.items():
        print(f"  {key}: type={feature.type} shape={tuple(feature.shape)}")
    print(
        "flow matching: "
        f"num_steps={policy.config.num_steps} "
        f"chunk_size={policy.config.chunk_size} "
        f"n_action_steps={policy.config.n_action_steps} "
        f"max_action_dim={policy.config.max_action_dim}"
    )
    print(f"environment action shape {tuple(env_cfg.features['action'].shape)}")

    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
    env = next(iter(next(iter(envs.values())).values()))
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=args.policy,
        preprocessor_overrides={
            "device_processor": {"device": args.device},
            "rename_observations_processor": {"rename_map": rename_map},
        },
    )
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy.config)
    try:
        policy.reset()
        preprocessor.reset()
        postprocessor.reset()
        observation, _info = env.reset(seed=[1000])
        observation = preprocess_observation(observation)
        observation["task"] = list(env.call("task_description"))
        print("preprocessed observation:")
        for key, value in observation.items():
            print(f"  {key}: {_shape(value)}")
        observation = env_preprocessor(observation)
        observation = preprocessor(observation)
        with torch.inference_mode():
            action = policy.select_action(observation)
        action = postprocessor(action)
        print(f"action shape {tuple(action.shape)} dtype {action.dtype}")
        if tuple(action.shape)[-1] < 4:
            print("action dimension is smaller than the Meta-World action size")
            return 1
    finally:
        close_envs(envs)

    if args.device.startswith("cuda"):
        peak = torch.cuda.max_memory_allocated() / 2**20
        print(f"peak allocated MiB {peak:.1f}")
    versions = collect_versions(ROOT)
    print(f"lerobot commit {versions.get('lerobot_commit')}")
    print(f"torch {versions.get('torch_version')} cuda {versions.get('torch_cuda')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
