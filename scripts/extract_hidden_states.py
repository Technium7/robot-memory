#!/usr/bin/env python3
"""Extract (H_i, A_i) pairs from scripted expert demonstrations.

The Meta-World expert drives the environment, so the policy never changes the
trajectory. Every ``--stride`` steps the frozen policy plans from the current
observation with fixed noise, and the hook records its hidden states. A_i is
the expert's next ``chunk_size`` actions in raw environment units, repeating
the last action past the end of the demo.

Each successful demo is written to
``<output>/<task>/seed_<seed>_noise_<noise-seed>.npz``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.paths import apply_default_env, data_dir  # noqa: E402


def _plan_hidden_states(runtime, recorder, observation, task_text, noise):
    import numpy as np
    import torch
    from lerobot.envs.utils import preprocess_observation

    batched = {key: np.expand_dims(value, axis=0) for key, value in observation.items()}
    batch = preprocess_observation(batched)
    batch["task"] = [task_text]
    batch = runtime["env_preprocessor"](batch)
    batch = runtime["preprocessor"](batch)
    recorder.clear()
    with torch.inference_mode():
        runtime["policy"].predict_action_chunk(batch, noise=noise)
    hidden = recorder.stacked()
    expected = runtime["policy"].config.num_steps
    if hidden.shape[0] != expected:
        raise RuntimeError(f"expected {expected} denoising steps, captured {hidden.shape[0]}")
    if len(recorder.prefix) != 1:
        raise RuntimeError(f"expected 1 prefix output, captured {len(recorder.prefix)}")
    return hidden[:, 0], recorder.prefix[0][0], recorder.last_kv[0][0]


def _extract_demo(runtime, recorder, task: str, seed: int, args) -> dict:
    import numpy as np
    import torch
    from lerobot.envs.metaworld import TASK_POLICY_MAPPING

    from robot_memory.flow_steering import action_chunk

    env = runtime["env"].envs[0].unwrapped
    config = runtime["policy"].config
    expert = TASK_POLICY_MAPPING[task]()
    observation, _info = env.reset(seed=seed)
    runtime["policy"].reset()
    runtime["preprocessor"].reset()
    scene = np.concatenate([env._env.obj_init_pos, env._env._target_pos])
    hidden, prefix, last_kv, steps, actions = [], [], [], [], []
    success = False
    for step in range(int(env._max_episode_steps)):
        if step % args.stride == 0:
            generator = torch.Generator().manual_seed(args.noise_seed * 1_000_000_000 + seed * 1_000 + step)
            noise = torch.randn((1, config.chunk_size, config.max_action_dim), generator=generator)
            all_steps, pooled_prefix, pooled_kv = _plan_hidden_states(
                runtime, recorder, observation, env.task_description, noise
            )
            hidden.append(all_steps[args.denoise_steps].numpy())
            prefix.append(pooled_prefix.numpy())
            last_kv.append(pooled_kv.numpy())
            steps.append(step)
        action = np.asarray(expert.get_action(np.asarray(env._env._get_obs())), dtype=np.float32)
        observation, _reward, terminated, truncated, info = env.step(action)
        actions.append(action)
        success = bool(info.get("is_success", False))
        if terminated or truncated:
            break
    all_actions = torch.as_tensor(np.stack(actions, axis=0))
    chunks = [action_chunk(all_actions, step, config.chunk_size).numpy() for step in steps]
    num_steps = config.num_steps
    return {
        "hidden": np.stack(hidden, axis=0),
        "prefix": np.stack(prefix, axis=0),
        "last_kv": np.stack(last_kv, axis=0),
        "scene": scene,
        "action_chunks": np.stack(chunks, axis=0),
        "steps": np.asarray(steps),
        "flow_times": np.asarray([1.0 - index / num_steps for index in args.denoise_steps]),
        "actions": all_actions.numpy(),
        "success": success,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["push-wall-v3"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1002, 1004])
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument(
        "--denoise-steps",
        nargs="*",
        type=int,
        default=[0, 9],
        help="Denoising steps to keep. 0 is t = 1, the only one available before steering starts.",
    )
    parser.add_argument("--noise-seed", type=int, default=0)
    parser.add_argument("--policy", default="lerobot/smolvla_metaworld")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    apply_default_env()

    import numpy as np
    from lerobot.envs import close_envs
    from run_oracle_steering import _load_runtime

    from robot_memory.hidden_states import HiddenStateRecorder

    output = args.output or (data_dir() / "hidden_states")
    for task in args.tasks:
        runtime = _load_runtime(task, args.policy, args.device)
        try:
            with HiddenStateRecorder(runtime["policy"].model) as recorder:
                for seed in args.seeds:
                    demo = _extract_demo(runtime, recorder, task, seed, args)
                    if not demo["success"]:
                        print(f"{task} seed {seed}: expert failed, not saved")
                        continue
                    directory = output / task
                    directory.mkdir(parents=True, exist_ok=True)
                    path = directory / f"seed_{seed}_noise_{args.noise_seed}.npz"
                    np.savez(path, task=task, seed=seed, noise_seed=args.noise_seed, **demo)
                    print(
                        json.dumps(
                            {
                                "path": str(path),
                                "hidden": demo["hidden"].shape,
                                "prefix": demo["prefix"].shape,
                                "action_chunks": demo["action_chunks"].shape,
                                "n_actions": len(demo["actions"]),
                            }
                        ),
                        flush=True,
                    )
        finally:
            close_envs(runtime["envs"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
