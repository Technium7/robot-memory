#!/usr/bin/env python3
"""Record the unsteered base VLA's action chunk at every query window.

For each retrieval_test episode already in prefix_segments/, the scripted
expert is replayed from its stored seed (as in scripts/extract_prefix_segments.py),
and at each stored window SmolVLA samples its 50-step chunk from that exact
observation with no steering. Noise is fixed per episode, so reruns match.
The chunk is in the policy's normalized action space, the same space as the
memory banks' ``actions_padded``. Output: prefix_segments/<task>/<id>.vla.npz
with ``vla_chunk`` (windows x 50 x 32) and ``timestep``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env, results_dir  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--policy", default="lerobot/smolvla_metaworld")
    args = parser.parse_args()
    apply_default_env()
    import numpy as np
    import torch
    from lerobot.envs.metaworld import TASK_POLICY_MAPPING, MetaworldEnv

    from robot_memory.episodes import record_successful_demo
    from robot_memory.manifest import load_manifest
    from robot_memory.policy_runtime import load_runtime, prefix_inputs_from_batch, prepare_policy_batch
    from robot_memory.tasks import dataset_dir_for, fingerprint_version_for

    root = results_dir() / "general_task_benchmark" / "prefix_segments"
    tasks = args.tasks or sorted(p.name for p in root.iterdir() if p.is_dir())
    for task in tasks:
        queries = []
        for path in sorted((root / task).glob("*.npz")):
            if path.name.endswith(".vla.npz"):
                continue
            if str(np.load(path)["role"]) == "query" and not (root / task / f"{path.stem}.vla.npz").exists():
                queries.append(path.stem)
        if not queries:
            print(f"skip {task}: done", flush=True)
            continue
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        runtime = load_runtime(task, args.policy, args.device)
        model = runtime["policy"].model
        env = MetaworldEnv(task=task, obs_type="pixels_agent_pos", render_mode="rgb_array")
        version = fingerprint_version_for(task)
        try:
            for episode_id in queries:
                record = manifest["episodes"][episode_id]
                demo = record_successful_demo(
                    env, TASK_POLICY_MAPPING[task](), seed=int(record["seed"]), task=task, fingerprint_version=version
                )
                if demo is None or demo["config_fingerprint"] != record["config_fingerprint"]:
                    raise SystemExit(f"{task} {episode_id}: replay did not reproduce the stored scene")
                times = [int(t) for t in np.load(root / task / f"{episode_id}.npz")["timestep"].tolist()]
                generator = torch.Generator().manual_seed(int(record["seed"]))
                chunks = []
                for start in range(0, len(times), args.batch_size):
                    batch_times = times[start : start + args.batch_size]
                    batch = prepare_policy_batch(
                        runtime, demo["images"][batch_times], demo["agent_pos"][batch_times], demo["task_description"]
                    )
                    inputs = prefix_inputs_from_batch(runtime["policy"], batch)
                    shape = (len(batch_times), model.config.chunk_size, model.config.max_action_dim)
                    noise = torch.randn(shape, generator=generator)
                    with torch.inference_mode():
                        chunk = model.sample_actions(*inputs, noise=noise)
                    chunks.append(chunk.float().cpu())
                vla = torch.cat(chunks).numpy().astype(np.float16)
                np.savez_compressed(root / task / f"{episode_id}.vla.npz", vla_chunk=vla, timestep=np.asarray(times, dtype=np.int32))
                print(f"{task} {episode_id}: {vla.shape}", flush=True)
        finally:
            env.close()
            from lerobot.envs import close_envs

            close_envs(runtime["envs"])
    print("VLA_INTENT_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
