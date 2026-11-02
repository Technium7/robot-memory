#!/usr/bin/env python3
"""Pool the last VLM layer's QKV attention output at the existing KV timesteps.

The output is the tensor passed into the last layer's ``o_proj`` during
prefix prefill: attention(Q, K, V), before the output projection. Tokens are
mean-pooled with the same prefix mask as the KV features. Action chunks and
timesteps are copied from the existing feature files so the comparison uses
the same windows.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "kv_compressor.yaml")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--roles", nargs="+", default=["compressor_train", "compressor_val", "memory_pool"])
    args = parser.parse_args()
    apply_default_env()
    import numpy as np
    import torch
    import yaml

    from robot_memory.features import save_episode_features
    from robot_memory.kv_cache import pool_hidden, prefill_last_attention
    from robot_memory.manifest import load_manifest
    from robot_memory.paths import data_dir
    from robot_memory.policy_runtime import load_runtime, prefix_inputs_from_batch, prepare_policy_batch

    config = yaml.safe_load(args.config.read_text())
    dataset = args.dataset or (data_dir() / "kv_push_wall")
    device = args.device or config["device"]
    batch_size = args.batch_size or int(config["extract_batch_size"])
    manifest = load_manifest(dataset / "manifest.json")
    source = json.loads((dataset / "features" / "index.json").read_text())
    runtime = load_runtime(config["task"], config["policy"], device)
    out_dir = dataset / "features_last_h"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        for role in args.roles:
            for episode_id in manifest["roles"][role]:
                destination = out_dir / f"{episode_id}.npz"
                if destination.exists():
                    print(f"skip {episode_id}")
                    continue
                cached = np.load(dataset / "features" / f"{episode_id}.npz")
                times = [int(value) for value in cached["timestep"].tolist()]
                meta = json.loads((dataset / "episodes" / episode_id / "meta.json").read_text())
                images = np.load(dataset / "episodes" / episode_id / "images.npy", mmap_mode="r")
                agent_pos = np.load(dataset / "episodes" / episode_id / "agent_pos.npy")
                rows = []
                for start in range(0, len(times), batch_size):
                    batch_times = times[start : start + batch_size]
                    batch_images = np.stack([np.array(images[step], copy=True) for step in batch_times], axis=0)
                    batch_state = np.stack([agent_pos[step] for step in batch_times], axis=0)
                    batch = prepare_policy_batch(runtime, batch_images, batch_state, meta["task_description"])
                    model_inputs = prefix_inputs_from_batch(runtime["policy"], batch)
                    with torch.inference_mode():
                        _cache, mask, hidden = prefill_last_attention(runtime["policy"].model, *model_inputs)
                        pooled = pool_hidden(hidden, mask)
                    rows.append(pooled.detach().cpu().to(torch.float16))
                stacked = torch.cat(rows, dim=0).unsqueeze(1).numpy()
                save_episode_features(
                    destination,
                    pooled=stacked,
                    timesteps=np.asarray(times, dtype=np.int32),
                    actions_norm=cached["actions_norm"],
                    actions_padded=cached["actions_padded"],
                    action_horizon=int(source["action_horizon"]),
                )
                print(f"{role} {episode_id}: {stacked.shape} last-H dim {stacked.shape[-1]}")
        payload = {
            "representation": "last_layer_qkv_attention_output",
            "pooling": "masked mean over valid prefix tokens",
            "action_horizon": source["action_horizon"],
            "sample_stride": source["sample_stride"],
            "action_norm": source["action_norm"],
            "roles": args.roles,
        }
        (out_dir / "index.json").write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Wrote {out_dir / 'index.json'}")
    finally:
        from lerobot.envs import close_envs

        close_envs(runtime["envs"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
