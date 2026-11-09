#!/usr/bin/env python3
"""Pool SmolVLA's VLM prefix KV cache for the demonstration datasets.

Online-evaluation episodes are not read. The normalizer is the checkpoint
normalizer used by the existing steerer. Features are float16; training
upcasts them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env  # noqa: E402


def _config(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text())


def extract(args: argparse.Namespace) -> None:
    import numpy as np
    import torch
    from lerobot.policies.common.vla_utils import pad_vector

    from robot_memory.features import fit_standardizer, save_episode_features, save_standardizer
    from robot_memory.flow_steering import normalize_env_actions
    from robot_memory.kv_cache import POOLING_NOTE, pool_prefix_kv, prefill_prefix
    from robot_memory.manifest import DEMO_ROLES, load_manifest
    from robot_memory.policy_runtime import (
        action_norm_signature,
        load_runtime,
        prepare_policy_batch,
        prefix_inputs_from_batch,
    )

    dataset = args.dataset
    manifest = load_manifest(dataset / "manifest.json")
    runtime = load_runtime(args.task, args.policy, args.device)
    signature = action_norm_signature(runtime["normalizer"])
    index_episodes = {}
    try:
        if args.parity_episodes > 0:
            first = manifest["roles"]["compressor_train"][0]
            _run_parity(runtime, dataset, first, args.parity_episodes)
        for role in DEMO_ROLES:
            for episode_id in manifest["roles"][role]:
                path = dataset / "features" / f"{episode_id}.npz"
                meta = json.loads((dataset / "episodes" / episode_id / "meta.json").read_text())
                if path.exists() and not args.force:
                    index_episodes[episode_id] = {"role": role, "cached": True}
                    continue
                images = np.load(dataset / "episodes" / episode_id / "images.npy", mmap_mode="r")
                agent_pos = np.load(dataset / "episodes" / episode_id / "agent_pos.npy")
                actions = np.load(dataset / "episodes" / episode_id / "actions.npy")
                normalized = normalize_env_actions(torch.as_tensor(actions), runtime["normalizer"]).cpu()
                padded = pad_vector(normalized, runtime["policy"].config.max_action_dim).cpu()
                times = list(range(0, int(actions.shape[0]) - args.action_horizon + 1, args.sample_stride))
                if not times:
                    raise SystemExit(f"{episode_id} is shorter than the action horizon")
                rows = []
                for start in range(0, len(times), args.batch_size):
                    batch_times = times[start : start + args.batch_size]
                    batch_images = np.stack([np.array(images[step], copy=True) for step in batch_times], axis=0)
                    batch_state = np.stack([agent_pos[step] for step in batch_times], axis=0)
                    batch = prepare_policy_batch(runtime, batch_images, batch_state, meta["task_description"])
                    model_inputs = prefix_inputs_from_batch(runtime["policy"], batch)
                    with torch.inference_mode():
                        cache, mask, _prefix_out = prefill_prefix(runtime["policy"].model, *model_inputs)
                        pooled = pool_prefix_kv(cache, mask, expect_smolvla=True)
                    rows.append(pooled.features.detach().cpu().to(torch.float16))
                    del cache
                stacked = torch.cat(rows, dim=0).numpy()
                save_episode_features(
                    path,
                    pooled=stacked,
                    timesteps=np.asarray(times, dtype=np.int32),
                    actions_norm=normalized.numpy(),
                    actions_padded=padded.numpy(),
                    action_horizon=args.action_horizon,
                )
                index_episodes[episode_id] = {
                    "role": role,
                    "rows": int(stacked.shape[0]),
                    "layers": int(stacked.shape[1]),
                    "layer_dim": int(stacked.shape[2]),
                }
                print(f"{role} {episode_id}: {stacked.shape[0]} windows")
        train_rows = []
        for episode_id in manifest["roles"]["compressor_train"]:
            data = np.load(dataset / "features" / f"{episode_id}.npz")
            train_rows.append(torch.from_numpy(data["u"].astype(np.float32)))
        stats = fit_standardizer(torch.cat(train_rows, dim=0))
        save_standardizer(dataset / "features" / "train_standardizer.npz", stats, source_role="compressor_train")
        payload = {
            "pooling": POOLING_NOTE,
            "action_horizon": args.action_horizon,
            "sample_stride": args.sample_stride,
            "action_norm": signature,
            "policy": args.policy,
            "episodes": index_episodes,
            "standardizer_source_role": "compressor_train",
        }
        (dataset / "features" / "index.json").write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Wrote {dataset / 'features' / 'index.json'}")
    finally:
        from lerobot.envs import close_envs

        close_envs(runtime["envs"])


def _run_parity(runtime, dataset: Path, episode_id: str, count: int) -> None:
    import numpy as np

    from robot_memory.policy_runtime import parity_check

    images = np.load(dataset / "episodes" / episode_id / "images.npy", mmap_mode="r")
    agent_pos = np.load(dataset / "episodes" / episode_id / "agent_pos.npy")
    meta = json.loads((dataset / "episodes" / episode_id / "meta.json").read_text())
    report = parity_check(
        runtime,
        np.array(images[0:1], copy=True),
        np.array(agent_pos[0:1], copy=True),
        meta["task_description"],
    )
    del count
    print(
        "parity "
        f"feature_max_abs={report['feature_max_abs']:.3e} "
        f"action_max_abs={report['action_max_abs']:.3e} "
        f"layers={report['n_layers']} dim={report['layer_dim']} "
        f"valid_tokens={report['valid_tokens']}/{report['prefix_tokens']}"
    )
    (dataset / "features").mkdir(parents=True, exist_ok=True)
    (dataset / "features" / "parity.json").write_text(json.dumps(report, indent=2) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "kv_compressor.yaml")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--parity-episodes", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    apply_default_env()
    config = _config(args.config)
    from robot_memory.paths import data_dir

    args.dataset = args.dataset or (data_dir() / "kv_push_wall")
    args.task = config["task"]
    args.policy = config["policy"]
    args.device = args.device or config["device"]
    args.batch_size = args.batch_size or int(config["extract_batch_size"])
    args.action_horizon = int(config["action_horizon"])
    args.sample_stride = int(config["sample_stride"])
    extract(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
