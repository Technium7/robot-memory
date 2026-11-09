#!/usr/bin/env python3
"""Build nested memory banks from the first N episodes of one role.

The size-50 bank is the original prefix. Larger banks append later episodes
without reshuffling, so 50 is a subset of 100, 150, and 200.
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
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", required=True)
    parser.add_argument("--feature-dir", default="features_last_h")
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--role", default="memory_pool")
    args = parser.parse_args()
    apply_default_env()
    import torch

    from robot_memory.compressors import build_compressor, mlp_hidden_layers_from_checkpoint
    from robot_memory.features import load_episode_arrays
    from robot_memory.kv_cache import freeze_module
    from robot_memory.manifest import file_sha256, load_manifest
    from robot_memory.memory_bank import build_bank_arrays, save_bank
    from robot_memory.tasks import episode_task

    manifest = load_manifest(args.dataset / "manifest.json")
    pool = list(manifest["roles"][args.role])
    if any(size > len(pool) for size in args.sizes):
        raise SystemExit(f"sizes {args.sizes} exceed the pool of {len(pool)}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("transform_state_dict"):
        raise SystemExit("this bank builder is for Last-H without a command correction")
    module = build_compressor(
        checkpoint["encoder"],
        n_layers=checkpoint["n_layers"],
        layer_dim=checkpoint["layer_dim"],
        embedding_dim=checkpoint["embedding_dim"],
        mlp_hidden_layers=mlp_hidden_layers_from_checkpoint(checkpoint),
    )
    module.load_state_dict(checkpoint["state_dict"])
    freeze_module(module)
    module.to(args.device)
    digest = file_sha256(args.checkpoint)
    for size in args.sizes:
        episode_ids = pool[:size]
        episodes = []
        for episode_id in episode_ids:
            episode = load_episode_arrays(args.dataset, episode_id, args.feature_dir)
            episode["task"] = episode_task(manifest, episode_id)
            episodes.append(episode)
        arrays = build_bank_arrays(
            module,
            checkpoint["encoder"],
            episodes,
            chunk_size=args.chunk_size,
            device=args.device,
        )
        path = args.output / f"m{size}.npz"
        save_bank(
            path,
            arrays,
            {
                "encoder": checkpoint["encoder"],
                "memory_episodes": size,
                "n_source_demonstrations": size,
                "episode_ids": episode_ids,
                "nested_prefix": True,
                "compressor_sha256": digest,
                "checkpoint_sha256": digest,
                "task": manifest.get("task"),
                "source_role": args.role,
                "chunk_size": args.chunk_size,
                "command_correction": False,
            },
            manifest,
        )
        print(f"m{size}: {len(arrays['episode_id'])} windows from {size} episodes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
