#!/usr/bin/env python3
"""Build nested compressed memory banks from memory_pool only."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env, results_dir  # noqa: E402


def _config(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text())


def _load_module(path: Path, device: str):
    import torch

    from robot_memory.compressors import build_compressor
    from robot_memory.kv_cache import assert_frozen, freeze_module

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    module = build_compressor(
        checkpoint["encoder"],
        n_layers=checkpoint["n_layers"],
        layer_dim=checkpoint["layer_dim"],
        embedding_dim=checkpoint["embedding_dim"],
    )
    module.load_state_dict(checkpoint["state_dict"])
    freeze_module(module)
    assert_frozen(module)
    module.to(device)
    return module, checkpoint


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "kv_compressor.yaml")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--run", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--sizes", type=int, nargs="*", default=None)
    parser.add_argument("--from-bank", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--feature-dir", default="features")
    parser.add_argument(
        "--raw-hidden",
        action="store_true",
        help="Store L2-normalized pooled hidden states for the reference bank. No compressor.",
    )
    args = parser.parse_args()
    apply_default_env()
    config = _config(args.config)
    from robot_memory.features import load_episode_arrays
    from robot_memory.manifest import file_sha256, load_manifest
    from robot_memory.memory_bank import (
        assert_same_memory_contents,
        build_bank_arrays,
        load_bank,
        nested_episode_sets,
        save_bank,
    )
    from robot_memory.paths import data_dir

    dataset = args.dataset or (data_dir() / "kv_push_wall")
    run = args.run or (results_dir() / "kv_compression")
    device = args.device or config["device"]
    if args.raw_hidden:
        if args.from_bank is None or args.tag is None:
            raise SystemExit("--raw-hidden requires --from-bank and --tag")
        import numpy as np

        from robot_memory.features import load_episode_arrays
        from robot_memory.manifest import load_manifest
        from robot_memory.memory_bank import assert_same_memory_contents, load_bank, raw_hidden_bank, save_bank

        manifest = load_manifest(dataset / "manifest.json")
        reference = load_bank(args.from_bank)
        needed = {
            episode_id: load_episode_arrays(dataset, episode_id, args.feature_dir)
            for episode_id in sorted(set(reference["episode_id"]))
        }
        arrays = raw_hidden_bank(reference, needed)
        assert_same_memory_contents(
            {
                "episode_id": arrays["episode_id"],
                "timestep": np.asarray(arrays["timestep"]),
                "action_chunk": arrays["action_chunk"],
            },
            reference,
        )
        destination = run / "banks" / args.tag / args.from_bank.name
        save_bank(
            destination,
            arrays,
            {
                "encoder": "full_h",
                "tag": args.tag,
                "objective": "raw_pooled_hidden",
                "reference_bank": str(args.from_bank),
                "role": "memory_pool",
                "hidden_dim": int(arrays["z"].shape[-1]),
            },
            manifest,
        )
        print(f"{args.tag}: {len(arrays['episode_id'])} raw hidden entries, dim {arrays['z'].shape[-1]}")
        return 0
    if args.from_bank is not None:
        if args.checkpoint is None or args.tag is None:
            raise SystemExit("--from-bank requires --checkpoint and --tag")
        from robot_memory.features import load_episode_arrays
        from robot_memory.manifest import file_sha256, load_manifest
        import numpy as np

        from robot_memory.memory_bank import assert_same_memory_contents, load_bank, reembed_bank, save_bank

        manifest = load_manifest(dataset / "manifest.json")
        reference = load_bank(args.from_bank)
        module, checkpoint = _load_module(args.checkpoint, device)
        needed = {}
        for episode_id in sorted(set(reference["episode_id"])):
            needed[episode_id] = load_episode_arrays(dataset, episode_id, args.feature_dir)
        arrays = reembed_bank(module, checkpoint["encoder"], reference, needed, device=device)
        assert_same_memory_contents(
            {"episode_id": arrays["episode_id"], "timestep": np.asarray(arrays["timestep"]), "action_chunk": arrays["action_chunk"]},
            reference,
        )
        destination = run / "banks" / args.tag / args.from_bank.name
        save_bank(
            destination,
            arrays,
            {
                "encoder": checkpoint["encoder"],
                "tag": args.tag,
                "objective": checkpoint.get("objective", "action_dtw"),
                "checkpoint_sha256": file_sha256(args.checkpoint),
                "reference_bank": str(args.from_bank),
                "role": "memory_pool",
            },
            manifest,
        )
        print(f"{args.tag}: {len(arrays['episode_id'])} entries matching {args.from_bank.name}")
        return 0
    import numpy as np

    sizes = args.sizes or [int(size) for size in config["memory_sizes"]]
    manifest = load_manifest(dataset / "manifest.json")
    pool = list(manifest["roles"]["memory_pool"])
    selection = nested_episode_sets(pool, sizes, seed=int(config["seed"]))
    selection_path = run / "memory_selection.json"
    selection_path.parent.mkdir(parents=True, exist_ok=True)
    selection_path.write_text(json.dumps({"seed": int(config["seed"]), "sizes": selection}, indent=2) + "\n")
    chunk_size = int(config["chunk_size"])
    banks = {}
    for encoder in ("last_kv", "all_kv"):
        checkpoint_path = run / "checkpoints" / f"{encoder}.pt"
        module, checkpoint = _load_module(checkpoint_path, device)
        digest = file_sha256(checkpoint_path)
        for size in sizes:
            episode_ids = selection[str(size)]
            episodes = [load_episode_arrays(dataset, episode_id) for episode_id in episode_ids]
            arrays = build_bank_arrays(module, encoder, episodes, chunk_size=chunk_size, device=device)
            path = run / "banks" / encoder / f"m{size}.npz"
            save_bank(
                path,
                arrays,
                {
                    "encoder": encoder,
                    "memory_episodes": size,
                    "episode_ids": episode_ids,
                    "compressor_sha256": digest,
                    "manifest_sha256": file_sha256(dataset / "manifest.json"),
                    "source_role": "memory_pool",
                    "selection_seed": int(config["seed"]),
                    "chunk_size": chunk_size,
                    "best_val_mean_dtw": checkpoint.get("best_val_mean_dtw"),
                    "layer_weights": checkpoint.get("layer_weights"),
                },
                manifest,
            )
            banks[(encoder, size)] = load_bank(path)
            print(f"{encoder} m{size}: {len(arrays['episode_id'])} entries from {episode_ids}")
    for size in sizes:
        assert_same_memory_contents(banks[("last_kv", size)], banks[("all_kv", size)])
    print("Last-KV and All-KV banks share episodes, timesteps, and action chunks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
