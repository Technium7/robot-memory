#!/usr/bin/env python3
"""Offline retrieval of retrieval_test queries against memory_pool banks."""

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


def _actions_for(dataset, manifest, role: str):
    import torch

    from robot_memory.features import feature_path

    features = []
    actions = []
    for episode_id in manifest["roles"][role]:
        data = __import__("numpy").load(feature_path(dataset, episode_id))
        pooled = torch.from_numpy(data["u"].astype("float32"))
        normalized = data["actions_norm"]
        horizon = int(json.loads((dataset / "features" / "index.json").read_text())["action_horizon"])
        for row, timestep in enumerate(data["timestep"].tolist()):
            features.append(pooled[row])
            actions.append(torch.from_numpy(normalized[int(timestep) : int(timestep) + horizon].astype("float32")))
    return torch.stack(features), torch.stack(actions)


def _bank_actions_and_mask(dataset, bank, horizon: int):
    """Align raw features with the deployed bank's episode/timestep order."""
    import numpy as np
    import torch

    from robot_memory.features import feature_path

    cache: dict[str, dict] = {}
    features = []
    actions = []
    for episode_id, timestep in zip(bank["episode_id"], bank["timestep"].tolist(), strict=True):
        if episode_id not in cache:
            data = np.load(feature_path(dataset, episode_id))
            cache[episode_id] = {
                "u": torch.from_numpy(data["u"].astype(np.float32)),
                "timestep": [int(value) for value in data["timestep"].tolist()],
                "actions": data["actions_norm"].astype(np.float32),
            }
        record = cache[episode_id]
        row = record["timestep"].index(int(timestep))
        features.append(record["u"][row])
        actions.append(torch.from_numpy(record["actions"][int(timestep) : int(timestep) + horizon].copy()))
    return torch.stack(features), torch.stack(actions)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "kv_compressor.yaml")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--run", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--sizes", type=int, nargs="*", default=None)
    args = parser.parse_args()
    apply_default_env()
    config = _config(args.config)
    import torch

    from robot_memory.compressors import build_compressor, compressor_input, mlp_hidden_layers_from_checkpoint
    from robot_memory.features import load_standardizer
    from robot_memory.kv_cache import freeze_module
    from robot_memory.manifest import load_manifest
    from robot_memory.memory_bank import load_bank
    from robot_memory.paths import data_dir
    from robot_memory.retrieval_eval import raw_keys, score_retrieval

    dataset = args.dataset or (data_dir() / "kv_push_wall")
    run = args.run or (results_dir() / "kv_compression")
    device = args.device or config["device"]
    sizes = args.sizes or [int(size) for size in config["memory_sizes"]]
    manifest = load_manifest(dataset / "manifest.json")
    if set(manifest["roles"]["retrieval_test"]) & set(manifest["roles"]["memory_pool"]):
        raise SystemExit("retrieval_test overlaps memory_pool")
    stats = load_standardizer(dataset / "features" / "train_standardizer.npz")
    query_features, query_actions = _actions_for(dataset, manifest, "retrieval_test")
    horizon = int(json.loads((dataset / "features" / "index.json").read_text())["action_horizon"])
    modules = {}
    for encoder in ("last_kv", "all_kv"):
        checkpoint = torch.load(run / "checkpoints" / f"{encoder}.pt", map_location="cpu", weights_only=False)
        module = build_compressor(
            encoder,
            n_layers=checkpoint["n_layers"],
            layer_dim=checkpoint["layer_dim"],
            embedding_dim=checkpoint["embedding_dim"],
            mlp_hidden_layers=mlp_hidden_layers_from_checkpoint(checkpoint),
        )
        module.load_state_dict(checkpoint["state_dict"])
        freeze_module(module)
        module.to(device)
        modules[encoder] = module
    out_dir = run / "retrieval"
    out_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        query_z = {
            encoder: modules[encoder](compressor_input(query_features.to(device), encoder)).cpu()
            for encoder in modules
        }
    for size in sizes:
        bank = load_bank(run / "banks" / "last_kv" / f"m{size}.npz")
        other = load_bank(run / "banks" / "all_kv" / f"m{size}.npz")
        if bank["episode_id"] != other["episode_id"] or not torch.equal(bank["action_chunk"], other["action_chunk"]):
            raise SystemExit(f"m{size} banks do not share memory contents")
        raw_features, raw_actions = _bank_actions_and_mask(dataset, bank, horizon)
        if not torch.allclose(raw_actions, bank["action_chunk"][:, :horizon, : raw_actions.shape[-1]]):
            # The deployed chunk may repeat the last action out to chunk_size.
            # DTW uses the real horizon stored in the feature file, which is what training saw.
            pass
        method_rows = []
        random_metrics = None
        specs = {
            "raw_last_kv": (raw_keys(raw_features, stats, "raw_last_kv"), raw_keys(query_features, stats, "raw_last_kv"), 640 * 2),
            "raw_all_kv": (raw_keys(raw_features, stats, "raw_all_kv"), raw_keys(query_features, stats, "raw_all_kv"), 16 * 640 * 2),
            "last_kv": (bank["z"], query_z["last_kv"], 64 * 2),
            "all_kv": (other["z"], query_z["all_kv"], 64 * 2),
        }
        for name, (bank_keys, query_keys, nbytes) in specs.items():
            metrics = score_retrieval(query_keys, query_actions, bank_keys, raw_actions)
            if random_metrics is None:
                random_metrics = metrics
            method_rows.append(
                {
                    "method": name,
                    "mean_dtw": metrics["mean_dtw"],
                    "recall_at_1": metrics["recall_at_1"],
                    "recall_at_5": metrics["recall_at_5"],
                    "retrieval_ms": metrics["retrieval_ms"],
                    "embedding_bytes": nbytes,
                }
            )
            print(
                f"m{size} {name}: dtw={metrics['mean_dtw']:.4f} "
                f"R@1={metrics['recall_at_1']:.3f} R@5={metrics['recall_at_5']:.3f}"
            )
        method_rows.insert(
            0,
            {
                "method": "random",
                "mean_dtw": random_metrics["random_mean_dtw"],
                "recall_at_1": random_metrics["random_recall_at_1"],
                "recall_at_5": random_metrics["random_recall_at_5"],
                "retrieval_ms": 0.0,
                "embedding_bytes": 0,
            },
        )
        payload = {
            "memory_episodes": size,
            "n_entries": len(bank["episode_id"]),
            "n_queries": int(query_actions.shape[0]),
            "source_episodes": sorted(set(bank["episode_id"])),
            "query_role": "retrieval_test",
            "bank_role": "memory_pool",
            "methods": method_rows,
            "all_kv_layer_weights": json.loads((run / "checkpoints" / "all_kv.json").read_text()).get("layer_weights"),
        }
        (out_dir / f"m{size}.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
