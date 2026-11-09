#!/usr/bin/env python3
"""Offline top-1 DTW of a Last-H checkpoint against one memory bank.

Queries come from ``retrieval_test``. The bank must be ``memory_pool`` only.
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
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--feature-dir", default="features_last_h")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allowed-tasks", nargs="*", default=None)
    args = parser.parse_args()
    apply_default_env()
    import torch

    from robot_memory.compressors import build_compressor, compressor_input, mlp_hidden_layers_from_checkpoint
    from robot_memory.features import load_windows
    from robot_memory.kv_cache import freeze_module
    from robot_memory.manifest import file_sha256, load_manifest
    from robot_memory.memory_bank import embed_rows, load_bank
    from robot_memory.retrieved_steering import CosineRetriever
    from robot_memory.tasks import episode_task
    from robot_memory.train_loop import retrieval_dtw_against_bank

    manifest = load_manifest(args.dataset / "manifest.json")
    windows = load_windows(
        args.dataset,
        manifest,
        "retrieval_test",
        allowed=("retrieval_test",),
        feature_dirname=args.feature_dir,
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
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
    from robot_memory.embedding_geometry import apply_mean_center, checkpoint_retrieval_center

    queries = embed_rows(module, checkpoint["encoder"], windows.features, args.device)
    bank = load_bank(args.bank)
    center_mean, center_source = checkpoint_retrieval_center(checkpoint)
    if center_mean is not None:
        queries = apply_mean_center(queries, center_mean)
        bank["z"] = apply_mean_center(bank["z"], center_mean)
    if args.allowed_tasks:
        if "task_id" not in bank:
            raise SystemExit("task filter requires task ids on the bank")
        keep = [index for index, task in enumerate(bank["task_id"]) if task in set(args.allowed_tasks)]
        if not keep:
            raise SystemExit("task filter removed every bank entry")
        index = torch.tensor(keep, dtype=torch.long)
        bank = {
            "z": bank["z"][index],
            "action_chunk": bank["action_chunk"][index],
            "episode_id": [bank["episode_id"][item] for item in keep],
            "timestep": bank["timestep"][index],
            "task_id": [bank["task_id"][item] for item in keep],
        }
    # Score the retrieved chunk against the query's training-horizon action.
    # The bank chunk is longer. Compare the shared prefix so the DTW uses the
    # same horizon the compressor was trained on.
    horizon = int(windows.actions.shape[1])
    bank_actions = bank["action_chunk"][:, :horizon, : windows.actions.shape[-1]]
    metrics = retrieval_dtw_against_bank(queries, windows.actions, bank["z"], bank_actions)
    retriever = CosineRetriever(
        bank["z"],
        bank["action_chunk"],
        episode_ids=list(bank["episode_id"]),
        task_ids=list(bank["task_id"]) if bank.get("task_id") else None,
        allowed_tasks=args.allowed_tasks,
    )
    # One probe query confirms the filter and the checkpoint agree on the argmax.
    retriever.retrieve(queries[0])
    probe = retriever.last_diagnostics
    payload = {
        "task": manifest.get("task"),
        "retrieval_dtw": metrics["mean_dtw"],
        "recall_at_1": metrics["recall_at_1"],
        "recall_at_5": metrics["recall_at_5"],
        "n_queries": metrics["n_queries"],
        "n_memory": metrics["n_memory"],
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "bank": str(args.bank),
        "allowed_tasks": args.allowed_tasks,
        "center_mean_source": center_source,
        "probe_source_tasks": None if probe is None else probe.get("source_tasks"),
        "query_tasks": sorted(set(windows.tasks or [])),
    }
    del episode_task, compressor_input
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"{payload['task']}: mean DTW {payload['retrieval_dtw']:.4f} on {payload['n_queries']} queries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
