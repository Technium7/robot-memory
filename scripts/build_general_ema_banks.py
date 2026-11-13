#!/usr/bin/env python3
"""Re-embed the shared 50-episode bank with the EMA-centered general compressor.

Episode ids, action chunks, and window times stay those of the published
uncentered ``shared_m50`` bank. Only the embeddings change. Retrieval still
subtracts the checkpoint EMA mean at eval time.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.shared_memory import SHARED_EPISODES_PER_TASK, shared_bank_path  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS  # noqa: E402
from robot_memory.tasks import dataset_dir_for, episode_task  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="EMA compressor checkpoint. Defaults to compressor_ema/checkpoints/general_last_h_ema.pt",
    )
    args = parser.parse_args()
    apply_default_env()
    import torch

    from robot_memory.compressors import build_compressor, mlp_hidden_layers_from_checkpoint
    from robot_memory.features import load_episode_arrays
    from robot_memory.kv_cache import freeze_module
    from robot_memory.manifest import file_sha256, load_manifest
    from robot_memory.memory_bank import load_bank, reembed_bank, save_bank

    benchmark = results_dir() / "general_task_benchmark"
    checkpoint_path = args.checkpoint or (
        benchmark / "compressor_ema" / "checkpoints" / "general_last_h_ema.pt"
    )
    if not checkpoint_path.exists():
        raise SystemExit(f"missing EMA checkpoint {checkpoint_path}")
    reference_path = shared_bank_path(benchmark)
    if not reference_path.exists():
        raise SystemExit(f"missing reference shared bank {reference_path}")
    reference = load_bank(reference_path)
    unique = list(dict.fromkeys(reference["episode_id"]))
    expected = SHARED_EPISODES_PER_TASK * len(EVAL_TASKS)
    if len(unique) != expected:
        raise SystemExit(f"reference shared bank has {len(unique)} episodes, expected {expected}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not checkpoint.get("ema_centered"):
        raise SystemExit(f"{checkpoint_path} is not an EMA-centered checkpoint")
    if not checkpoint.get("ema_mean"):
        raise SystemExit(f"{checkpoint_path} is missing ema_mean")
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

    if not reference.get("task_id"):
        raise SystemExit("reference shared bank is missing task_id")
    episode_task_id = {}
    for episode_id, task_id in zip(reference["episode_id"], reference["task_id"], strict=True):
        task_name = str(task_id)
        previous = episode_task_id.get(episode_id)
        if previous is not None and previous != task_name:
            raise SystemExit(f"{episode_id} maps to both {previous} and {task_name}")
        episode_task_id[episode_id] = task_name
    manifests = {task: load_manifest(dataset_dir_for(task) / "manifest.json") for task in EVAL_TASKS}
    episodes = {}
    for episode_id in unique:
        task = episode_task_id[episode_id]
        dataset = dataset_dir_for(task)
        episode = load_episode_arrays(dataset, episode_id, "features_last_h")
        episode["task"] = episode_task(manifests[task], episode_id)
        episodes[episode_id] = episode
        if len(episodes) % 100 == 0:
            print(f"loaded features for {len(episodes)}/{len(unique)} episodes", flush=True)

    arrays = reembed_bank(module, checkpoint["encoder"], reference, episodes, device=args.device)
    if reference.get("task_id"):
        arrays["task_id"] = list(reference["task_id"])
    out_dir = benchmark / "compressor_ema" / "banks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "shared_m50.npz"
    digest = file_sha256(checkpoint_path)
    metadata = {
        "name": "shared_m50_ema",
        "episodes_per_task": SHARED_EPISODES_PER_TASK,
        "source_tasks": len(EVAL_TASKS),
        "n_source_episodes": expected,
        "task_filter": False,
        "reference_bank": str(reference_path),
        "compressor_sha256": digest,
        "checkpoint_sha256": digest,
        "encoder": checkpoint["encoder"],
        "ema_centered": True,
        "ema_momentum": checkpoint.get("ema_momentum"),
        "ema_mean": checkpoint.get("ema_mean"),
        "nested_prefix": True,
        "command_correction": False,
        "chunk_size": 50,
    }
    if reference.get("metadata", {}).get("per_task"):
        metadata["per_task"] = reference["metadata"]["per_task"]
    save_bank(out_path, arrays, metadata, manifests_by_task=manifests)
    summary = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": digest,
        "reference_bank": str(reference_path),
        "shared_bank": str(out_path),
        "n_source_episodes": expected,
        "n_windows": len(arrays["episode_id"]),
        "ema_centered": True,
        "ema_momentum": checkpoint.get("ema_momentum"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"wrote {out_path}: {summary['n_source_episodes']} episodes, {summary['n_windows']} windows",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
