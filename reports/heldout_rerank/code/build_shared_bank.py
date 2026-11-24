#!/usr/bin/env python3
"""Re-embed the published shared 50-episode bank with any compressor checkpoint.

Same procedure as ``compare_cross_task_compressor.build_bank``: keep the published bank's
episodes, timesteps, and action chunks, and recompute every embedding from the stored
``features_last_h`` with the given checkpoint. Writes ``<out>`` (an .npz bank).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    apply_default_env()
    import torch

    from robot_memory.compressors import build_compressor, mlp_hidden_layers_from_checkpoint
    from robot_memory.features import load_episode_arrays
    from robot_memory.kv_cache import freeze_module
    from robot_memory.manifest import file_sha256, load_manifest
    from robot_memory.memory_bank import load_bank, reembed_bank, save_bank
    from robot_memory.shared_memory import SHARED_EPISODES_PER_TASK, shared_bank_path
    from robot_memory.tasks import dataset_dir_for, episode_task

    if args.out.exists():
        print(f"reuse {args.out}")
        return 0
    benchmark = results_dir() / "general_task_benchmark"
    reference = load_bank(shared_bank_path(benchmark))
    unique = list(dict.fromkeys(reference["episode_id"]))
    expected = SHARED_EPISODES_PER_TASK * len(EVAL_TASKS)
    if len(unique) != expected or not reference.get("task_id"):
        raise SystemExit("the published shared bank is not the 35 x 50 bank")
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
    task_of = {str(e): str(t) for e, t in zip(reference["episode_id"], reference["task_id"], strict=True)}
    manifests = {task: load_manifest(dataset_dir_for(task) / "manifest.json") for task in EVAL_TASKS}
    episodes = {}
    for episode_id in unique:
        task = task_of[episode_id]
        episode = load_episode_arrays(dataset_dir_for(task), episode_id, "features_last_h")
        episode["task"] = episode_task(manifests[task], episode_id)
        episodes[episode_id] = episode
    arrays = reembed_bank(module, checkpoint["encoder"], reference, episodes, device=args.device)
    arrays["task_id"] = list(reference["task_id"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_bank(
        args.out,
        arrays,
        {
            "name": f"shared_m50_{args.checkpoint.stem}",
            "episodes_per_task": SHARED_EPISODES_PER_TASK,
            "source_tasks": len(EVAL_TASKS),
            "n_source_episodes": expected,
            "task_filter": False,
            "reference_bank": str(shared_bank_path(benchmark)),
            "compressor_path": str(args.checkpoint),
            "compressor_sha256": file_sha256(args.checkpoint),
            "encoder": checkpoint["encoder"],
            "objective": checkpoint.get("objective"),
            "ema_centered": bool(checkpoint.get("ema_centered")),
            "ema_momentum": checkpoint.get("ema_momentum"),
            "ema_mean": checkpoint.get("ema_mean"),
            "nested_prefix": True,
            "command_correction": False,
            "chunk_size": 50,
        },
        manifests_by_task=manifests,
    )
    print(f"wrote {args.out}: {expected} episodes, {len(arrays['episode_id'])} windows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
