#!/usr/bin/env python3
"""Train a compressor with 10 evaluation tasks held out and compare steering.

The published compressor is trained on all 50 tasks. This run drops 10 tasks
drawn from the 35 evaluation tasks (seed 42) and keeps the other 40. The
published checkpoint is not overwritten.

Comparison uses the published protocol for those tasks: the same 100 online
episodes, the same per-task 300-episode memory contents, and the same
calibration success rate. Only the compressor embeddings change. Base
rollouts are copied from the published files because they do not use the
compressor.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.task_roster import ALL_TASKS, EVAL_TASKS, tier_of  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402

HOLDOUT_COUNT = 10
HOLDOUT_SEED = 42


def holdout_root() -> Path:
    return results_dir() / "general_task_benchmark" / "compressor_holdout10"


def choose_holdout(seed: int = HOLDOUT_SEED) -> list[str]:
    chosen = random.Random(seed).sample(list(EVAL_TASKS), HOLDOUT_COUNT)
    return sorted(chosen)


def write_selection(path: Path, held_out: list[str]) -> dict:
    train_tasks = [task for task in ALL_TASKS if task not in set(held_out)]
    payload = {
        "seed": HOLDOUT_SEED,
        "n_held_out": len(held_out),
        "sampled_from": "evaluation tasks",
        "held_out": held_out,
        "held_out_tiers": {task: tier_of(task) for task in held_out},
        "train_tasks": train_tasks,
        "n_train_tasks": len(train_tasks),
        "note": (
            "Held-out tasks are absent from compressor updates and from checkpoint "
            "selection. Their memory-bank episodes and online scenes stay the published ones."
        ),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def train(selection: dict, device: str) -> None:
    output = holdout_root() / "compressor"
    checkpoint = output / "checkpoints" / "general_last_h.pt"
    if checkpoint.exists():
        print(f"reuse {checkpoint}", flush=True)
        return
    command = [
        sys.executable,
        "scripts/train_general_compressor.py",
        "--output",
        str(output),
        "--device",
        device,
        "--tasks",
        *selection["train_tasks"],
    ]
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def reembed(held_out: list[str], device: str) -> None:
    import torch

    from robot_memory.compressors import build_compressor, mlp_hidden_layers_from_checkpoint
    from robot_memory.features import load_episode_arrays
    from robot_memory.kv_cache import freeze_module
    from robot_memory.manifest import file_sha256, load_manifest
    from robot_memory.memory_bank import load_bank, reembed_bank, save_bank

    benchmark = results_dir() / "general_task_benchmark"
    checkpoint_path = holdout_root() / "compressor" / "checkpoints" / "general_last_h.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    module = build_compressor(
        checkpoint["encoder"],
        n_layers=checkpoint["n_layers"],
        layer_dim=checkpoint["layer_dim"],
        embedding_dim=checkpoint["embedding_dim"],
        mlp_hidden_layers=mlp_hidden_layers_from_checkpoint(checkpoint),
    )
    module.load_state_dict(checkpoint["state_dict"])
    freeze_module(module)
    module.to(device)
    digest = file_sha256(checkpoint_path)
    for task in held_out:
        reference_path = benchmark / "banks" / task / "m300.npz"
        out_path = holdout_root() / "banks" / task / "m300.npz"
        if out_path.exists():
            print(f"reuse {out_path}", flush=True)
            continue
        if not reference_path.exists():
            raise SystemExit(f"missing published bank {reference_path}")
        reference = load_bank(reference_path)
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        episodes = {}
        for episode_id in dict.fromkeys(reference["episode_id"]):
            episodes[episode_id] = load_episode_arrays(dataset_dir_for(task), episode_id, "features_last_h")
        arrays = reembed_bank(module, checkpoint["encoder"], reference, episodes, device=device)
        metadata = {
            "name": f"{task}_m300_holdout10",
            "reference_bank": str(reference_path),
            "compressor_sha256": digest,
            "encoder": checkpoint["encoder"],
            "task_filter": True,
            "nested_prefix": True,
            "command_correction": False,
            "chunk_size": 50,
        }
        save_bank(out_path, arrays, metadata, manifest=manifest)
        print(f"wrote {out_path}: {len(set(arrays['episode_id']))} episodes", flush=True)


def evaluate(held_out: list[str], device: str) -> None:
    benchmark = results_dir() / "general_task_benchmark"
    steering = {
        row["task"]: row
        for row in json.loads((benchmark / "steering_manifest.json").read_text())["tasks"]
    }
    checkpoint = holdout_root() / "compressor" / "checkpoints" / "general_last_h.pt"
    run = holdout_root() / "compressor"
    for task in held_out:
        out = holdout_root() / "online" / task
        done = out / "last_h_m300.json"
        if done.exists():
            print(f"skip eval {task}", flush=True)
            continue
        rate = float(steering[task]["p_calibration"])
        command = [
            sys.executable,
            "scripts/eval_kv_steering.py",
            "--config",
            str(ROOT / "configs" / "general_task_benchmark.yaml"),
            "--task",
            task,
            "--dataset",
            str(dataset_dir_for(task)),
            "--checkpoint",
            str(checkpoint),
            "--bank",
            str(holdout_root() / "banks" / task / "m300.npz"),
            "--methods",
            "last_h",
            "--memory-sizes",
            "300",
            "--success-rate",
            f"{rate:.8f}",
            "--example-videos",
            "0",
            "--device",
            device,
            "--result-dir",
            str(out),
            "--run",
            str(run),
            "--resume-episodes",
        ]
        print(" ".join(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)


def _rate(path: Path) -> dict:
    payload = json.loads(path.read_text())
    return {
        "n_success": int(payload["n_success"]),
        "n_episodes": int(payload["n_episodes"]),
        "success_rate": float(payload["success_rate"]),
    }


def write_report(held_out: list[str]) -> Path:
    benchmark = results_dir() / "general_task_benchmark"
    rows = []
    for task in held_out:
        base = _rate(benchmark / "online" / task / "base.json")
        default = _rate(benchmark / "online" / task / "last_h_m300.json")
        held = _rate(holdout_root() / "online" / task / "last_h_m300.json")
        rows.append(
            {
                "task": task,
                "tier": tier_of(task),
                "base": base,
                "default_steered": default,
                "holdout_steered": held,
                "default_minus_base": default["success_rate"] - base["success_rate"],
                "holdout_minus_base": held["success_rate"] - base["success_rate"],
                "holdout_minus_default": held["success_rate"] - default["success_rate"],
            }
        )
    summary = {
        "held_out": held_out,
        "seed": HOLDOUT_SEED,
        "tasks": rows,
        "macro_default_steered": sum(row["default_steered"]["success_rate"] for row in rows) / len(rows),
        "macro_holdout_steered": sum(row["holdout_steered"]["success_rate"] for row in rows) / len(rows),
        "macro_default_improvement": sum(row["default_minus_base"] for row in rows) / len(rows),
        "macro_holdout_improvement": sum(row["holdout_minus_base"] for row in rows) / len(rows),
    }
    out_json = holdout_root() / "comparison.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    lines = [
        "# Compressor task holdout",
        "",
        "The published compressor is trained on all 50 tasks. This compressor is trained on the other 40.",
        "The 10 held-out tasks are a seed-42 sample of the 35 evaluation tasks.",
        "Steered rates use the same 100 online episodes, the same 300 memory episodes, and the same calibration rate.",
        "Memory embeddings were recomputed with the holdout compressor.",
        "",
        "| Task | Tier | Base | Default steered | Holdout steered | Default gain | Holdout gain | Holdout − default |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        base = row["base"]
        default = row["default_steered"]
        held = row["holdout_steered"]
        lines.append(
            f"| `{row['task']}` | {row['tier']} | "
            f"{base['n_success']}/{base['n_episodes']} | "
            f"{default['n_success']}/{default['n_episodes']} | "
            f"{held['n_success']}/{held['n_episodes']} | "
            f"{row['default_minus_base']:+.3f} | {row['holdout_minus_base']:+.3f} | "
            f"{row['holdout_minus_default']:+.3f} |"
        )
    lines.extend(
        [
            "",
            f"Macro steered rate: default {summary['macro_default_steered']:.3f}, holdout {summary['macro_holdout_steered']:.3f}.",
            f"Macro gain over base: default {summary['macro_default_improvement']:+.3f}, holdout {summary['macro_holdout_improvement']:+.3f}.",
            "",
        ]
    )
    report = reports_dir() / "general_task_benchmark" / "compressor_holdout10.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n")
    print(report.read_text(), flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stage", choices=("all", "train", "eval", "report"), default="all")
    args = parser.parse_args()
    apply_default_env()
    selection_path = holdout_root() / "selection.json"
    if selection_path.exists():
        selection = json.loads(selection_path.read_text())
        held_out = list(selection["held_out"])
    else:
        held_out = choose_holdout()
        selection = write_selection(selection_path, held_out)
    print("held out:", ", ".join(held_out), flush=True)
    if args.stage in {"all", "train"}:
        train(selection, args.device)
    if args.stage in {"all", "eval"}:
        reembed(held_out, args.device)
        evaluate(held_out, args.device)
    if args.stage in {"all", "report"}:
        write_report(held_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
