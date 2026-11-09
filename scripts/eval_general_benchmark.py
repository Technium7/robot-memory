#!/usr/bin/env python3
"""Paired base and adaptive-steering evaluation for the frozen 35-task roster.

Smoke runs go to a separate directory. The 100-episode files are written only
for the full run, after the steering manifest exists.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS, tier_of  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402


def _smoke_tasks() -> list[str]:
    chosen = []
    for tier in ("medium", "hard", "very_hard"):
        chosen.append(next(task for task in EVAL_TASKS if tier_of(task) == tier))
    return chosen


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "general_task_benchmark.yaml")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()
    apply_default_env()
    manifest_path = results_dir() / "general_task_benchmark" / "steering_manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"missing frozen steering manifest {manifest_path}")
    steering = {row["task"]: row for row in json.loads(manifest_path.read_text())["tasks"]}
    checkpoint = args.checkpoint or (
        results_dir() / "general_task_benchmark" / "compressor" / "checkpoints" / "general_last_h.pt"
    )
    if args.smoke:
        tasks = _smoke_tasks()
        limit = 2 if args.limit is None else args.limit
        root = results_dir() / "general_task_benchmark" / "smoke"
    else:
        tasks = list(args.tasks) if args.tasks else list(EVAL_TASKS)
        limit = args.limit
        root = results_dir() / "general_task_benchmark" / "online"
    missing = [task for task in tasks if task not in steering]
    if missing:
        raise SystemExit(f"steering manifest has no exponent for {missing}")
    for task in tasks:
        alpha = float(steering[task]["alpha"])
        bank = results_dir() / "general_task_benchmark" / "banks" / task / "m300.npz"
        if not bank.exists():
            raise SystemExit(f"missing task bank {bank}")
        out = root / task
        command = [
            sys.executable,
            "scripts/eval_kv_steering.py",
            "--config",
            str(args.config),
            "--task",
            task,
            "--dataset",
            str(dataset_dir_for(task)),
            "--checkpoint",
            str(checkpoint),
            "--bank",
            str(bank),
            "--allowed-tasks",
            task,
            "--methods",
            "base",
            "last_h",
            "--memory-sizes",
            "300",
            "--gamma-power",
            f"{alpha:.8f}",
            "--example-videos",
            "0",
            "--device",
            args.device,
            "--result-dir",
            str(out),
            "--run",
            str(results_dir() / "general_task_benchmark" / "compressor"),
            "--resume-episodes",
        ]
        if limit is not None:
            command.extend(["--limit", str(limit)])
        print(" ".join(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
