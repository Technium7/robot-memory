#!/usr/bin/env python3
"""Paired base and steered evaluation for the frozen 35-task roster.

Default memory is the shared bank of 50 episodes from each evaluation task.
Default steering is ``p = min(r, 0.05)`` from ``steering_exponent``, using the
calibration success rate. A zero exponent is the constant schedule. Smoke runs
go to a separate directory.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.adaptive_steering import steering_exponent  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.shared_memory import SHARED_EPISODES_PER_TASK, ensure_shared_bank  # noqa: E402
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
    bank = ensure_shared_bank(results_dir() / "general_task_benchmark")
    if args.smoke:
        tasks = _smoke_tasks()
        limit = 2 if args.limit is None else args.limit
        root = results_dir() / "general_task_benchmark" / "smoke_shared_m50"
    else:
        tasks = list(args.tasks) if args.tasks else list(EVAL_TASKS)
        limit = args.limit
        root = results_dir() / "general_task_benchmark" / "online_shared_m50"
    missing = [task for task in tasks if task not in steering]
    if missing:
        raise SystemExit(f"steering manifest has no calibration rate for {missing}")
    for task in tasks:
        rate = float(steering[task]["p_calibration"])
        alpha = steering_exponent(rate)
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
            "--methods",
            "base",
            "last_h",
            "--memory-sizes",
            str(SHARED_EPISODES_PER_TASK),
            *(["--schedule", "constant"] if alpha <= 0.0 else ["--gamma-power", f"{alpha:.8f}"]),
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
