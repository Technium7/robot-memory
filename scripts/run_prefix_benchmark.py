#!/usr/bin/env python3
"""Collect prefix features, train the shared compressor, and run held-out steering.

Camera images are not stored. Each finished phase is recorded so a stopped run
can continue from the next phase. Collection, calibration, and evaluation are
also resumable inside their own phases.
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


def _run(command: list[str]) -> None:
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    apply_default_env()
    status_path = results_dir() / "general_task_benchmark" / "pipeline_status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {"completed": []}
    completed = set(status.get("completed") or [])
    python = sys.executable
    phases = [
        (
            "collect",
            [
                python,
                "scripts/orchestrate_general_data.py",
                "--prefix-only",
                "--batch-size",
                str(args.batch_size),
            ],
        ),
        (
            "train",
            [python, "scripts/train_general_compressor.py", "--device", args.device],
        ),
        (
            "banks",
            [python, "scripts/build_general_memory_banks.py", "--device", args.device],
        ),
        (
            "calibrate",
            [python, "scripts/calibrate_general_steering.py", "--device", args.device],
        ),
        (
            "eval",
            [python, "scripts/eval_general_benchmark.py", "--device", args.device],
        ),
        (
            "report",
            [python, "scripts/report_general_benchmark.py"],
        ),
    ]
    for name, command in phases:
        if name in completed:
            print(f"skip {name}", flush=True)
            continue
        _run(command)
        completed.add(name)
        status["completed"] = [phase for phase, _command in phases if phase in completed]
        status_path.write_text(json.dumps(status, indent=2) + "\n")
        print(f"completed {name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
