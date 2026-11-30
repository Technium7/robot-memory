#!/usr/bin/env python3
"""Synchronous 20-step replanning: base SmolVLA versus a 25-step steering mask.

Both arms execute 20 actions and then replan. The steered arm retrieves a
50-step chunk and applies the memory prior only to the first 25 steps.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS  # noqa: E402

COMPARE = ROOT / "results" / "general_task_benchmark" / "sync20_mask25"
ONLINE = 100
LABELS = ("base_a20", "last_h_m50_a20_s25")


def _lines(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text().splitlines() if line.strip())


def _complete(task: str, label: str) -> bool:
    summary_path = COMPARE / task / f"{label}.json"
    logged = _lines(COMPARE / task / f"{label}.jsonl")
    if logged < ONLINE or not summary_path.exists():
        return False
    summary = json.loads(summary_path.read_text())
    return (
        int(summary.get("n_episodes") or 0) == ONLINE
        and logged == ONLINE
        and int(summary.get("n_action_steps") or 0) == 20
    )


def main() -> int:
    apply_default_env()
    manifest = json.loads(
        (ROOT / "results" / "general_task_benchmark" / "steering_manifest.json").read_text()
    )
    rates = {row["task"]: float(row["p_calibration"]) for row in manifest["tasks"]}
    missing = [task for task in EVAL_TASKS if task not in rates]
    if missing:
        raise SystemExit(f"steering manifest is missing {missing}")
    env = os.environ.copy()
    env["SLURM_JOB_ID"] = env.get("SLURM_JOB_ID", "sync20-mask25")
    env["PYTHONUNBUFFERED"] = "1"
    for index, task in enumerate(EVAL_TASKS, start=1):
        if all(_complete(task, label) for label in LABELS):
            print(f"[{index}/35] skip {task}", flush=True)
            continue
        command = [
            sys.executable,
            "scripts/eval_kv_steering.py",
            "--config",
            "configs/general_task_benchmark.yaml",
            "--task",
            task,
            "--checkpoint",
            "results/general_task_benchmark/compressor/checkpoints/general_last_h.pt",
            "--bank",
            "results/general_task_benchmark/banks/shared_m50.npz",
            "--methods",
            "base",
            "last_h",
            "--memory-sizes",
            "50",
            "--success-rate",
            f"{rates[task]:.8f}",
            "--example-videos",
            "0",
            "--device",
            "cuda",
            "--n-action-steps",
            "20",
            "--steer-steps",
            "25",
            "--result-dir",
            str(COMPARE / task),
            "--run",
            "results/general_task_benchmark/compressor",
            "--resume-episodes",
            "--force",
        ]
        print(f"[{index}/35] start {task} base_a20 vs last_h_m50_a20_s25", flush=True)
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        print(f"[{index}/35] done {task}", flush=True)
    print("ALL_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
