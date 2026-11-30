#!/usr/bin/env python3
"""Rerun the unsteered replan-20 baseline, then the diagnostic K3 comparison.

The second stage starts only after the baseline process exits 0. Both stages
use one GPU, one after the other.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path("/home/pqe-gandalf/miniforge3/envs/robot-memory/bin/python")


def _run(args: list[str]) -> int:
    print("RUN " + " ".join(args), flush=True)
    completed = subprocess.run([str(PYTHON), "-u", *args], cwd=ROOT)
    print(f"EXIT {completed.returncode} {args[0]}", flush=True)
    return int(completed.returncode)


def main() -> int:
    baseline = _run(["scripts/eval_matched_baseline.py", "--compare-b20", "--write-report"])
    if baseline != 0:
        return baseline
    return _run(
        [
            "scripts/eval_autonomous_memory.py",
            "--plan",
            "results/autonomous_continual_learning/banks/diagnostic_plan.json",
            "--quality",
            "results/autonomous_continual_learning/banks/diagnostic_quality.json",
            "--autonomous-bank",
            "results/autonomous_continual_learning/banks/diagnostic_success.npz",
            "--output",
            "results/autonomous_continual_learning/diagnostic_expert_vs_autonomous",
            "--report",
            "reports/autonomous_continual_learning/diagnostic_expert_vs_autonomous.md",
            "--matched-baseline",
            "results/autonomous_continual_learning/matched_baseline",
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
