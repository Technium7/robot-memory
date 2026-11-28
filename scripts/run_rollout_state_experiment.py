#!/usr/bin/env python3
"""Collect rollout queries, train S1-S3, evaluate them online, and write the report."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def _run(script: str, args: list[str]) -> None:
    command = [PYTHON, str(ROOT / "scripts" / script), *args]
    print(" ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-collect", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-online", action="store_true")
    args = parser.parse_args()
    task_args = [] if not args.tasks else ["--tasks", *args.tasks]
    if not args.skip_collect:
        _run(
            "collect_rollout_queries.py",
            ["--device", args.device, "--episodes", str(args.episodes), *task_args],
        )
    if not args.skip_train:
        _run("train_rollout_selector.py", ["--device", args.device])
    if not args.skip_online:
        import json

        sys.path.insert(0, str(ROOT / "src"))
        from robot_memory.heldout import DIAGNOSTIC_TASKS
        from robot_memory.paths import results_dir

        best = json.loads((results_dir() / "rollout_state_retrieval" / "selector" / "best.json").read_text())
        for method, payload in best.items():
            if payload.get("skipped") or "path" not in payload:
                print(f"skip online {method}", flush=True)
                continue
            _run(
                "eval_intent_retrieval.py",
                [
                    "--device",
                    args.device,
                    "--arms",
                    "SEL",
                    "--tasks",
                    *DIAGNOSTIC_TASKS,
                    "--limit",
                    "30",
                    "--offset",
                    "0",
                    "--output",
                    str(results_dir() / "rollout_state_retrieval" / "online" / method),
                    "--selector-checkpoint",
                    payload["path"],
                ],
            )
    _run("report_rollout_state.py", [])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
