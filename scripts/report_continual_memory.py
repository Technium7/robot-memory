#!/usr/bin/env python3
"""Write the few-shot continual-memory report from recorded episodes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.continual_report import write_few_shot_report  # noqa: E402
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    apply_default_env()
    result_root = args.results or (results_dir() / "continual_memory_learning" / "few_shot")
    report = args.report or (reports_dir() / "continual_memory_learning" / "few_shot_memory_scaling.md")
    write_few_shot_report(result_root, report)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
