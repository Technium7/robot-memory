#!/usr/bin/env python3
"""Write the few-shot continual-memory report from recorded episodes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.continual_report import (  # noqa: E402
    write_adaptive_shortlist_report,
    write_few_shot_report,
    write_small_bank_report,
)
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--kind", choices=("few-shot", "small-bank"), default="few-shot")
    args = parser.parse_args()
    apply_default_env()
    result_root = args.results or (results_dir() / "continual_memory_learning" / "few_shot")
    if args.kind == "small-bank":
        report_root = reports_dir() / "continual_memory_learning"
        small = args.report or (report_root / "small_bank_retrieval.md")
        adaptive = report_root / "adaptive_shortlist.md"
        write_small_bank_report(result_root, small)
        write_adaptive_shortlist_report(result_root, adaptive)
        print(small)
        print(adaptive)
        return 0
    report = args.report or (reports_dir() / "continual_memory_learning" / "few_shot_memory_scaling.md")
    write_few_shot_report(result_root, report)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
