#!/usr/bin/env python3
"""Write the Last-H upper-bound and InfoNCE comparison."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.bounds_report import write_bounds_report  # noqa: E402
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=None)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    apply_default_env()
    run = args.run or (results_dir() / "kv_compression" / "upper_bound")
    baseline = args.baseline or (results_dir() / "kv_compression" / "topk" / "last_h_m50_k1_top1.json")
    output = args.output or (reports_dir() / "last_h_bounds.md")
    path = write_bounds_report(run, output, baseline_path=baseline)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
