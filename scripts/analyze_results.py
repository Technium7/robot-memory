#!/usr/bin/env python3
"""Summarize measured LeRobot evaluations. Does not invent benchmark numbers."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.analysis import iter_eval_dirs, plot_success_rates, summarize_eval_dir, write_summary_csv  # noqa: E402
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=None)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--plot", type=Path, default=None)
    args = parser.parse_args()
    apply_default_env()
    root = args.results or results_dir()
    rows = []
    for eval_dir in iter_eval_dirs(root):
        row = summarize_eval_dir(eval_dir)
        if row is not None:
            rows.append(row)
    csv_path = args.csv or (reports_dir() / "baseline_summary.csv")
    plot_path = args.plot or (reports_dir() / "baseline_success_rates.png")
    write_summary_csv(rows, csv_path)
    plot_success_rates(rows, plot_path)
    print(f"rows {len(rows)}")
    print(f"wrote {csv_path}")
    print(f"wrote {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
