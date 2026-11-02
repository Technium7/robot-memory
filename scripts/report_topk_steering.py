#!/usr/bin/env python3
"""Write reports/topk_steering.md from saved Top-K steering JSON."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.topk_report import write_topk_report  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    apply_default_env()
    result_dir = args.run or (results_dir() / "kv_compression" / "topk")
    output = args.output or (reports_dir() / "topk_steering.md")
    path = write_topk_report(result_dir, output)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
