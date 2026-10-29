#!/usr/bin/env python3
"""Reset one Meta-World task under several seeds and record exposed positions."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env  # noqa: E402
from robot_memory.scene import write_probe  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--seeds", required=True, help="Comma-separated reset seeds")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    apply_default_env()
    seeds = [int(part) for part in args.seeds.split(",") if part]
    payload = write_probe(Path(args.output), args.task, seeds)
    print(
        f"task={payload['task']} positions_vary_with_seed={payload['positions_vary_with_seed']} "
        f"wrote {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
