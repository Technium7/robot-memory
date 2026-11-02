#!/usr/bin/env python3
"""Write the KV compression comparison report from saved metrics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402

COMMANDS = [
    "conda activate robot-memory",
    "export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl TOKENIZERS_PARALLELISM=false PYTHONPATH=src",
    "python scripts/check_environment.py --write-report",
    "python scripts/run_oracle_steering.py --schedule-compare --output results/kv_compression/baseline_steering",
    "python scripts/collect_kv_episodes.py --config configs/kv_compressor.yaml",
    "python scripts/collect_kv_episodes.py --check data/kv_push_wall/manifest.json",
    "python scripts/extract_kv_features.py --config configs/kv_compressor.yaml",
    "python scripts/train_kv_compressor.py --config configs/kv_compressor.yaml --encoder both",
    "python scripts/build_kv_memory_banks.py --config configs/kv_compressor.yaml",
    "python scripts/eval_kv_retrieval.py --config configs/kv_compressor.yaml",
    "python scripts/eval_kv_steering.py --config configs/kv_compressor.yaml --methods base oracle random last_kv all_kv --memory-sizes 10 --limit 20",
    "python scripts/eval_kv_steering.py --config configs/kv_compressor.yaml --methods last_kv all_kv --memory-sizes 1 5 10 20 50 --limit 100 --force",
    "python scripts/eval_kv_steering.py --config configs/kv_compressor.yaml --methods base oracle random --memory-sizes 10 --limit 100 --force",
    "python scripts/eval_kv_steering.py --config configs/kv_compressor.yaml --methods last_kv all_kv --memory-sizes 50 --limit 100 --example-videos 0 --schedule sqrt",
    "python scripts/eval_kv_steering.py --config configs/kv_compressor.yaml --methods last_kv all_kv --memory-sizes 50 --limit 100 --example-videos 0 --schedule early",
    "python scripts/eval_kv_steering.py --config configs/kv_compressor.yaml --methods last_kv all_kv --memory-sizes 50 --limit 100 --example-videos 0 --schedule square",
    "python scripts/report_kv_compression.py --run results/kv_compression --output reports/kv_compression",
    "python scripts/smoke_kv_pipeline.py",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    apply_default_env()
    from robot_memory.reporting import write_report

    run = args.run or (results_dir() / "kv_compression")
    output = args.output or (reports_dir() / "kv_compression")
    path = write_report(run, output, commands=COMMANDS)
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
