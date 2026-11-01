#!/usr/bin/env python3
"""End-to-end smoke test on a handful of push-wall episodes.

This uses the same commands as the full run, with tiny splits, a short
training budget, and one online episode.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
DATASET = ROOT / "data" / "kv_push_wall_smoke"
RUN = ROOT / "results" / "kv_compression_smoke"


def _run(args: list[str]) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    env.setdefault("MUJOCO_GL", "egl")
    env.setdefault("PYOPENGL_PLATFORM", "egl")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
    print("+", " ".join(args), flush=True)
    subprocess.check_call(args, cwd=ROOT, env=env)


def main() -> int:
    import shutil

    shutil.rmtree(DATASET, ignore_errors=True)
    shutil.rmtree(RUN, ignore_errors=True)
    shutil.rmtree(ROOT / "reports" / "kv_compression_smoke", ignore_errors=True)
    _run(
        [
            PYTHON,
            "scripts/collect_kv_episodes.py",
            "--output",
            str(DATASET),
            "--train",
            "2",
            "--val",
            "2",
            "--test",
            "1",
            "--memory",
            "2",
            "--online",
            "1",
            "--max-attempts",
            "30",
        ]
    )
    _run([PYTHON, "scripts/collect_kv_episodes.py", "--check", str(DATASET / "manifest.json")])
    _run(
        [
            PYTHON,
            "scripts/extract_kv_features.py",
            "--dataset",
            str(DATASET),
            "--batch-size",
            "2",
        ]
    )
    _run(
        [
            PYTHON,
            "scripts/train_kv_compressor.py",
            "--dataset",
            str(DATASET),
            "--output",
            str(RUN),
            "--encoder",
            "both",
            "--max-epochs",
            "3",
            "--sweep-epochs",
            "1",
            "--batch-size",
            "8",
        ]
    )
    _run(
        [
            PYTHON,
            "scripts/build_kv_memory_banks.py",
            "--dataset",
            str(DATASET),
            "--run",
            str(RUN),
            "--sizes",
            "1",
            "2",
        ]
    )
    _run(
        [
            PYTHON,
            "scripts/eval_kv_retrieval.py",
            "--dataset",
            str(DATASET),
            "--run",
            str(RUN),
            "--sizes",
            "1",
            "2",
        ]
    )
    _run(
        [
            PYTHON,
            "scripts/eval_kv_steering.py",
            "--dataset",
            str(DATASET),
            "--run",
            str(RUN),
            "--methods",
            "base",
            "oracle",
            "random",
            "last_kv",
            "all_kv",
            "--memory-sizes",
            "2",
            "--limit",
            "1",
            "--example-videos",
            "0",
        ]
    )
    _run(
        [
            PYTHON,
            "scripts/report_kv_compression.py",
            "--run",
            str(RUN),
            "--output",
            str(ROOT / "reports" / "kv_compression_smoke"),
        ]
    )
    print("smoke pipeline finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
