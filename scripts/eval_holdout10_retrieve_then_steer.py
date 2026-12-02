#!/usr/bin/env python3
"""Fixed-bank Retrieve-then-Steer on the 10 compressor-held-out tasks.

Ports retrieval + intermediate sampler initialization from
https://github.com/ZJC25127/Retrieve-then-Steer (commit c65a25f8). Memory
episodes are the same nested seed-0 expert prefixes used for Last-H K3.
This is RtS-fixed-bank, not a reproduction of the published online VLAC system.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.linear_projections import DEFAULT_PROJECTION_WIDTH  # noqa: E402
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.retrieve_then_steer import UPSTREAM_COMMIT, UPSTREAM_DEFAULTS  # noqa: E402
from eval_ema_holdout10_one_memory import _held_out  # noqa: E402
from run_ema_compressor_task_holdout import holdout_root  # noqa: E402

PROTOCOL = "holdout10-retrieve-then-steer"


def _output() -> Path:
    return results_dir() / "general_task_benchmark" / "holdout10_retrieve_then_steer"


def write_stub_report() -> Path:
    report = reports_dir() / "general_task_benchmark" / "holdout10_retrieve_then_steer.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        "# Holdout Retrieve-then-Steer (fixed expert bank)\n\n"
        "Primary comparison is not complete. The ported components live in "
        "`src/robot_memory/retrieve_then_steer.py` from upstream commit "
        f"`{UPSTREAM_COMMIT}`.\n\n"
        "| Task | Base A20 | Our E10 | RtS E10 | Our E50 | RtS E50 |\n"
        "|---|---:|---:|---:|---:|---:|\n"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mode", choices=("report", "smoke", "eval"), default="report")
    args = parser.parse_args()
    apply_default_env()
    output = _output()
    output.mkdir(parents=True, exist_ok=True)
    (output / "upstream_provenance.json").write_text(
        json.dumps(
            {
                "repository": "https://github.com/ZJC25127/Retrieve-then-Steer",
                "commit": UPSTREAM_COMMIT,
                "paper": "https://arxiv.org/abs/2605.10094",
                "label": "RtS-fixed-bank",
                "defaults": UPSTREAM_DEFAULTS,
                "held_out": _held_out(),
                "default_encoder": f"pca{DEFAULT_PROJECTION_WIDTH}",
                "memory": "nested same-task prefixes, not shared 35-task bank",
                "limitation": (
                    "Fixed expert memory; no online insertion; no VLAC critic. "
                    "Not a reproduction of the complete published system."
                ),
            },
            indent=2,
        )
        + "\n"
    )
    write_stub_report()
    if args.mode == "report":
        return 0
    raise SystemExit(f"{args.mode} is not implemented yet; representation ablation is running first")


if __name__ == "__main__":
    raise SystemExit(main())
