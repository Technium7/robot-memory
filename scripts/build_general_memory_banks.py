#!/usr/bin/env python3
"""Build per-task 300-episode banks and the default shared 50-episode bank.

Each evaluation task keeps an m300.npz for ablations. The primary benchmark
retrieves from banks/shared_m50.npz: the first 50 stored episodes of every
evaluation task, pooled, with no task filter.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.general_benchmark import assert_evaluation_bank, deterministic_memory_ids  # noqa: E402
from robot_memory.manifest import file_sha256, load_manifest  # noqa: E402
from robot_memory.memory_bank import load_bank  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.shared_memory import write_shared_bank  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()
    apply_default_env()
    checkpoint = args.checkpoint or (
        results_dir() / "general_task_benchmark" / "compressor" / "checkpoints" / "general_last_h.pt"
    )
    if not checkpoint.exists():
        raise SystemExit(f"missing compressor checkpoint {checkpoint}")
    tasks = list(args.tasks) if args.tasks else list(EVAL_TASKS)
    digest = file_sha256(checkpoint)
    records = []
    for task in tasks:
        dataset = dataset_dir_for(task)
        manifest = load_manifest(dataset / "manifest.json")
        selected = deterministic_memory_ids(manifest, 300)
        output = results_dir() / "general_task_benchmark" / "banks" / task
        output.mkdir(parents=True, exist_ok=True)
        (output / "selected_episodes.json").write_text(json.dumps(selected, indent=2) + "\n")
        bank_path = output / "m300.npz"
        if not bank_path.exists():
            subprocess.run(
                [
                    sys.executable,
                    "scripts/build_prefix_memory_banks.py",
                    "--dataset",
                    str(dataset),
                    "--checkpoint",
                    str(checkpoint),
                    "--output",
                    str(output),
                    "--sizes",
                    "300",
                    "--feature-dir",
                    "features_last_h",
                    "--device",
                    args.device,
                    "--role",
                    "memory_pool",
                ],
                cwd=ROOT,
                check=True,
            )
        bank = load_bank(bank_path)
        unique = assert_evaluation_bank(bank, manifest, task, n_episodes=300)
        record = {
            "task": task,
            "episodes": len(unique),
            "windows": len(bank["episode_id"]),
            "bank_sha256": file_sha256(bank_path),
            "checkpoint_sha256": digest,
        }
        records.append(record)
        print(f"{task}: {record['episodes']} episodes, {record['windows']} windows")
    shared = write_shared_bank(results_dir() / "general_task_benchmark")
    shared_meta = json.loads(shared.with_suffix(".json").read_text())
    summary = results_dir() / "general_task_benchmark" / "banks" / "summary.json"
    summary.write_text(
        json.dumps(
            {
                "checkpoint_sha256": digest,
                "banks": records,
                "shared_bank": {
                    "path": str(shared),
                    "sha256": file_sha256(shared),
                    "n_source_episodes": shared_meta["n_source_episodes"],
                    "n_entries": shared_meta["n_entries"],
                },
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Wrote {shared} ({shared_meta['n_source_episodes']} episodes, {shared_meta['n_entries']} windows)")
    print(f"Wrote {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
