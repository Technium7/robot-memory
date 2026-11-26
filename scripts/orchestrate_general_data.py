#!/usr/bin/env python3
"""Collect, extend, and extract the 50-task dataset without reshuffling old splits.

Existing manifests keep their episode ids. Memory pools shorter than 300 are
extended with ``collect_extra_memory.py``. Pools that are already longer keep
every assigned episode; the bank builder takes the first 300. Feature
extraction reuses ``extract_last_h.py`` and skips files that are already there.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.general_benchmark import (  # noqa: E402
    expected_sizes,
    memory_episodes_still_needed,
    next_collection_action,
)
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.paths import apply_default_env, data_dir, results_dir  # noqa: E402
from robot_memory.task_roster import ALL_TASKS, write_roster  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402


def _run(command: list[str]) -> None:
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def _manifest(dataset: Path) -> dict | None:
    path = dataset / "manifest.json"
    if not path.exists():
        return None
    return load_manifest(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "general_task_benchmark.yaml")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--skip-extract", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--prefix-only",
        action="store_true",
        help="Keep VLM prefix features and action windows. Do not write camera images.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    apply_default_env()
    tasks = list(args.tasks) if args.tasks else list(ALL_TASKS)
    roster_path = results_dir() / "general_task_benchmark" / "roster.json"
    write_roster(roster_path)
    write_roster(ROOT / "configs" / "general_task_roster.json")
    python = sys.executable
    for task in tasks:
        dataset = dataset_dir_for(task)
        manifest = _manifest(dataset) if (dataset / "manifest.json").exists() else None
        action = next_collection_action(task, manifest)
        sizes = expected_sizes(task)
        log = dataset / "collection_attempts.jsonl"
        print(f"{task}: {action}")
        if args.dry_run:
            continue
        if action == "collect":
            command = [
                python,
                "scripts/collect_kv_episodes.py",
                "--config",
                str(args.config),
                "--task",
                task,
                "--output",
                str(dataset),
                "--train",
                str(sizes["compressor_train"]),
                "--val",
                str(sizes["compressor_val"]),
                "--test",
                str(sizes["retrieval_test"]),
                "--memory",
                str(sizes["memory_pool"]),
                "--online",
                str(sizes["online_eval"]),
                "--attempt-log",
                str(log),
                "--max-attempts",
                "100000",
                "--batch-size",
                str(args.batch_size),
            ]
            if args.prefix_only:
                command.append("--prefix-only")
            _run(command)
            manifest = _manifest(dataset)
        elif action == "extend_memory":
            need = memory_episodes_still_needed(task, manifest)
            used = [int(episode["seed"]) for episode in manifest["episodes"].values()]
            command = [
                python,
                "scripts/collect_extra_memory.py",
                "--dataset",
                str(dataset),
                "--count",
                str(need),
                "--start-seed",
                str(max(used) + 1),
                "--max-attempts",
                "100000",
                "--attempt-log",
                str(log),
                "--config",
                str(args.config),
                "--batch-size",
                str(args.batch_size),
            ]
            if args.prefix_only:
                command.append("--prefix-only")
            _run(command)
        if not args.skip_extract and (dataset / "manifest.json").exists():
            _run(
                [
                    python,
                    "scripts/extract_last_h.py",
                    "--config",
                    str(args.config),
                    "--task",
                    task,
                    "--dataset",
                    str(dataset),
                    "--feature-dir",
                    "features_last_h",
                    "--batch-size",
                    str(args.batch_size),
                ]
            )
        if (dataset / "manifest.json").exists():
            _run([python, "scripts/collect_kv_episodes.py", "--check", str(dataset / "manifest.json")])
    summary = {
        "tasks": tasks,
        "data_dir": str(data_dir()),
        "roster": str(roster_path),
    }
    roster_path.with_name("data_plan.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {roster_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
