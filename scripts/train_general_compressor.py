#!/usr/bin/env python3
"""Train one shared prefix-output compressor on Meta-World tasks.

The default task list is all 50. ``--tasks`` trains on a subset, and ``--output``
keeps that checkpoint away from the published all-task compressor.

The output directory is specific to this experiment. Temperature files from
older runs are not read. Cross-task pairs are masked, and validation DTW is
the macro average of per-task capped retrieval.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.task_roster import ALL_TASKS  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "general_task_benchmark.yaml")
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Checkpoint directory. Defaults to the all-task compressor used by the published benchmark.",
    )
    args = parser.parse_args()
    apply_default_env()
    tasks = list(args.tasks) if args.tasks else list(ALL_TASKS)
    output = args.output or (results_dir() / "general_task_benchmark" / "compressor")
    output.mkdir(parents=True, exist_ok=True)
    temperatures = output / "temperatures.json"
    if temperatures.exists():
        import json

        payload = json.loads(temperatures.read_text())
        if payload.get("experiment") != "general_task_benchmark" or payload.get("tau_a_source") != "within_task_median":
            raise SystemExit(f"refusing to reuse {temperatures}")
    datasets = []
    for task in tasks:
        dataset = dataset_dir_for(task)
        index = dataset / "features_last_h" / "index.json"
        if not index.exists():
            raise SystemExit(f"{task} has no features_last_h index")
        import json

        recorded = json.loads(index.read_text()).get("representation")
        if recorded != "vlm_prefix_output":
            raise SystemExit(f"{task} features are {recorded}, not vlm_prefix_output")
        datasets.append(str(dataset))
    command = [
        sys.executable,
        "scripts/train_kv_compressor.py",
        "--config",
        str(args.config),
        "--datasets",
        *datasets,
        "--encoder",
        "last_h",
        "--feature-dir",
        "features_last_h",
        "--mlp-hidden-layers",
        "1",
        "--hierarchical-batches",
        "--tasks-per-batch",
        "4",
        "--windows-per-task",
        "16",
        "--within-task-temperature",
        "--checkpoint-name",
        "general_last_h",
        "--output",
        str(output),
        "--loss",
        "soft",
    ]
    if args.device:
        command.extend(["--device", args.device])
    if args.max_epochs is not None:
        command.extend(["--max-epochs", str(args.max_epochs)])
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
