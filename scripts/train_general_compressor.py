#!/usr/bin/env python3
"""Train one shared prefix-output compressor on all 50 Meta-World tasks.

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
    parser.add_argument("--name", default=None,
                        help="Write to compressor_<name>/checkpoints/general_last_h_<name>.pt (fresh temperatures).")
    parser.add_argument("--cmass-invariant", action="store_true")
    parser.add_argument("--cmass-keep-scale", action="store_true")
    parser.add_argument("--ema-centered", action="store_true")
    parser.add_argument("--ema-momentum", type=float, default=0.99)
    parser.add_argument("--skip-missing", action="store_true", help="Leave out tasks with no local features.")
    parser.add_argument("--resume", action="store_true",
                        help="Continue from the per-epoch resume file. Raise --max-epochs to extend a finished run.")
    parser.add_argument("--validation-queries", type=int, default=None)
    parser.add_argument("--validation-references", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--min-epochs", type=int, default=None)
    parser.add_argument("--selection-window", type=int, default=None)
    args = parser.parse_args()
    apply_default_env()
    tasks = list(args.tasks) if args.tasks else list(ALL_TASKS)
    output = results_dir() / "general_task_benchmark" / ("compressor" if args.name is None else f"compressor_{args.name}")
    checkpoint_name = "general_last_h" if args.name is None else f"general_last_h_{args.name}"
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
            if args.skip_missing:
                print(f"skipping {task}: no features_last_h index", flush=True)
                continue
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
        checkpoint_name,
        "--output",
        str(output),
        "--loss",
        "soft",
    ]
    if args.cmass_invariant:
        command.append("--cmass-invariant")
    if args.cmass_keep_scale:
        command.append("--cmass-keep-scale")
    if args.ema_centered:
        command.extend(["--ema-centered", "--ema-momentum", str(args.ema_momentum)])
    if args.device:
        command.extend(["--device", args.device])
    if args.max_epochs is not None:
        command.extend(["--max-epochs", str(args.max_epochs)])
    if args.resume:
        command.append("--resume")
    for flag, value in (("--validation-queries", args.validation_queries), ("--validation-references", args.validation_references),
                        ("--patience", args.patience), ("--min-epochs", args.min_epochs), ("--selection-window", args.selection_window)):
        if value is not None:
            command.extend([flag, str(value)])
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
