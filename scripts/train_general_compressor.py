#!/usr/bin/env python3
"""Train one shared prefix-output compressor on Meta-World tasks.

The default task list is all 50. ``--tasks`` trains on a subset, and ``--output``
keeps that checkpoint away from the published all-task compressor.

The output directory is specific to this experiment. Temperature files from
older runs are not read. Cross-task pairs are masked, and validation DTW is
the macro average of per-task capped retrieval. ``--cross-task-loss`` keeps
the same batches and temperatures, and leaves other-task pairs in the loss.
That run writes to ``compressor_cross_task`` and does not replace the published
checkpoint.
"""

from __future__ import annotations

import argparse
import json
import shutil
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
    parser.add_argument(
        "--cross-task-loss",
        action="store_true",
        help="Leave other-task pairs in the soft-DTW loss. Writes compressor_cross_task unless --output is set.",
    )
    args = parser.parse_args()
    apply_default_env()
    tasks = list(args.tasks) if args.tasks else list(ALL_TASKS)
    published = results_dir() / "general_task_benchmark" / "compressor"
    if args.cross_task_loss:
        output = args.output or (results_dir() / "general_task_benchmark" / "compressor_cross_task")
        if output.resolve() == published.resolve():
            raise SystemExit("cross-task training must not overwrite the published compressor")
    else:
        output = args.output or published
    output.mkdir(parents=True, exist_ok=True)
    if args.cross_task_loss:
        reference_temperatures = published / "temperatures.json"
        temperatures_out = output / "temperatures.json"
        if not reference_temperatures.exists():
            raise SystemExit(f"missing reference temperatures {reference_temperatures}")
        reference_payload = json.loads(reference_temperatures.read_text())
        if (
            reference_payload.get("experiment") != "general_task_benchmark"
            or reference_payload.get("tau_a_source") != "within_task_median"
        ):
            raise SystemExit(f"refusing to reuse {reference_temperatures}")
        if not temperatures_out.exists():
            shutil.copyfile(reference_temperatures, temperatures_out)
            print(f"copied temperatures from {reference_temperatures}", flush=True)
        else:
            existing = json.loads(temperatures_out.read_text())
            if existing.get("tau_a") != reference_payload.get("tau_a") or existing.get("tau_z") != reference_payload.get("tau_z"):
                raise SystemExit(f"{temperatures_out} does not match the published compressor")
    temperatures = output / "temperatures.json"
    if temperatures.exists():
        payload = json.loads(temperatures.read_text())
        if payload.get("experiment") != "general_task_benchmark" or payload.get("tau_a_source") != "within_task_median":
            raise SystemExit(f"refusing to reuse {temperatures}")
    datasets = []
    for task in tasks:
        dataset = dataset_dir_for(task)
        index = dataset / "features_last_h" / "index.json"
        if not index.exists():
            raise SystemExit(f"{task} has no features_last_h index")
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
        "general_last_h_cross_task" if args.cross_task_loss else "general_last_h",
        "--output",
        str(output),
        "--loss",
        "soft",
    ]
    if args.cross_task_loss:
        command.append("--cross-task-loss")
    if args.device:
        command.extend(["--device", args.device])
    if args.max_epochs is not None:
        command.extend(["--max-epochs", str(args.max_epochs)])
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
