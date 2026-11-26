#!/usr/bin/env python3
"""Train the shared Last-H compressor with stopped-EMA mean subtraction.

Mirrors ``train_general_compressor.py``: same 50-task roster, hierarchical
batches, soft DTW loss, and within-task temperatures. The only training change
is ``--ema-centered`` with momentum 0.99, matching the earlier multitask EMA
compressor.

``--cross-task-loss`` keeps cross-task pairs in the loss (Xing's run masks them),
``--exclude-tasks`` leaves tasks out of training entirely, and ``--name`` writes to
compressor_ema_<name>/checkpoints/general_last_h_ema_<name>.pt instead of the default. Temperatures are copied from the uncentered general run so the
loss scale stays identical.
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
    parser.add_argument("--ema-momentum", type=float, default=0.99)
    parser.add_argument("--cross-task-loss", action="store_true")
    parser.add_argument("--exclude-tasks", nargs="*", default=[])
    parser.add_argument("--skip-missing", action="store_true", help="Leave out tasks with no local features.")
    parser.add_argument("--name", default=None)
    parser.add_argument("--resume", action="store_true",
                        help="Continue from the per-epoch resume file. Raise --max-epochs to extend a finished run.")
    args = parser.parse_args()
    apply_default_env()
    tasks = [t for t in (list(args.tasks) if args.tasks else list(ALL_TASKS)) if t not in set(args.exclude_tasks)]
    reference = results_dir() / "general_task_benchmark" / "compressor"
    output = results_dir() / "general_task_benchmark" / ("compressor_ema" if args.name is None else f"compressor_ema_{args.name}")
    checkpoint_name = "general_last_h_ema" if args.name is None else f"general_last_h_ema_{args.name}"
    output.mkdir(parents=True, exist_ok=True)
    reference_temperatures = reference / "temperatures.json"
    temperatures = output / "temperatures.json"
    fixed_taus: list[str] = []
    if not reference_temperatures.exists():
        # The uncentered run's file is not here; reuse the exact temperatures stored in Xing's EMA checkpoint.
        import torch

        source = results_dir() / "general_task_benchmark" / "compressor_ema" / "checkpoints" / "general_last_h_ema.pt"
        checkpoint = torch.load(source, map_location="cpu", weights_only=False)
        fixed_taus = ["--tau-a", repr(float(checkpoint["tau_a"])), "--tau-z", repr(float(checkpoint["tau_z"]))]
        print(f"temperatures from {source}: {fixed_taus}", flush=True)
    else:
        payload = json.loads(reference_temperatures.read_text())
        if payload.get("experiment") != "general_task_benchmark" or payload.get("tau_a_source") != "within_task_median":
            raise SystemExit(f"refusing to reuse {reference_temperatures}")
        if not temperatures.exists():
            shutil.copyfile(reference_temperatures, temperatures)
            print(f"copied temperatures from {reference_temperatures}", flush=True)
        else:
            existing = json.loads(temperatures.read_text())
            if existing.get("tau_a") != payload.get("tau_a") or existing.get("tau_z") != payload.get("tau_z"):
                raise SystemExit(f"{temperatures} does not match the uncentered general run")
    datasets = []
    for task in tasks:
        dataset = dataset_dir_for(task)
        index = dataset / "features_last_h" / "index.json"
        if not index.exists():
            if args.skip_missing:
                print(f"skipping {task}: no features_last_h index", flush=True)
                continue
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
        "--ema-centered",
        "--ema-momentum",
        str(args.ema_momentum),
        "--checkpoint-name",
        checkpoint_name,
        "--output",
        str(output),
        "--loss",
        "soft",
    ]
    command.extend(fixed_taus)
    if args.cross_task_loss:
        command.append("--cross-task-loss")
    if args.device:
        command.extend(["--device", args.device])
    if args.max_epochs is not None:
        command.extend(["--max-epochs", str(args.max_epochs)])
    if args.resume:
        command.append("--resume")
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
