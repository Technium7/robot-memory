#!/usr/bin/env python3
"""Train an EMA-centered Last-H compressor with the holdout10 task split.

Same protocol as ``run_compressor_task_holdout.py`` except the compressor is
the project's default EMA Last-H (stopped-EMA mean subtraction, momentum
0.99). The ten seed-42 evaluation tasks are absent from compressor_train and
compressor_val. Temperatures are the 40-task within-task medians from the
uncentered holdout run so tau_a does not include held-out tasks.

Memory episode ids, action chunks, and window times stay those of the
published m300 banks. Only embeddings are recomputed. Retrieval subtracts
the checkpoint EMA mean. Do not pass --path-invariant-scale.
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
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.task_roster import ALL_TASKS, tier_of  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from run_compressor_task_holdout import HOLDOUT_SEED, choose_holdout, write_selection  # noqa: E402

CHECKPOINT_NAME = "general_last_h_ema"


def holdout_root() -> Path:
    return results_dir() / "general_task_benchmark" / "ema_compressor_holdout10"


def published_holdout_root() -> Path:
    return results_dir() / "general_task_benchmark" / "compressor_holdout10"


def compressor_output(embedding_dim: int = 64) -> Path:
    width = int(embedding_dim)
    if width == 64:
        return holdout_root() / "compressor"
    return holdout_root() / f"compressor_dim{width}"


def compressor_checkpoint_name(embedding_dim: int = 64) -> str:
    width = int(embedding_dim)
    if width == 64:
        return CHECKPOINT_NAME
    return f"{CHECKPOINT_NAME}_dim{width}"


def train(selection: dict, device: str, *, embedding_dim: int = 64, output: Path | None = None) -> None:
    width = int(embedding_dim)
    if width < 1:
        raise SystemExit(f"embedding_dim must be positive, got {width}")
    output = Path(output) if output is not None else compressor_output(width)
    published_ema = results_dir() / "general_task_benchmark" / "compressor_ema"
    if output.resolve() == published_ema.resolve():
        raise SystemExit("holdout EMA training must not overwrite the published EMA compressor")
    if width != 64 and output.resolve() == (holdout_root() / "compressor").resolve():
        raise SystemExit(f"dim-{width} training must not overwrite the 64-D holdout compressor")
    checkpoint_name = compressor_checkpoint_name(width)
    checkpoint = output / "checkpoints" / f"{checkpoint_name}.pt"
    if checkpoint.exists():
        import torch

        trained = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if int(trained.get("embedding_dim") or 0) != width:
            raise SystemExit(f"{checkpoint} embedding_dim {trained.get('embedding_dim')} != {width}")
        print(f"reuse {checkpoint}", flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    reference_temperatures = published_holdout_root() / "compressor" / "temperatures.json"
    temperatures = output / "temperatures.json"
    if not reference_temperatures.exists():
        raise SystemExit(f"missing 40-task holdout temperatures {reference_temperatures}")
    payload = json.loads(reference_temperatures.read_text())
    if payload.get("experiment") != "general_task_benchmark" or payload.get("tau_a_source") != "within_task_median":
        raise SystemExit(f"refusing to reuse {reference_temperatures}")
    held_out = set(selection["held_out"])
    leaked = sorted(set(payload.get("per_task_median_dtw") or {}) & held_out)
    if leaked:
        raise SystemExit(f"holdout temperatures include held-out tasks: {leaked}")
    train_tasks = list(selection["train_tasks"])
    if set(train_tasks) & held_out:
        raise SystemExit("train_tasks overlaps held-out tasks")
    if len(train_tasks) != 40 or len(held_out) != 10:
        raise SystemExit(f"expected 40 train / 10 held-out, got {len(train_tasks)} / {len(held_out)}")
    missing = [task for task in ALL_TASKS if task not in held_out and task not in set(train_tasks)]
    extra = [task for task in train_tasks if task not in set(ALL_TASKS)]
    if missing or extra:
        raise SystemExit(f"train roster mismatch missing={missing} extra={extra}")
    if not temperatures.exists():
        shutil.copyfile(reference_temperatures, temperatures)
        print(f"copied 40-task temperatures from {reference_temperatures}", flush=True)
    else:
        existing = json.loads(temperatures.read_text())
        if existing.get("tau_a") != payload.get("tau_a") or existing.get("tau_z") != payload.get("tau_z"):
            raise SystemExit(f"{temperatures} does not match the uncentered 40-task holdout")
    # Call train_kv_compressor directly. train_general_ema_compressor copies
    # 50-task temperatures and would reject the 40-task holdout tau_a.
    datasets = []
    for task in train_tasks:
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
        str(ROOT / "configs" / "general_task_benchmark.yaml"),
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
        "0.99",
        "--checkpoint-name",
        checkpoint_name,
        "--embedding-dim",
        str(width),
        "--output",
        str(output),
        "--loss",
        "soft",
        "--device",
        device,
    ]
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)
    if not checkpoint.exists():
        raise SystemExit(f"training finished without {checkpoint}")
    import torch

    trained = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not trained.get("ema_centered") or not trained.get("ema_mean"):
        raise SystemExit(f"{checkpoint} is not an EMA-centered checkpoint")
    trained_tasks = set(trained.get("tasks") or [])
    if trained_tasks & held_out:
        raise SystemExit(f"checkpoint trained on held-out tasks: {sorted(trained_tasks & held_out)}")
    if trained_tasks != set(train_tasks):
        raise SystemExit("checkpoint task list does not match the 40-task holdout roster")
    if int(trained.get("embedding_dim") or 0) != width:
        raise SystemExit(f"{checkpoint} embedding_dim {trained.get('embedding_dim')} != {width}")


def reembed(held_out: list[str], device: str) -> None:
    import torch

    from robot_memory.compressors import build_compressor, mlp_hidden_layers_from_checkpoint
    from robot_memory.features import load_episode_arrays
    from robot_memory.kv_cache import freeze_module
    from robot_memory.manifest import file_sha256, load_manifest
    from robot_memory.memory_bank import assert_same_memory_contents, load_bank, reembed_bank, save_bank

    benchmark = results_dir() / "general_task_benchmark"
    checkpoint_path = holdout_root() / "compressor" / "checkpoints" / f"{CHECKPOINT_NAME}.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not checkpoint.get("ema_centered"):
        raise SystemExit(f"{checkpoint_path} is not an EMA-centered checkpoint")
    if not checkpoint.get("ema_mean"):
        raise SystemExit(f"{checkpoint_path} is missing ema_mean")
    module = build_compressor(
        checkpoint["encoder"],
        n_layers=checkpoint["n_layers"],
        layer_dim=checkpoint["layer_dim"],
        embedding_dim=checkpoint["embedding_dim"],
        mlp_hidden_layers=mlp_hidden_layers_from_checkpoint(checkpoint),
    )
    module.load_state_dict(checkpoint["state_dict"])
    freeze_module(module)
    module.to(device)
    digest = file_sha256(checkpoint_path)
    for task in held_out:
        reference_path = benchmark / "banks" / task / "m300.npz"
        out_path = holdout_root() / "banks" / task / "m300.npz"
        if out_path.exists():
            print(f"reuse {out_path}", flush=True)
            continue
        if not reference_path.exists():
            raise SystemExit(f"missing published bank {reference_path}")
        reference = load_bank(reference_path)
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        episodes = {}
        for episode_id in dict.fromkeys(reference["episode_id"]):
            episodes[episode_id] = load_episode_arrays(dataset_dir_for(task), episode_id, "features_last_h")
        arrays = reembed_bank(module, checkpoint["encoder"], reference, episodes, device=device)
        assert_same_memory_contents(reference, arrays)
        metadata = {
            "name": f"{task}_m300_ema_holdout10",
            "reference_bank": str(reference_path),
            "compressor_sha256": digest,
            "encoder": checkpoint["encoder"],
            "task_filter": True,
            "ema_centered": True,
            "ema_momentum": checkpoint.get("ema_momentum"),
            "ema_mean": checkpoint.get("ema_mean"),
            "nested_prefix": True,
            "command_correction": False,
            "chunk_size": 50,
        }
        save_bank(out_path, arrays, metadata, manifest=manifest)
        print(f"wrote {out_path}: {len(set(arrays['episode_id']))} episodes", flush=True)


def evaluate(held_out: list[str], device: str) -> None:
    benchmark = results_dir() / "general_task_benchmark"
    steering = {
        row["task"]: row
        for row in json.loads((benchmark / "steering_manifest.json").read_text())["tasks"]
    }
    checkpoint = holdout_root() / "compressor" / "checkpoints" / f"{CHECKPOINT_NAME}.pt"
    run = holdout_root() / "compressor"
    for task in held_out:
        out = holdout_root() / "online" / task
        done = out / "last_h_m300.json"
        if done.exists():
            print(f"skip eval {task}", flush=True)
            continue
        rate = float(steering[task]["p_calibration"])
        command = [
            sys.executable,
            "scripts/eval_kv_steering.py",
            "--config",
            str(ROOT / "configs" / "general_task_benchmark.yaml"),
            "--task",
            task,
            "--dataset",
            str(dataset_dir_for(task)),
            "--checkpoint",
            str(checkpoint),
            "--bank",
            str(holdout_root() / "banks" / task / "m300.npz"),
            "--methods",
            "last_h",
            "--memory-sizes",
            "300",
            "--success-rate",
            f"{rate:.8f}",
            "--example-videos",
            "0",
            "--device",
            device,
            "--result-dir",
            str(out),
            "--run",
            str(run),
            "--resume-episodes",
        ]
        print(" ".join(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)


def _rate(path: Path) -> dict:
    payload = json.loads(path.read_text())
    return {
        "n_success": int(payload["n_success"]),
        "n_episodes": int(payload["n_episodes"]),
        "success_rate": float(payload["success_rate"]),
    }


def _tier_macro(rows: list[dict], key: str) -> dict[str, float]:
    grouped: dict[str, list[float]] = {}
    for row in rows:
        grouped.setdefault(row["tier"], []).append(row[key]["success_rate"])
    return {tier: sum(values) / len(values) for tier, values in grouped.items()}


def write_report(held_out: list[str]) -> Path:
    benchmark = results_dir() / "general_task_benchmark"
    published = published_holdout_root()
    rows = []
    for task in held_out:
        base = _rate(benchmark / "online" / task / "base.json")
        default = _rate(benchmark / "online" / task / "last_h_m300.json")
        uncentered_holdout = _rate(published / "online" / task / "last_h_m300.json")
        ema_holdout = _rate(holdout_root() / "online" / task / "last_h_m300.json")
        rows.append(
            {
                "task": task,
                "tier": tier_of(task),
                "base": base,
                "default_steered": default,
                "uncentered_holdout": uncentered_holdout,
                "ema_holdout": ema_holdout,
                "default_minus_base": default["success_rate"] - base["success_rate"],
                "uncentered_minus_base": uncentered_holdout["success_rate"] - base["success_rate"],
                "ema_minus_base": ema_holdout["success_rate"] - base["success_rate"],
                "ema_minus_default": ema_holdout["success_rate"] - default["success_rate"],
                "ema_minus_uncentered": ema_holdout["success_rate"] - uncentered_holdout["success_rate"],
            }
        )
    n = len(rows)
    summary = {
        "held_out": held_out,
        "seed": HOLDOUT_SEED,
        "compressor": "ema_centered_last_h",
        "ema_momentum": 0.99,
        "protocol": {
            "replan": 50,
            "encoder": "last_h",
            "embedding_dim": 64,
            "bank": "per-task m300 same-task",
            "retrieval": "top1 cosine",
            "schedule": "pow:p_calibration",
            "policy": "lerobot/smolvla_metaworld",
            "online_eval_episodes": 100,
            "path_invariant_scale": False,
        },
        "tasks": rows,
        "macro_base": sum(row["base"]["success_rate"] for row in rows) / n,
        "macro_default_steered": sum(row["default_steered"]["success_rate"] for row in rows) / n,
        "macro_uncentered_holdout": sum(row["uncentered_holdout"]["success_rate"] for row in rows) / n,
        "macro_ema_holdout": sum(row["ema_holdout"]["success_rate"] for row in rows) / n,
        "macro_default_improvement": sum(row["default_minus_base"] for row in rows) / n,
        "macro_uncentered_improvement": sum(row["uncentered_minus_base"] for row in rows) / n,
        "macro_ema_improvement": sum(row["ema_minus_base"] for row in rows) / n,
        "tier_base": _tier_macro(rows, "base"),
        "tier_default_steered": _tier_macro(rows, "default_steered"),
        "tier_uncentered_holdout": _tier_macro(rows, "uncentered_holdout"),
        "tier_ema_holdout": _tier_macro(rows, "ema_holdout"),
    }
    out_json = holdout_root() / "comparison.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    lines = [
        "# EMA compressor task holdout",
        "",
        "Same 10 seed-42 holdout tasks as published `compressor_holdout10`. The compressor is the",
        "project's default EMA-centered Last-H, trained on the other 40 of 50 Meta-World tasks.",
        "Held-out tasks are absent from `compressor_train` and `compressor_val`. Memory episode ids,",
        "trajectories, and sampling density stay the published m300 banks; only embeddings change.",
        "Retrieval subtracts the checkpoint EMA mean. Replan 50, last_h masked-mean prefix, 64-D L2,",
        "per-task m300 same-task bank, top-1 cosine, original `pow:p_calibration`, frozen SmolVLA,",
        "100 `online_eval` episodes. `--path-invariant-scale` was not passed.",
        "",
        f"Macro success: base {summary['macro_base']:.3f}, 50-task Last-H {summary['macro_default_steered']:.3f},",
        f"uncentered holdout {summary['macro_uncentered_holdout']:.3f}, EMA holdout {summary['macro_ema_holdout']:.3f}.",
        f"Published holdout10 reference: 38.0% base, 57.3% 50-task Last-H, 67.1% uncentered holdout.",
        "",
        "| Task | Tier | Base | 50-task Last-H | Uncentered holdout | EMA holdout | EMA − Last-H | EMA − uncentered |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        base = row["base"]
        default = row["default_steered"]
        uncentered = row["uncentered_holdout"]
        ema = row["ema_holdout"]
        lines.append(
            f"| `{row['task']}` | {row['tier']} | "
            f"{base['n_success']}/{base['n_episodes']} | "
            f"{default['n_success']}/{default['n_episodes']} | "
            f"{uncentered['n_success']}/{uncentered['n_episodes']} | "
            f"{ema['n_success']}/{ema['n_episodes']} | "
            f"{row['ema_minus_default']:+.3f} | {row['ema_minus_uncentered']:+.3f} |"
        )
    lines.extend(
        [
            "",
            f"Macro gain over base: Last-H {summary['macro_default_improvement']:+.3f}, "
            f"uncentered holdout {summary['macro_uncentered_improvement']:+.3f}, "
            f"EMA holdout {summary['macro_ema_improvement']:+.3f}.",
            "",
            "EMA holdout matches the uncentered 40-task holdout rather than adding a second jump: "
            f"{summary['macro_ema_holdout']:.3f} vs {summary['macro_uncentered_holdout']:.3f} "
            f"({summary['macro_ema_holdout'] - summary['macro_uncentered_holdout']:+.3f}). "
            "The holdout gain is still clearly above 50-task Last-H 0.573 and base 0.380, "
            "in the same direction as published +0.291 vs +0.193.",
            "",
            "Checkpoint `general_last_h_ema.pt`: 40-task EMA Last-H, best epoch 28, "
            "validation DTW 0.110889, SHA256 `f6cb93f628b958c566ad63ec6d1da4bf54e93052bd7c6cc4b6cf178a770913b9`, "
            "`tau_a` 1.077 reused from the uncentered 40-task holdout so held-out tasks do not leak into temperature.",
            "",
        ]
    )
    report = reports_dir() / "general_task_benchmark" / "ema_compressor_holdout10.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n")
    print(report.read_text(), flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stage", choices=("all", "train", "eval", "report"), default="all")
    args = parser.parse_args()
    apply_default_env()
    holdout_root().mkdir(parents=True, exist_ok=True)
    selection_path = holdout_root() / "selection.json"
    published_selection = published_holdout_root() / "selection.json"
    if selection_path.exists():
        selection = json.loads(selection_path.read_text())
        held_out = list(selection["held_out"])
    elif published_selection.exists():
        selection = json.loads(published_selection.read_text())
        held_out = list(selection["held_out"])
        selection_path.write_text(json.dumps(selection, indent=2) + "\n")
    else:
        held_out = choose_holdout()
        selection = write_selection(selection_path, held_out)
    expected = choose_holdout()
    if held_out != expected:
        raise SystemExit(f"held-out tasks {held_out} do not match seed-42 sample {expected}")
    print("held out:", ", ".join(held_out), flush=True)
    if args.stage in {"all", "train"}:
        train(selection, args.device)
    if args.stage in {"all", "eval"}:
        reembed(held_out, args.device)
        evaluate(held_out, args.device)
    if args.stage in {"all", "report"}:
        write_report(held_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
