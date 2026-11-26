#!/usr/bin/env python3
"""Compare the published EMA compressor with an EMA compressor trained on cross-task pairs.

Both use stopped-EMA centering, the same 50 tasks, the same 4-by-16 batches,
the same temperatures, and the same per-task validation. The published model
removes other-task pairs from the loss. The new model leaves those pairs in.

Both are scored with top-1 retrieval from a shared bank of 50 episodes from
each of the 35 evaluation tasks, flow weight 1, and
``p = clip(r / beta, 0.05, 4)``. Each bank keeps the published episode ids and
action chunks. Retrieval subtracts that compressor's EMA mean.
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

from robot_memory.adaptive_steering import EXPONENT_CAP  # noqa: E402
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.reporting import wilson_interval  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS, tier_of  # noqa: E402
from eval_ema_conditions import _online_ids, _published_rates, _run_condition  # noqa: E402
from eval_kv_steering import _load_encoder  # noqa: E402
from eval_schedule_grid import _complete  # noqa: E402

CONDITIONS = (
    ("default", "default", "shared50", "default"),
    ("cross_task", "cross-task", "shared50", "default"),
)


def benchmark_dir() -> Path:
    return results_dir() / "general_task_benchmark"


def compare_root() -> Path:
    return benchmark_dir() / "ema_cross_task_compare"


def cross_task_dir() -> Path:
    return benchmark_dir() / "compressor_ema_cross_task"


CROSS_OBJECTIVE = "action_dtw_hierarchical_cross_task_ema_centered"
DEFAULT_OBJECTIVE = "action_dtw_hierarchical_same_task_ema_centered"


def _checkpoint(path: Path, objective: str, *, require_ema: bool = False) -> dict:
    import torch

    if not path.exists():
        raise SystemExit(f"missing checkpoint {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("objective") != objective:
        raise SystemExit(f"{path} objective is {payload.get('objective')}, expected {objective}")
    if require_ema:
        if not payload.get("ema_centered") or not payload.get("ema_mean"):
            raise SystemExit(f"{path} is not an EMA-centered checkpoint")
    elif payload.get("ema_centered") or payload.get("center_mean"):
        raise SystemExit(f"{path} is centered")
    return payload


def train(device: str) -> None:
    checkpoint = cross_task_dir() / "checkpoints" / "general_last_h_ema_cross_task.pt"
    if checkpoint.exists():
        _checkpoint(checkpoint, CROSS_OBJECTIVE, require_ema=True)
        print(f"reuse {checkpoint}", flush=True)
        return
    command = [
        sys.executable,
        "scripts/train_general_ema_compressor.py",
        "--cross-task-loss",
        "--device",
        device,
        "--output",
        str(cross_task_dir()),
    ]
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)
    _checkpoint(checkpoint, CROSS_OBJECTIVE, require_ema=True)


def build_bank(device: str) -> Path:
    import torch

    from robot_memory.compressors import build_compressor, mlp_hidden_layers_from_checkpoint
    from robot_memory.features import load_episode_arrays
    from robot_memory.kv_cache import freeze_module
    from robot_memory.manifest import file_sha256, load_manifest
    from robot_memory.memory_bank import load_bank, reembed_bank, save_bank
    from robot_memory.shared_memory import SHARED_EPISODES_PER_TASK, shared_bank_path
    from robot_memory.tasks import dataset_dir_for, episode_task

    out_path = cross_task_dir() / "banks" / "shared_m50.npz"
    checkpoint_path = cross_task_dir() / "checkpoints" / "general_last_h_ema_cross_task.pt"
    if out_path.exists():
        bank = load_bank(out_path)
        expected = SHARED_EPISODES_PER_TASK * len(EVAL_TASKS)
        if len(set(bank["episode_id"])) != expected:
            raise SystemExit(f"{out_path} does not have {expected} episodes")
        print(f"reuse {out_path}", flush=True)
        return out_path
    reference_path = shared_bank_path(benchmark_dir())
    reference = load_bank(reference_path)
    unique = list(dict.fromkeys(reference["episode_id"]))
    expected = SHARED_EPISODES_PER_TASK * len(EVAL_TASKS)
    if len(unique) != expected or not reference.get("task_id"):
        raise SystemExit(f"{reference_path} is not the published shared bank")
    checkpoint = _checkpoint(checkpoint_path, CROSS_OBJECTIVE, require_ema=True)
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
    episode_task_id = {}
    for episode_id, task_id in zip(reference["episode_id"], reference["task_id"], strict=True):
        previous = episode_task_id.get(episode_id)
        if previous is not None and previous != str(task_id):
            raise SystemExit(f"{episode_id} maps to both {previous} and {task_id}")
        episode_task_id[episode_id] = str(task_id)
    manifests = {task: load_manifest(dataset_dir_for(task) / "manifest.json") for task in EVAL_TASKS}
    episodes = {}
    for episode_id in unique:
        task = episode_task_id[episode_id]
        episode = load_episode_arrays(dataset_dir_for(task), episode_id, "features_last_h")
        episode["task"] = episode_task(manifests[task], episode_id)
        episodes[episode_id] = episode
        if len(episodes) % 100 == 0:
            print(f"loaded features for {len(episodes)}/{len(unique)} episodes", flush=True)
    arrays = reembed_bank(module, checkpoint["encoder"], reference, episodes, device=device)
    arrays["task_id"] = list(reference["task_id"])
    digest = file_sha256(checkpoint_path)
    save_bank(
        out_path,
        arrays,
        {
            "name": "shared_m50_ema_cross_task",
            "episodes_per_task": SHARED_EPISODES_PER_TASK,
            "source_tasks": len(EVAL_TASKS),
            "n_source_episodes": expected,
            "task_filter": False,
            "reference_bank": str(reference_path),
            "compressor_sha256": digest,
            "encoder": checkpoint["encoder"],
            "objective": checkpoint["objective"],
            "ema_centered": True,
            "ema_momentum": checkpoint.get("ema_momentum"),
            "ema_mean": checkpoint.get("ema_mean"),
            "nested_prefix": True,
            "command_correction": False,
            "chunk_size": 50,
        },
        manifests_by_task=manifests,
    )
    print(f"wrote {out_path}: {expected} episodes, {len(arrays['episode_id'])} windows", flush=True)
    del module
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_path


def _mean(values: list[float]) -> float:
    if not values:
        return float("nan")
    return float(sum(values) / len(values))


def _adopt_single_task_rollouts(root: Path) -> None:
    """Reuse the finished EMA single-task rollouts. Their exponents stayed below 2."""
    source_dir = benchmark_dir() / "ema_conditions" / "default_m50"
    dest_dir = root / "default"
    dest_dir.mkdir(parents=True, exist_ok=True)
    for task in EVAL_TASKS:
        _manifest, online_ids, _version = _online_ids(task)
        dest = dest_dir / f"{task}.jsonl"
        if _complete(dest, online_ids) is not None:
            continue
        source = source_dir / f"{task}.jsonl"
        adopted = _complete(source, online_ids)
        if adopted is None:
            raise SystemExit(f"missing finished single-task EMA rollouts {source}")
        if dest.exists():
            dest.unlink()
        shutil.copyfile(source, dest)
        successes = sum(bool(row["success"]) for row in adopted)
        print(f"reuse EMA single-task {task}: {successes}/100 from {source}", flush=True)


def evaluate(device: str, tasks: list[str]) -> None:
    from robot_memory.memory_bank import load_bank
    from robot_memory.policy_runtime import load_runtime

    rates = _published_rates(benchmark_dir())
    unknown = [task for task in tasks if task not in rates]
    if unknown:
        raise SystemExit(f"unknown tasks {unknown}")
    default_checkpoint = benchmark_dir() / "compressor_ema" / "checkpoints" / "general_last_h_ema.pt"
    cross_checkpoint = cross_task_dir() / "checkpoints" / "general_last_h_ema_cross_task.pt"
    default_meta = _checkpoint(default_checkpoint, DEFAULT_OBJECTIVE, require_ema=True)
    cross_meta = _checkpoint(cross_checkpoint, CROSS_OBJECTIVE, require_ema=True)
    if default_meta.get("tau_a") != cross_meta.get("tau_a") or default_meta.get("tau_z") != cross_meta.get("tau_z"):
        raise SystemExit("the two compressors do not share tau_a and tau_z")
    root = compare_root()
    root.mkdir(parents=True, exist_ok=True)
    _adopt_single_task_rollouts(root)
    banks = {
        "default": load_bank(benchmark_dir() / "compressor_ema" / "banks" / "shared_m50.npz"),
        "cross_task": load_bank(cross_task_dir() / "banks" / "shared_m50.npz"),
    }
    modules = {
        "default": _load_encoder(
            benchmark_dir() / "compressor_ema",
            "last_h",
            device,
            checkpoint_path=default_checkpoint,
        ),
        "cross_task": _load_encoder(
            cross_task_dir(),
            "last_h",
            device,
            checkpoint_path=cross_checkpoint,
        ),
    }
    for name, module in modules.items():
        if not getattr(module, "ema_centered", False) or getattr(module, "center_mean", None) is None:
            raise SystemExit(f"{name} checkpoint did not load an ema_mean for retrieval centering")
    labels = {name: label for name, label, _memory, _kind in CONDITIONS}
    print(f"both compressors are EMA-centered; steering exponent cap {EXPONENT_CAP}", flush=True)
    for task in tasks:
        _manifest, online_ids, _version = _online_ids(task)
        pending = [
            name
            for name, _label, _memory, _kind in CONDITIONS
            if _complete(root / name / f"{task}.jsonl", online_ids) is None
        ]
        if not pending:
            print(f"skip {task}: both conditions complete", flush=True)
            continue
        runtime = load_runtime(task, "lerobot/smolvla_metaworld", device)
        try:
            for name in pending:
                episodes = _run_condition(
                    condition=name,
                    label=labels[name],
                    memory="shared50",
                    schedule_kind="default",
                    task_row=rates[task],
                    root=root,
                    runtime=runtime,
                    module=modules[name],
                    bank=banks[name],
                    exponent_cap=EXPONENT_CAP,
                )
                successes = sum(bool(row["success"]) for row in episodes)
                print(f"{name} {task}: {successes}/100", flush=True)
        finally:
            from lerobot.envs import close_envs

            close_envs(runtime["envs"])
        write_report()


def write_report() -> bool:
    rates = _published_rates(benchmark_dir())
    root = compare_root()
    rows = []
    complete = True
    for task in EVAL_TASKS:
        _manifest, online_ids, _version = _online_ids(task)
        pair = {}
        for name, label, _memory, _kind in CONDITIONS:
            episodes = _complete(root / name / f"{task}.jsonl", online_ids)
            if episodes is None:
                complete = False
                continue
            successes = sum(bool(row["success"]) for row in episodes)
            low, high = wilson_interval(successes, len(episodes))
            pair[name] = {
                "label": label,
                "n_success": successes,
                "n_episodes": len(episodes),
                "success_rate": successes / len(episodes),
                "wilson_low": low,
                "wilson_high": high,
                "fraction_same_task": _mean(
                    [float(row["fraction_same_task"]) for row in episodes if "fraction_same_task" in row]
                ),
                "mean_exponent": _mean([float(row["mean_exponent"]) for row in episodes if "mean_exponent" in row]),
            }
        if len(pair) != 2:
            continue
        base = rates[task]
        rows.append(
            {
                "task": task,
                "tier": tier_of(task),
                "base_successes": int(base["base_successes"]),
                "base_episodes": int(base["base_episodes"]),
                "base_success_rate": float(base["base_success_rate"]),
                "default": pair["default"],
                "cross_task": pair["cross_task"],
                "default_minus_base": pair["default"]["success_rate"] - float(base["base_success_rate"]),
                "cross_minus_base": pair["cross_task"]["success_rate"] - float(base["base_success_rate"]),
                "cross_minus_default": pair["cross_task"]["success_rate"] - pair["default"]["success_rate"],
            }
        )
    payload = {
        "protocol": "EMA single-task vs EMA cross-task; shared m50, top-1, flow weight 1, p = clip(r / beta, 0.05, 4)",
        "complete": complete and len(rows) == len(EVAL_TASKS),
        "n_tasks_compared": len(rows),
        "rows": rows,
    }
    if rows:
        payload["macro_default"] = _mean([row["default"]["success_rate"] for row in rows])
        payload["macro_cross_task"] = _mean([row["cross_task"]["success_rate"] for row in rows])
        payload["macro_default_gain"] = _mean([row["default_minus_base"] for row in rows])
        payload["macro_cross_gain"] = _mean([row["cross_minus_base"] for row in rows])
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    if not payload["complete"]:
        print(f"partial comparison: {len(rows)}/{len(EVAL_TASKS)} tasks", flush=True)
        return False
    lines = [
        "# EMA single-task vs EMA cross-task",
        "",
        "Both compressors are EMA-centered and trained on all 50 tasks with the same hierarchical batches and temperatures.",
        "The original EMA loss removes other-task pairs. The new EMA loss leaves those pairs in the softmax.",
        "Steering uses each compressor's shared bank of 50 episodes from each of the 35 evaluation tasks, top-1 retrieval, flow weight 1, and `p = clip(r / beta, 0.05, 4)`.",
        "Both banks keep the published episodes and action chunks. Retrieval subtracts that compressor's EMA mean.",
        "Same-task is the fraction of retrieved chunks whose source task is the task being solved.",
        "",
        "| Task | Tier | Base | EMA single-task | EMA cross-task | Single-task gain | Cross-task gain | Cross-task − single-task | Single-task same-task | Cross-task same-task |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['task']}` | {row['tier']} | "
            f"{row['base_successes']}/{row['base_episodes']} | "
            f"{row['default']['n_success']}/100 | {row['cross_task']['n_success']}/100 | "
            f"{row['default_minus_base']:+.3f} | {row['cross_minus_base']:+.3f} | "
            f"{row['cross_minus_default']:+.3f} | "
            f"{row['default']['fraction_same_task']:.3f} | {row['cross_task']['fraction_same_task']:.3f} |"
        )
    lines.extend(
        [
            "",
            f"Macro steered rate: default {payload['macro_default']:.3f}, cross-task {payload['macro_cross_task']:.3f}.",
            f"Macro gain over base: default {payload['macro_default_gain']:+.3f}, cross-task {payload['macro_cross_gain']:+.3f}.",
            "",
        ]
    )
    report = reports_dir() / "general_task_benchmark" / "cross_task_compressor.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n")
    print(report.read_text(), flush=True)
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--stage", choices=("all", "train", "bank", "eval", "report"), default="all")
    args = parser.parse_args()
    apply_default_env()
    tasks = list(args.tasks) if args.tasks else list(EVAL_TASKS)
    if args.stage in {"all", "train"}:
        train(args.device)
    if args.stage in {"all", "bank"}:
        build_bank(args.device)
    if args.stage in {"all", "eval"}:
        evaluate(args.device, tasks)
    if args.stage in {"all", "report"}:
        done = write_report()
        full = tasks == list(EVAL_TASKS)
        if not done and (args.stage == "report" or full):
            raise SystemExit("cross-task comparison is still incomplete")
    print("CROSS_TASK_COMPARE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
