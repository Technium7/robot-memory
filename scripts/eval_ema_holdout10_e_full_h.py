#!/usr/bin/env python3
"""E1/E5/E10 replan-20 with raw last-H (no compressor).

Same nested target-task prefixes (seed 0) as the memory-size sweep and the
E50 last-H run. Default ``intention_k3``. Frozen SmolVLA. Do not pass
--path-invariant-scale.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.continual import (  # noqa: E402
    REPLAN_INTERVAL,
    assert_episode_roles_disjoint,
    materialize_condition,
    nested_memory_episodes,
)
from robot_memory.features import load_episode_arrays  # noqa: E402
from robot_memory.general_benchmark import append_unique_jsonl, read_jsonl  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.memory_bank import load_bank, raw_hidden_bank, save_bank  # noqa: E402
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.policy_runtime import load_runtime  # noqa: E402
from robot_memory.retrieved_steering import RetrievedActionSteerer  # noqa: E402
from robot_memory.task_roster import tier_of  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from eval_cross_task_smoothness import _silence_rollout_progress  # noqa: E402
from eval_ema_holdout10_e50_full_h import _base_a20, _make_full_h_steerer  # noqa: E402
from eval_ema_holdout10_one_memory import ACQUISITION_SEED, EPISODES, _held_out, _mean, _rate  # noqa: E402
from eval_ema_intention_m50 import CANDIDATES, CHUNK, HORIZON, MEMORY_SCALE, STEER_STEPS, _plans  # noqa: E402
from eval_kv_steering import _rollout  # noqa: E402
from eval_schedule_grid import _complete  # noqa: E402
from run_ema_compressor_task_holdout import holdout_root  # noqa: E402

PROTOCOL = "ema-holdout10-e-full-h"
SIZES = (1, 5, 10)


def _output() -> Path:
    return holdout_root() / "e_full_h"


def _compressor_path(task: str, size: int) -> Path:
    return holdout_root() / "memory_sizes" / "intention_k3" / f"n{size}" / f"{task}.jsonl"


def _log_path(task: str, size: int) -> Path:
    return _output() / f"n{size}" / f"{task}.jsonl"


def _full_h_pool(task: str, pool: dict, expert_ids: list[str], manifest: dict) -> dict:
    import torch

    path = _output() / "banks" / f"{task}_e{max(SIZES)}.npz"
    if path.exists():
        bank = load_bank(path)
        if set(bank["episode_id"]) != set(expert_ids) or len(set(bank["episode_id"])) != max(SIZES):
            raise SystemExit(f"{path} episode ids do not match nested E{max(SIZES)}")
        return bank
    reference = materialize_condition(pool, expert_ids)
    dataset = dataset_dir_for(task)
    episodes = {episode_id: load_episode_arrays(dataset, episode_id, "features_last_h") for episode_id in expert_ids}
    arrays = raw_hidden_bank(reference, episodes)
    arrays["task_id"] = list(reference["task_id"])
    if not torch.allclose(arrays["action_chunk"], reference["action_chunk"]):
        raise SystemExit(f"{task} full_h bank changed action chunks")
    save_bank(
        path,
        arrays,
        {
            "name": f"{task}_e{max(SIZES)}_full_h",
            "encoder": "full_h",
            "compressor": None,
            "nested_size": max(SIZES),
            "acquisition_seed": ACQUISITION_SEED,
            "reference_bank": str(holdout_root() / "banks" / task / "m300.npz"),
        },
        manifest=manifest,
    )
    print(f"wrote {path}: {len(expert_ids)} episodes, dim={int(arrays['z'].shape[-1])}", flush=True)
    return load_bank(path)


def write_report(held_out: list[str]) -> Path:
    header = "| Task | Tier | Base A20 |"
    align = "|---|---|" + "|---:" 
    for size in SIZES:
        header += f" E{size} compressor | E{size} last-H | Δ{size} |"
        align += "|---:|---:|---:"
    header += " |"
    align += "|"
    lines = [
        "# Holdout E1/E5/E10 replan 20: EMA compressor vs raw last-H",
        "",
        "Same nested target-task prefixes (seed 0) as the memory-size sweep. "
        "Default `intention_k3` (cosine top-3, five-step direction, steer 25, weight 1.0, replan 20). "
        "Last-H is L2-normalized pooled prefix-H with no compressor.",
        "",
        header,
        align,
    ]
    summary_rows = []
    for task in held_out:
        base = _base_a20(task)
        sizes = {}
        cells = [f"`{task}`", tier_of(task), _cell(base)]
        for size in SIZES:
            compressor = _rate(read_jsonl(_compressor_path(task, size)))
            full_h = _rate(read_jsonl(_log_path(task, size)))
            delta = None
            if compressor["success_rate"] is not None and full_h["success_rate"] is not None:
                delta = full_h["success_rate"] - compressor["success_rate"]
            sizes[size] = {"compressor": compressor, "full_h": full_h, "delta": delta}
            cells.append(_cell(compressor))
            cells.append(_cell(full_h))
            cells.append("—" if delta is None else f"{delta:+.3f}")
        summary_rows.append({"task": task, "tier": tier_of(task), "base_a20": base, "sizes": sizes})
        lines.append("| " + " | ".join(cells) + " |")
    complete = all(row["sizes"][size]["full_h"]["n_episodes"] == EPISODES for row in summary_rows for size in SIZES)
    if complete and summary_rows:
        n = len(summary_rows)
        parts = [f"Base A20 {sum(row['base_a20']['success_rate'] for row in summary_rows) / n:.3f}"]
        for size in SIZES:
            c = sum(row["sizes"][size]["compressor"]["success_rate"] for row in summary_rows) / n
            h = sum(row["sizes"][size]["full_h"]["success_rate"] for row in summary_rows) / n
            parts.append(f"E{size} compressor {c:.3f}")
            parts.append(f"E{size} last-H {h:.3f}")
            parts.append(f"Δ{size} {h - c:+.3f}")
        lines.append("")
        lines.append("Macro: " + ", ".join(parts) + ".")
        lines.append("")
    report = reports_dir() / "general_task_benchmark" / "ema_holdout10_e1_e5_e10_full_h.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n")
    (_output() / "summary.json").write_text(
        json.dumps({"protocol": PROTOCOL, "complete": complete, "sizes": list(SIZES), "tasks": summary_rows}, indent=2)
        + "\n"
    )
    print(report.read_text(), flush=True)
    return report


def _cell(item: dict) -> str:
    if not item["n_episodes"]:
        return "—"
    return f"{item['n_success']}/{item['n_episodes']}"


def main() -> int:
    _silence_rollout_progress()
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--tasks", nargs="*", default=None)
    args = parser.parse_args()
    apply_default_env()
    output = _output()
    output.mkdir(parents=True, exist_ok=True)
    held_out = _held_out()
    if args.report_only:
        write_report(held_out)
        return 0
    tasks = list(args.tasks) if args.tasks else list(held_out)
    for task in tasks:
        if task not in held_out:
            raise SystemExit(f"{task} is not a seed-42 holdout task")
        for size in SIZES:
            if not _compressor_path(task, size).exists():
                raise SystemExit(f"missing compressor E{size} eval {_compressor_path(task, size)}")

    rates = {
        row["task"]: float(row["p_calibration"])
        for row in json.loads((results_dir() / "general_task_benchmark" / "steering_manifest.json").read_text())["tasks"]
    }
    import yaml

    config = yaml.safe_load((ROOT / "configs" / "general_task_benchmark.yaml").read_text())
    (output / "config.json").write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "held_out": held_out,
                "method": "intention_k3",
                "encoder": "full_h",
                "compressor": None,
                "sizes": list(SIZES),
                "acquisition_seed": ACQUISITION_SEED,
                "replan": REPLAN_INTERVAL,
                "chunk_size": CHUNK,
                "steer_steps": STEER_STEPS,
                "candidates": CANDIDATES,
                "intention_horizon": HORIZON,
                "memory_scale": MEMORY_SCALE,
                "path_invariant_scale": False,
            },
            indent=2,
        )
        + "\n"
    )

    for task in tasks:
        dataset = dataset_dir_for(task)
        manifest = load_manifest(dataset / "manifest.json")
        online_ids = list(manifest["roles"]["online_eval"])[:EPISODES]
        if len(online_ids) != EPISODES:
            raise SystemExit(f"{task} has {len(online_ids)} online_eval episodes")
        pending = [size for size in SIZES if _complete(_log_path(task, size), online_ids) is None]
        if not pending:
            print(f"skip {task}", flush=True)
            write_report(held_out)
            continue
        pool = load_bank(holdout_root() / "banks" / task / "m300.npz")
        unique = list(dict.fromkeys(pool["episode_id"]))
        nested = nested_memory_episodes(unique, SIZES, ACQUISITION_SEED)
        assert_episode_roles_disjoint(nested[max(SIZES)], online_ids)
        full_pool = _full_h_pool(task, pool, nested[max(SIZES)], manifest)
        runtime = load_runtime(task, config["policy"], args.device)
        policy = runtime["policy"]
        if int(policy.config.chunk_size) != CHUNK:
            raise SystemExit(f"{task} chunk size is {policy.config.chunk_size}")
        policy.config.n_action_steps = REPLAN_INTERVAL
        policy.reset()
        try:
            for size in pending:
                memory_ids = nested[size]
                bank = materialize_condition(full_pool, memory_ids)
                log_path = _log_path(task, size)
                log_path.parent.mkdir(parents=True, exist_ok=True)
                done = {row["episode_id"] for row in (read_jsonl(log_path) if log_path.exists() else [])}
                for episode_id in online_ids:
                    if episode_id in done:
                        continue
                    record = manifest["episodes"][episode_id]
                    steerer = _make_full_h_steerer(runtime, bank, rates[task])
                    if steerer.encoder != "full_h" or steerer.compressor is not None:
                        raise SystemExit(f"{task} n={size} is not full_h without a compressor")
                    if not isinstance(steerer, RetrievedActionSteerer):
                        raise SystemExit(f"{task} n={size} did not build a retrieved steerer")
                    steerer.install()
                    try:
                        episode = _rollout(
                            runtime,
                            int(record["seed"]),
                            int(record["seed"]),
                            None,
                            expected_fingerprint=str(record["config_fingerprint"]),
                            fingerprint_version=int(
                                record.get("fingerprint_version") or manifest.get("fingerprint_version") or 1
                            ),
                            task=task,
                        )
                        plans = _plans(steerer)
                    finally:
                        steerer.uninstall()
                    stored = {
                        "protocol": PROTOCOL,
                        "method": "intention_k3",
                        "encoder": "full_h",
                        "task": task,
                        "memory_size": size,
                        "episode_id": episode_id,
                        "seed": int(record["seed"]),
                        "success": bool(episode["success"]),
                        "n_steps": int(episode["n_steps"]),
                        "n_memory_episodes": len(memory_ids),
                        "n_memory_windows": len(bank["episode_id"]),
                        "embedding_dim": int(bank["z"].shape[-1]),
                        "n_steered_chunks": steerer.n_chunks,
                        "mean_selected_cosine": _mean(
                            [float(row["selected_cosine"]) for row in plans if row.get("selected_cosine") is not None]
                        ),
                    }
                    append_unique_jsonl(log_path, stored, "episode_id")
                    print(
                        f"full_h E{size} {task} {episode_id}: success={stored['success']} steps={stored['n_steps']}",
                        flush=True,
                    )
                if _complete(log_path, online_ids) is None:
                    raise SystemExit(f"{log_path} is still incomplete")
                write_report(held_out)
        finally:
            runtime["env"].close()
    write_report(held_out)
    print("EMA_HOLDOUT10_E_FULL_H_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
