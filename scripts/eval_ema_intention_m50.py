#!/usr/bin/env python3
"""Cross-task EMA top-3 intention reranking on the shared 50-episode bank.

One arm, 35 tasks, 100 held-out episodes. The memory trajectories are the
published shared bank. Retrieval uses the cross-task EMA compressor and its
EMA mean. The shortlist is the cosine top 3. Five-step direction reranking
picks one chunk, and the steering exponent uses that chunk's cosine.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.adaptive_steering import gamma_schedule, steering_exponent  # noqa: E402
from robot_memory.general_benchmark import append_unique_jsonl, read_jsonl  # noqa: E402
from robot_memory.intent_steering import IntentionReranker  # noqa: E402
from robot_memory.manifest import file_sha256, load_manifest  # noqa: E402
from robot_memory.memory_bank import load_bank  # noqa: E402
from robot_memory.motion_metrics import action_variation  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.policy_runtime import action_norm_signature, load_runtime  # noqa: E402
from robot_memory.retrieved_steering import CosineRetriever, RetrievedActionSteerer  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS, FROZEN_TIER  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from eval_kv_steering import _load_encoder, _rollout  # noqa: E402

PROTOCOL = "ema-cross-task-k3-direction-s25-a20"
EPISODES = 100
REPLAN = 20
STEER_STEPS = 25
CHUNK = 50
CANDIDATES = 3
HORIZON = 5
MEMORY_SCALE = 1.0
DIRECTION_STATS = {
    "cosine": {"mean": 0.0, "std": 1.0, "zero_std": False, "n": 0},
    "l2": {"mean": 0.0, "std": 1.0, "zero_std": False, "n": 0},
    "direction": {"mean": 0.0, "std": 1.0, "zero_std": False, "n": 0},
    "displacement": {"mean": 0.0, "std": 1.0, "zero_std": False, "n": 0},
}


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _reference_rows(task: str) -> tuple[dict[str, bool], dict[str, bool]]:
    root = results_dir() / "general_task_benchmark" / "sync20_mask25" / task
    base = {row["episode_id"]: bool(row["success"]) for row in read_jsonl(root / "base_a20.jsonl")}
    steered = {row["episode_id"]: bool(row["success"]) for row in read_jsonl(root / "last_h_m50_a20_s25.jsonl")}
    return base, steered


def _verify_bank(bank: dict, checkpoint: Path) -> dict:
    import numpy as np

    reference = load_bank(results_dir() / "general_task_benchmark" / "banks" / "shared_m50.npz")
    if bank["episode_id"] != reference["episode_id"]:
        raise SystemExit("cross-task EMA bank episode ids differ from the published shared bank")
    if not np.array_equal(bank["timestep"], reference["timestep"]):
        raise SystemExit("cross-task EMA bank timesteps differ from the published shared bank")
    if not np.allclose(bank["action_chunk"], reference["action_chunk"]):
        raise SystemExit("cross-task EMA bank action chunks differ from the published shared bank")
    if np.allclose(bank["z"], reference["z"]):
        raise SystemExit("cross-task EMA bank embeddings match the original Last-H bank")
    metadata = bank["metadata"]
    digest = file_sha256(checkpoint)
    if metadata.get("compressor_sha256") != digest:
        raise SystemExit(
            f"bank checkpoint sha {metadata.get('compressor_sha256')} != file sha {digest}"
        )
    if not metadata.get("ema_centered"):
        raise SystemExit("cross-task EMA bank is not marked ema_centered")
    unique = list(dict.fromkeys(bank["episode_id"]))
    tasks = sorted(set(bank["task_id"]))
    if len(unique) != 50 * 35 or tasks != sorted(EVAL_TASKS):
        raise SystemExit(f"expected 1750 episodes over the 35 tasks, got {len(unique)} episodes and {len(tasks)} tasks")
    return {
        "reference_bank": "results/general_task_benchmark/banks/shared_m50.npz",
        "ema_bank": "results/general_task_benchmark/compressor_ema_cross_task/banks/shared_m50.npz",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": digest,
        "n_windows": len(bank["episode_id"]),
        "n_episodes": len(unique),
        "episodes_per_task": 50,
        "episode_ids_match": True,
        "timesteps_match": True,
        "action_chunks_match": True,
        "embeddings_replaced": True,
        "ema_centered": True,
        "ema_momentum": metadata.get("ema_momentum"),
        "task_filter": False,
    }


def _plans(steerer) -> list[dict]:
    rows = []
    for plan in steerer.plan_log:
        diagnostics = plan.get("diagnostics") or {}
        rows.append(
            {
                "selected_cosine": diagnostics.get("retrieval_cosine", diagnostics.get("selected_cosine")),
                "top1_cosine": diagnostics.get("top1_cosine"),
                "selected_direction": diagnostics.get("selected_direction"),
                "selected_direction_valid": diagnostics.get("selected_direction_valid"),
                "selected_prefix_rank": diagnostics.get("selected_prefix_rank"),
                "selected_source_task": diagnostics.get("selected_source_task"),
                "gamma_exponent": diagnostics.get("gamma_exponent"),
                "exponent_source": diagnostics.get("exponent_source"),
                "intent_kept": diagnostics.get("intent_kept"),
                "retrieval_s": plan.get("retrieval_s"),
                "planning_s": plan.get("planning_s"),
            }
        )
    return rows


def _episode_record(task: str, episode_id: str, seed: int, fingerprint: str, episode: dict, plans: list[dict]) -> dict:
    import numpy as np

    cosines = [float(row["selected_cosine"]) for row in plans if row.get("selected_cosine") is not None]
    directions = [float(row["selected_direction"]) for row in plans if row.get("selected_direction") is not None]
    valid = [row for row in plans if row.get("selected_direction_valid") is not None]
    ranks = [int(row["selected_prefix_rank"]) for row in plans if row.get("selected_prefix_rank") is not None]
    sources = [row.get("selected_source_task") for row in plans if row.get("selected_source_task")]
    exponents = [float(row["gamma_exponent"]) for row in plans if row.get("gamma_exponent") is not None]
    retrieval_s = [float(row["retrieval_s"]) for row in plans if row.get("retrieval_s") is not None]
    planning_s = [float(row["planning_s"]) for row in plans if row.get("planning_s") is not None]
    action = episode.get("action")
    smoothness = None
    if action is not None:
        values = np.asarray(action, dtype=np.float64)
        if values.ndim == 2 and values.shape[1] >= 3:
            xyz = action_variation(values[:, :3])
            gripper = action_variation(values[:, 3:4]) if values.shape[1] >= 4 else {}
            smoothness = {
                "xyz_rms_delta": xyz.get("rms_delta"),
                "xyz_rms_delta2": xyz.get("rms_delta2"),
                "gripper_rms_delta": gripper.get("rms_delta"),
            }
    return {
        "protocol": PROTOCOL,
        "task": task,
        "episode_id": episode_id,
        "seed": seed,
        "config_fingerprint": fingerprint,
        "success": bool(episode["success"]),
        "n_steps": int(episode["n_steps"]),
        "sum_reward": episode["sum_reward"],
        "max_reward": episode["max_reward"],
        "wall_seconds": episode["wall_seconds"],
        "n_plans": len(plans),
        "mean_selected_cosine": _mean(cosines),
        "mean_direction": _mean(directions),
        "direction_valid_rate": None if not valid else sum(bool(row["selected_direction_valid"]) for row in valid) / len(valid),
        "mean_selected_prefix_rank": _mean([float(rank) for rank in ranks]),
        "target_task_fraction": None if not sources else sum(source == task for source in sources) / len(sources),
        "mean_gamma_exponent": _mean(exponents),
        "mean_retrieval_s": _mean(retrieval_s),
        "mean_planning_s": _mean(planning_s),
        "smoothness": smoothness,
        "plans": plans,
    }


def _paired(reference: dict[str, bool], rows: list[dict]) -> dict:
    rescued = lost = compared = 0
    for row in rows:
        if row["episode_id"] not in reference:
            continue
        compared += 1
        if row["success"] and not reference[row["episode_id"]]:
            rescued += 1
        elif reference[row["episode_id"]] and not row["success"]:
            lost += 1
    return {"compared": compared, "rescued": rescued, "lost": lost}


def write_report(output: Path, report_path: Path) -> None:
    lines = [
        "# Cross-task EMA top-3 intention reranking",
        "",
        "One new arm on the published 35-task, 100-episode roster. The unsteered replan-20 baseline and the original Last-H top-1 run are reused from `results/general_task_benchmark/sync20_mask25/`.",
        "",
        "Retrieval is the cross-task EMA compressor on the same 50 episodes per task, including the target task. The cosine top 3 are reranked by five-step direction agreement. One chunk is executed. The exponent is `clip(r / beta, 0.05, 4)`, with beta the selected chunk's cosine. Steering covers 25 steps and the policy replans every 20.",
        "",
        "| Task | Tier | Base | Original top-1 | EMA intention | Vs base | Vs top-1 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    totals = {name: {"success": 0, "n": 0, "rescued_base": 0, "lost_base": 0, "rescued_top1": 0, "lost_top1": 0} for name in ("medium", "hard", "very_hard", "all")}
    metric_rows = []
    for task in EVAL_TASKS:
        path = output / task / "episodes.jsonl"
        rows = read_jsonl(path) if path.exists() else []
        tier = FROZEN_TIER[task]
        base, top1 = _reference_rows(task)
        base_success = sum(base.values())
        top1_success = sum(top1.values())
        new_success = sum(bool(row["success"]) for row in rows)
        versus_base = _paired(base, rows)
        versus_top1 = _paired(top1, rows)
        lines.append(
            f"| `{task}` | {tier} | {base_success}/100 | {top1_success}/100 | {new_success}/{len(rows)} | "
            f"{versus_base['rescued'] - versus_base['lost']:+d} | {versus_top1['rescued'] - versus_top1['lost']:+d} |"
        )
        for key in (tier, "all"):
            totals[key]["success"] += new_success
            totals[key]["n"] += len(rows)
            totals[key]["rescued_base"] += versus_base["rescued"]
            totals[key]["lost_base"] += versus_base["lost"]
            totals[key]["rescued_top1"] += versus_top1["rescued"]
            totals[key]["lost_top1"] += versus_top1["lost"]
        if rows:
            metric_rows.append(rows)
    lines.extend(["", "## Tiers", "", "| Tier | Episodes | Success | Rescued vs base | Lost vs base | Rescued vs top-1 | Lost vs top-1 |", "|---|---:|---:|---:|---:|---:|---:|"])
    for tier in ("medium", "hard", "very_hard", "all"):
        item = totals[tier]
        rate = "—" if item["n"] == 0 else f"{item['success'] / item['n']:.1%}"
        lines.append(
            f"| {tier} | {item['n']} | {rate} | {item['rescued_base']} | {item['lost_base']} | {item['rescued_top1']} | {item['lost_top1']} |"
        )
    flat = [row for rows in metric_rows for row in rows]

    def metric(name: str) -> str:
        values = [float(row[name]) for row in flat if row.get(name) is not None]
        if not values:
            return "—"
        return f"{sum(values) / len(values):.3f}"

    def smooth(name: str) -> str:
        values = []
        for row in flat:
            value = (row.get("smoothness") or {}).get(name)
            if value is not None:
                values.append(float(value))
        if not values:
            return "—"
        return f"{sum(values) / len(values):.4f}"

    lines.extend(
        [
            "",
            "## Retrieval and motion",
            "",
            f"Episodes recorded: {len(flat)}.",
            "",
            f"- Mean selected cosine: {metric('mean_selected_cosine')}",
            f"- Mean five-step direction agreement: {metric('mean_direction')}",
            f"- Direction-valid rate: {metric('direction_valid_rate')}",
            f"- Mean selected cosine rank: {metric('mean_selected_prefix_rank')}",
            f"- Target-task retrieval fraction: {metric('target_task_fraction')}",
            f"- Mean retrieval time: {metric('mean_retrieval_s')} s",
            f"- Mean planning time: {metric('mean_planning_s')} s",
            f"- XYZ command RMS step: {smooth('xyz_rms_delta')}",
            f"- XYZ command RMS second difference: {smooth('xyz_rms_delta2')}",
            f"- Gripper RMS step: {smooth('gripper_rms_delta')}",
            "",
            "The published unsteered replan-20 rate on these 3,500 episodes is 46.3%, and the original top-1 shared-bank rate is 61.2%. A tier rate above is only over episodes this run has finished.",
            "",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n")


def _make_steerer(runtime, bank, module, rate: float):
    import torch

    policy = runtime["policy"]
    mean_std = action_norm_signature(runtime["normalizer"])
    mean = torch.tensor(mean_std["mean"][:4], dtype=torch.float32)
    std = torch.tensor(mean_std["std"][:4], dtype=torch.float32)
    retriever = CosineRetriever(
        bank["z"],
        bank["action_chunk"],
        episode_ids=list(bank["episode_id"]),
        task_ids=list(bank["task_id"]),
        timesteps=[int(value) for value in bank["timestep"].tolist()],
        allowed_tasks=None,
        center_mean=module.center_mean,
        top_k=1,
        mode="top1",
    )
    reranker = IntentionReranker(
        retriever,
        signal="direction",
        stats=DIRECTION_STATS,
        mean=mean,
        std=std,
        horizon=HORIZON,
        candidate_m=CANDIDATES,
        blend="top1",
        abstain=False,
    )
    return RetrievedActionSteerer(
        policy,
        module,
        "last_h",
        reranker,
        beta=1.0,
        schedule=gamma_schedule(rate),
        schedule_from_cosine=lambda cosine, success_rate=rate: steering_exponent(success_rate, cosine),
        steer_steps=STEER_STEPS,
        representation=getattr(module, "feature_representation", "vlm_prefix_output"),
        record_plans=True,
        memory_scale=MEMORY_SCALE,
        action_mean=mean,
        action_std=std,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    apply_default_env()
    import yaml

    benchmark = results_dir() / "general_task_benchmark"
    output = args.output or (benchmark / "ema_intention_m50")
    report_path = args.report or (ROOT / "reports" / "general_task_benchmark" / "ema_intention_m50.md")
    output.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        write_report(output, report_path)
        print(f"wrote {report_path}", flush=True)
        return 0

    checkpoint = benchmark / "compressor_ema_cross_task" / "checkpoints" / "general_last_h_ema_cross_task.pt"
    bank_path = benchmark / "compressor_ema_cross_task" / "banks" / "shared_m50.npz"
    bank = load_bank(bank_path)
    verification = _verify_bank(bank, checkpoint)
    manifest_path = benchmark / "steering_manifest.json"
    rates = {row["task"]: float(row["p_calibration"]) for row in json.loads(manifest_path.read_text())["tasks"]}
    missing = [task for task in EVAL_TASKS if task not in rates]
    if missing:
        raise SystemExit(f"steering manifest is missing {missing}")
    config = yaml.safe_load((ROOT / "configs" / "general_task_benchmark.yaml").read_text())
    protocol = {
        "protocol": PROTOCOL,
        "policy": config["policy"],
        "tasks": list(EVAL_TASKS),
        "episodes_per_task": EPISODES,
        "replan": REPLAN,
        "chunk_size": CHUNK,
        "steer_steps": STEER_STEPS,
        "memory_scale": MEMORY_SCALE,
        "candidates": CANDIDATES,
        "intention_horizon": HORIZON,
        "blend": "top1",
        "signal": "direction",
        "direction_standardizer": "identity",
        "exponent": "clip(r / selected_cosine, 0.05, 4)",
        "include_target_task": True,
        "flow_seed": "environment seed",
        "bank": verification,
    }
    (output / "config.json").write_text(json.dumps(protocol, indent=2) + "\n")
    module = _load_encoder(
        benchmark / "compressor_ema_cross_task",
        "last_h",
        args.device,
        checkpoint_path=checkpoint,
    )
    if module.center_mean is None:
        raise SystemExit("cross-task EMA checkpoint did not load an EMA center")
    for index, task in enumerate(EVAL_TASKS, start=1):
        dataset = dataset_dir_for(task)
        manifest = load_manifest(dataset / "manifest.json")
        online_ids = list(manifest["roles"]["online_eval"])
        if len(online_ids) < EPISODES:
            raise SystemExit(f"{task} has {len(online_ids)} online_eval episodes")
        online_ids = online_ids[:EPISODES]
        reference_base, _reference_top1 = _reference_rows(task)
        if list(reference_base) != online_ids:
            raise SystemExit(f"{task} sync20 episode order does not match online_eval[:100]")
        log_path = output / task / "episodes.jsonl"
        existing = read_jsonl(log_path) if log_path.exists() else []
        if any(row.get("protocol") != PROTOCOL for row in existing):
            raise SystemExit(f"{log_path} contains a different protocol")
        done = {row["episode_id"] for row in existing}
        if done >= set(online_ids):
            print(f"[{index}/35] skip {task}", flush=True)
            write_report(output, report_path)
            continue
        runtime = load_runtime(task, config["policy"], args.device)
        policy = runtime["policy"]
        if int(policy.config.chunk_size) != CHUNK:
            raise SystemExit(f"{task} chunk size is {policy.config.chunk_size}, expected {CHUNK}")
        policy.config.n_action_steps = REPLAN
        policy.reset()
        try:
            for episode_id in online_ids:
                if episode_id in done:
                    continue
                record = manifest["episodes"][episode_id]
                seed = int(record["seed"])
                steerer = _make_steerer(runtime, bank, module, rates[task])
                steerer.install()
                try:
                    episode = _rollout(
                        runtime,
                        seed,
                        seed,
                        None,
                        expected_fingerprint=str(record["config_fingerprint"]),
                        fingerprint_version=int(record.get("fingerprint_version") or manifest.get("fingerprint_version") or 1),
                        task=task,
                        return_actions=True,
                    )
                    plans = _plans(steerer)
                finally:
                    steerer.uninstall()
                stored = _episode_record(task, episode_id, seed, str(record["config_fingerprint"]), episode, plans)
                append_unique_jsonl(log_path, stored, "episode_id")
                print(
                    f"[{index}/35] {task} {episode_id} success={stored['success']} steps={stored['n_steps']}",
                    flush=True,
                )
        finally:
            runtime["env"].close()
        write_report(output, report_path)
        print(f"[{index}/35] done {task}", flush=True)
    print("ALL_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
