#!/usr/bin/env python3
"""Diffusion and retrieval ablations on tasks where PCA-8 lagged Base A20.

Intention arms keep intention_k3 on nested PCA-8 E50. One replaces velocity
steering with RtS t0=0.6 initialization. Cutoff arms keep velocity steering
but turn it off at t<=0.2 or t<=0.1. ``rts_top10_dtw`` uses RtS retrieval
(cosine top-10, DTW, elite softmax) with our velocity steering.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.continual import REPLAN_INTERVAL, assert_episode_roles_disjoint  # noqa: E402
from robot_memory.general_benchmark import append_unique_jsonl, read_jsonl  # noqa: E402
from robot_memory.linear_projections import DEFAULT_PROJECTION_WIDTH  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.adaptive_steering import gamma_schedule, steering_exponent  # noqa: E402
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.policy_runtime import action_norm_signature, load_runtime  # noqa: E402
from robot_memory.retrieve_then_steer import EliteDTWRetriever, HOLDOUT_RTS  # noqa: E402
from robot_memory.retrieved_steering import RetrievedActionSteerer  # noqa: E402
from robot_memory.task_roster import tier_of  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from eval_cross_task_smoothness import _silence_rollout_progress  # noqa: E402
from eval_ema_holdout10_e50_full_h import _base_a20  # noqa: E402
from eval_ema_holdout10_one_memory import EPISODES, _held_out, _mean, _rate  # noqa: E402
from eval_ema_intention_m50 import CHUNK, MEMORY_SCALE, STEER_STEPS, _plans  # noqa: E402
from eval_holdout10_representation_ablation import (  # noqa: E402
    _eval_path as _ours_eval_path,
    _key_transform,
    _make_projected_steerer,
    _pca_path,
)
from eval_holdout10_retrieve_then_steer import _eval_path as _rts_eval_path, pca8_bank  # noqa: E402
from eval_kv_steering import _rollout  # noqa: E402
from eval_schedule_grid import _complete  # noqa: E402

PROTOCOL = "holdout10-diffusion-ablation"
ENCODER = f"pca{DEFAULT_PROJECTION_WIDTH}"
TASKS = ("dial-turn-v3", "hammer-v3", "reach-v3")
METHODS = (
    "intention_rts_init",
    "intention_steer_t02",
    "intention_steer_t01",
    "rts_top10_dtw",
)
STEER_CUTOFF = {
    "intention_steer_t02": 0.2,
    "intention_steer_t01": 0.1,
}
FLOW_INIT_T0 = float(HOLDOUT_RTS["t0"])


def _output() -> Path:
    return results_dir() / "general_task_benchmark" / "holdout10_diffusion_ablation"


def _eval_path(method: str, task: str) -> Path:
    return _output() / "eval" / method / f"{task}.jsonl"


def _ours_path(task: str) -> Path:
    return _ours_eval_path(ENCODER, 50, task, exponent="adaptive")


def _make_elite_steerer(runtime, bank, rate: float):
    import torch

    policy = runtime["policy"]
    mean_std = action_norm_signature(runtime["normalizer"])
    mean = torch.tensor(mean_std["mean"][:4], dtype=torch.float32)
    std = torch.tensor(mean_std["std"][:4], dtype=torch.float32)
    retriever = EliteDTWRetriever(
        bank["z"],
        bank["action_chunk"],
        episode_ids=list(bank["episode_id"]),
        task_ids=list(bank["task_id"]),
        timesteps=[int(value) for value in bank["timestep"].tolist()],
    )
    return RetrievedActionSteerer(
        policy,
        None,
        "projected_h",
        retriever,
        beta=1.0,
        schedule=gamma_schedule(rate),
        schedule_from_cosine=lambda cosine, success_rate=rate: steering_exponent(success_rate, cosine),
        steer_steps=STEER_STEPS,
        record_plans=True,
        memory_scale=MEMORY_SCALE,
        action_mean=mean,
        action_std=std,
        key_transform=_key_transform(ENCODER, 0),
    )


def _make_steerer(runtime, bank, rate: float, method: str):
    if method == "rts_top10_dtw":
        return _make_elite_steerer(runtime, bank, rate)
    transform = _key_transform(ENCODER, 0)
    steerer = _make_projected_steerer(runtime, bank, rate, transform, exponent="adaptive")
    if method == "intention_rts_init":
        steerer.flow_init_t0 = FLOW_INIT_T0
        steerer.steer_time_min = None
    elif method in STEER_CUTOFF:
        steerer.steer_time_min = float(STEER_CUTOFF[method])
        steerer.flow_init_t0 = None
    else:
        raise SystemExit(method)
    return steerer


def write_report(tasks: list[str]) -> Path:
    lines = [
        "# Intention diffusion ablations (PCA-8 E50)",
        "",
        "Tasks where nested PCA-8 intention or RtS-adapted lagged unsteered Base A20. "
        "New arms keep `intention_k3` (cosine top-3, five-step direction, steer-25 mask, "
        f"weight 1.0) on nested PCA-{DEFAULT_PROJECTION_WIDTH} E50. "
        f"`intention_rts_init` replaces velocity steering with RtS t0={FLOW_INIT_T0} mixing "
        "and 6 unsteered Euler steps (plus one t=1 intention evaluation). "
        "`intention_steer_t02` / `intention_steer_t01` keep velocity steering but set gamma=0 "
        "at t≤0.2 or t≤0.1 (10 Euler evals; the chain then lands at t=0). "
        "`rts_top10_dtw` is cosine top-10 + DTW elite softmax on PCA-8, with our velocity steering "
        "(no t0 mix, no intention rerank).",
        "",
        "| Task | Base A20 | Ours PCA-8 | RtS-adapted | Intention+RtS init | t≤0.2 off | t≤0.1 off | Top-10 DTW + steer |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rows = []
    for task in tasks:
        base = _base_a20(task)
        ours = _rate(read_jsonl(_ours_path(task))) if _ours_path(task).exists() else {
            "n_episodes": 0, "n_success": 0, "success_rate": 0.0
        }
        rts = _rate(read_jsonl(_rts_eval_path(task))) if _rts_eval_path(task).exists() else {
            "n_episodes": 0, "n_success": 0, "success_rate": 0.0
        }
        init = _rate(read_jsonl(_eval_path("intention_rts_init", task))) if _eval_path("intention_rts_init", task).exists() else {
            "n_episodes": 0, "n_success": 0, "success_rate": 0.0
        }
        cutoff02 = _rate(read_jsonl(_eval_path("intention_steer_t02", task))) if _eval_path("intention_steer_t02", task).exists() else {
            "n_episodes": 0, "n_success": 0, "success_rate": 0.0
        }
        cutoff01 = _rate(read_jsonl(_eval_path("intention_steer_t01", task))) if _eval_path("intention_steer_t01", task).exists() else {
            "n_episodes": 0, "n_success": 0, "success_rate": 0.0
        }
        dtw = _rate(read_jsonl(_eval_path("rts_top10_dtw", task))) if _eval_path("rts_top10_dtw", task).exists() else {
            "n_episodes": 0, "n_success": 0, "success_rate": 0.0
        }
        rows.append(
            {
                "task": task,
                "tier": tier_of(task),
                "base_a20": base,
                "ours": ours,
                "rts": rts,
                "intention_rts_init": init,
                "intention_steer_t02": cutoff02,
                "intention_steer_t01": cutoff01,
                "rts_top10_dtw": dtw,
            }
        )

        def cell(item: dict) -> str:
            if not item["n_episodes"]:
                return "—"
            return f"{item['n_success']}/{item['n_episodes']}"

        lines.append(
            f"| `{task}` | {cell(base)} | {cell(ours)} | {cell(rts)} | {cell(init)} | {cell(cutoff02)} | {cell(cutoff01)} | {cell(dtw)} |"
        )

    def macro(key: str) -> float | None:
        rates = [row[key]["success_rate"] for row in rows if row[key]["n_episodes"]]
        if len(rates) != len(rows):
            return None
        return sum(rates) / len(rates)

    lines.append("")
    parts = []
    for key, label in (
        ("base_a20", "Base A20"),
        ("ours", "Ours PCA-8"),
        ("rts", "RtS-adapted"),
        ("intention_rts_init", "Intention+RtS init"),
        ("intention_steer_t02", "Intention t≤0.2 off"),
        ("intention_steer_t01", "Intention t≤0.1 off"),
        ("rts_top10_dtw", "Top-10 DTW + steer"),
    ):
        value = macro(key)
        if value is not None:
            parts.append(f"{label} {value:.3f}")
    if parts:
        lines.append("Macro over these three tasks: " + ", ".join(parts) + ".")
        lines.append("")
    report = reports_dir() / "general_task_benchmark" / "holdout10_diffusion_ablation.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n")
    complete = bool(rows) and all(
        row["intention_rts_init"]["n_episodes"] == EPISODES
        and row["intention_steer_t02"]["n_episodes"] == EPISODES
        and row["intention_steer_t01"]["n_episodes"] == EPISODES
        and row["rts_top10_dtw"]["n_episodes"] == EPISODES
        for row in rows
    )
    (_output() / "summary.json").write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "complete": complete,
                "encoder": ENCODER,
                "tasks": rows,
                "steer_time_min": STEER_CUTOFF,
                "flow_init_t0": FLOW_INIT_T0,
                "steer_steps": STEER_STEPS,
            },
            indent=2,
        )
        + "\n"
    )
    print(report.read_text(), flush=True)
    return report


def evaluate(args) -> None:
    import yaml

    held = set(_held_out())
    tasks = list(args.tasks) if args.tasks else list(TASKS)
    methods = list(args.methods) if args.methods else list(METHODS)
    for task in tasks:
        if task not in held:
            raise SystemExit(f"{task} is not a seed-42 holdout task")
        if task not in TASKS:
            raise SystemExit(f"{task} is outside the diffusion-ablation set {TASKS}")
    for method in methods:
        if method not in METHODS:
            raise SystemExit(f"unknown method {method}")
    rates = {
        row["task"]: float(row["p_calibration"])
        for row in json.loads((results_dir() / "general_task_benchmark" / "steering_manifest.json").read_text())["tasks"]
    }
    config = yaml.safe_load((ROOT / "configs" / "general_task_benchmark.yaml").read_text())
    _output().mkdir(parents=True, exist_ok=True)
    (_output() / "config.json").write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "encoder": ENCODER,
                "tasks": tasks,
                "methods": methods,
                "memory": "nested target-task E50 seed 0",
                "replan": REPLAN_INTERVAL,
                "steer_steps": STEER_STEPS,
                "flow_init_t0": FLOW_INIT_T0,
                "steer_time_min": STEER_CUTOFF,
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
        pending = [method for method in methods if _complete(_eval_path(method, task), online_ids) is None]
        if not pending:
            print(f"skip {task}", flush=True)
            write_report(list(TASKS))
            continue
        bank = pca8_bank(task, manifest)
        assert_episode_roles_disjoint(list(dict.fromkeys(bank["episode_id"])), online_ids)
        runtime = load_runtime(task, config["policy"], args.device)
        policy = runtime["policy"]
        if int(policy.config.chunk_size) != CHUNK:
            raise SystemExit(f"{task} chunk size is {policy.config.chunk_size}")
        policy.config.n_action_steps = REPLAN_INTERVAL
        policy.reset()
        try:
            for method in pending:
                path = _eval_path(method, task)
                path.parent.mkdir(parents=True, exist_ok=True)
                done = {row["episode_id"] for row in (read_jsonl(path) if path.exists() else [])}
                for episode_id in online_ids:
                    if episode_id in done:
                        continue
                    record = manifest["episodes"][episode_id]
                    steerer = _make_steerer(runtime, bank, rates[task], method)
                    if steerer.encoder != "projected_h" or steerer.compressor is not None:
                        raise SystemExit(f"{method} is not projected_h")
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
                        "method": method,
                        "encoder": ENCODER,
                        "task": task,
                        "memory_size": 50,
                        "episode_id": episode_id,
                        "seed": int(record["seed"]),
                        "success": bool(episode["success"]),
                        "n_steps": int(episode["n_steps"]),
                        "n_memory_episodes": len(set(bank["episode_id"])),
                        "n_memory_windows": len(bank["episode_id"]),
                        "embedding_dim": DEFAULT_PROJECTION_WIDTH,
                        "n_steered_chunks": steerer.n_chunks,
                        "flow_init_t0": FLOW_INIT_T0 if method == "intention_rts_init" else None,
                        "steer_time_min": STEER_CUTOFF.get(method),
                        "mean_selected_cosine": _mean(
                            [float(row["selected_cosine"]) for row in plans if row.get("selected_cosine") is not None]
                        ),
                    }
                    append_unique_jsonl(path, stored, "episode_id")
                    print(
                        f"{method} {task} {episode_id}: success={stored['success']} steps={stored['n_steps']}",
                        flush=True,
                    )
                if _complete(path, online_ids) is None:
                    raise SystemExit(f"{path} is still incomplete")
                write_report(list(TASKS))
        finally:
            runtime["env"].close()
    write_report(list(TASKS))


def main() -> int:
    _silence_rollout_progress()
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mode", choices=("eval", "report"), default="eval")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--methods", nargs="*", default=None)
    args = parser.parse_args()
    apply_default_env()
    _output().mkdir(parents=True, exist_ok=True)
    if not _pca_path(DEFAULT_PROJECTION_WIDTH).exists():
        raise SystemExit(f"missing PCA-{DEFAULT_PROJECTION_WIDTH}")
    if args.mode == "report":
        write_report(list(TASKS))
        return 0
    evaluate(args)
    print("HOLDOUT10_DIFFUSION_ABLATION_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
