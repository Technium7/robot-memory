#!/usr/bin/env python3
"""PCA-8 nested E50 method compare on all 35 EVAL_TASKS.

Default retrieval encoder is the existing 40-task Last-H PCA-8 fit
(125,386 windows). Frozen SmolVLA. Nested same-task E50, replan 20.

Conditions:
  default — intention top-3 (reuse pca8_e50_remaining / holdout pca8 n50; never re-run)
  top1    — cosine top-1, no intention rerank (missing on holdout-10, so run all 35)
  t01     — intention top-3 with gamma=0 at t<=0.1 (reuse holdout-10; run remaining-25)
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
from robot_memory.continual import REPLAN_INTERVAL, assert_episode_roles_disjoint  # noqa: E402
from robot_memory.general_benchmark import append_unique_jsonl, read_jsonl  # noqa: E402
from robot_memory.linear_projections import (  # noqa: E402
    DEFAULT_PROJECTION_WIDTH,
    DEFAULT_RETRIEVAL_ENCODER,
)
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.memory_bank import load_bank  # noqa: E402
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.policy_runtime import action_norm_signature, load_runtime  # noqa: E402
from robot_memory.retrieved_steering import CosineRetriever, RetrievedActionSteerer  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS, tier_of  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from eval_cross_task_smoothness import _silence_rollout_progress  # noqa: E402
from eval_ema_holdout10_e50_full_h import _base_a20  # noqa: E402
from eval_ema_holdout10_one_memory import EPISODES, _held_out, _mean, _rate  # noqa: E402
from eval_ema_intention_m50 import CHUNK, MEMORY_SCALE, STEER_STEPS, _plans  # noqa: E402
from eval_holdout10_diffusion_ablation import STEER_CUTOFF  # noqa: E402
from eval_holdout10_intention_t01 import _eval_path as _holdout_t01_path  # noqa: E402
from eval_holdout10_representation_ablation import SIZES, _key_transform  # noqa: E402
from eval_kv_steering import _rollout  # noqa: E402
from eval_pca8_e50_remaining import (  # noqa: E402
    ENCODER,
    MEMORY_SIZE,
    _eval_path as _default_eval_path,
    _m300_path,
    _pca8_bank,
    nested_ids,
    remaining_eval_tasks,
    require_pca8_fit,
)
from eval_schedule_grid import _complete  # noqa: E402

PROTOCOL = "pca8-e50-method-compare"
RUN_METHODS = ("top1", "t01")
ALL_METHODS = ("default", "top1", "t01")
STEER_TIME_MIN = float(STEER_CUTOFF["intention_steer_t01"])


def _output() -> Path:
    return results_dir() / "general_task_benchmark" / "pca8_e50_method_compare"


def method_eval_path(method: str, task: str) -> Path:
    if method == "default":
        return _default_eval_path(task)
    if method == "t01" and task in set(_held_out()):
        return _holdout_t01_path(task)
    if method in RUN_METHODS:
        return _output() / "eval" / method / f"{task}.jsonl"
    raise ValueError(method)


def scheduled_jobs(held_out: list[str] | None = None) -> list[tuple[str, str]]:
    """Jobs this script may run. Default is never scheduled."""
    held = list(held_out if held_out is not None else _held_out())
    remaining = remaining_eval_tasks(held)
    jobs = [("top1", task) for task in remaining]
    jobs.extend(("t01", task) for task in remaining)
    jobs.extend(("top1", task) for task in held)
    return jobs


def _make_top1_steerer(runtime, bank, rate: float, transform):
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
        center_mean=None,
        top_k=1,
        mode="top1",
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
        key_transform=transform,
    )


def _make_steerer(runtime, bank, rate: float, transform, method: str):
    from eval_holdout10_representation_ablation import _make_projected_steerer

    if method == "top1":
        return _make_top1_steerer(runtime, bank, rate, transform)
    if method == "t01":
        steerer = _make_projected_steerer(runtime, bank, rate, transform, exponent="adaptive")
        steerer.steer_time_min = STEER_TIME_MIN
        steerer.flow_init_t0 = None
        return steerer
    raise ValueError(method)


def _cell(item: dict) -> str:
    if not item["n_episodes"]:
        return "—"
    return f"{item['n_success']}/{item['n_episodes']}"


def _gap_cell(variant: dict, default: dict) -> str:
    if variant["n_episodes"] != EPISODES or default["n_episodes"] != EPISODES:
        return "—"
    return f"{variant['n_success'] - default['n_success']:+d}"


def write_report(held_out: list[str] | None = None) -> Path:
    held = list(held_out if held_out is not None else _held_out())
    remaining = remaining_eval_tasks(held)
    lines = [
        "# PCA-8 E50 method compare (35 evaluation tasks)",
        "",
        f"Frozen SmolVLA. Default retrieval encoder is `{DEFAULT_RETRIEVAL_ENCODER}` from the "
        f"existing 40-task Last-H PCA-{DEFAULT_PROJECTION_WIDTH} fit (125,386 windows). "
        "No PCA or compressor retraining. Nested same-task E50 (seed 0), replan 20, steer 25, "
        "weight 1.0, cosine-adaptive exponent.",
        "",
        "- **default**: intention top-3. Reused from `pca8_e50_remaining.md` / holdout PCA-8 n50. Not re-run.",
        "- **top-1**: cosine top-1 instead of top-3 intention. No published PCA-8 nested-E50 top-1 on holdout-10, so this arm runs all 35.",
        f"- **t≤{STEER_TIME_MIN:g} off**: intention top-3 with gamma=0 at t≤{STEER_TIME_MIN:g}. Holdout-10 reused from `holdout10_intention_t01.md`. Remaining-25 is new.",
        "",
        "| Task | Split | Tier | Base A20 | Default k3 | Top-1 | Δ top-1 | t≤0.1 off | Δ t01 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    rows = []
    for task in EVAL_TASKS:
        split = "holdout-reuse" if task in set(held) else "remaining"
        base = _base_a20(task)
        default = _rate(read_jsonl(method_eval_path("default", task))) if method_eval_path("default", task).exists() else {
            "n_episodes": 0, "n_success": 0, "success_rate": 0.0
        }
        top1 = _rate(read_jsonl(method_eval_path("top1", task))) if method_eval_path("top1", task).exists() else {
            "n_episodes": 0, "n_success": 0, "success_rate": 0.0
        }
        t01 = _rate(read_jsonl(method_eval_path("t01", task))) if method_eval_path("t01", task).exists() else {
            "n_episodes": 0, "n_success": 0, "success_rate": 0.0
        }
        rows.append(
            {
                "task": task,
                "split": split,
                "tier": tier_of(task),
                "base_a20": base,
                "default": default,
                "top1": top1,
                "t01": t01,
            }
        )
        lines.append(
            f"| `{task}` | {split} | {tier_of(task)} | {_cell(base)} | {_cell(default)} | "
            f"{_cell(top1)} | {_gap_cell(top1, default)} | {_cell(t01)} | {_gap_cell(t01, default)} |"
        )

    def macro(subset: list[dict], key: str) -> float | None:
        rates = [row[key]["success_rate"] for row in subset if row[key]["n_episodes"] == EPISODES]
        if len(rates) != len(subset):
            return None
        return sum(rates) / len(rates)

    remaining_rows = [row for row in rows if row["task"] in remaining]
    holdout_rows = [row for row in rows if row["task"] in set(held)]
    lines.append("")
    names = (
        ("base_a20", "Base A20"),
        ("default", "Default k3"),
        ("top1", "Top-1"),
        ("t01", "t≤0.1 off"),
    )
    for subset, label in (
        (remaining_rows, f"remaining {len(remaining)} evaluation tasks"),
        (holdout_rows, "holdout-10 (reused where published)"),
        (rows, "all 35 evaluation tasks"),
    ):
        parts = []
        for key, name in names:
            value = macro(subset, key)
            if value is not None:
                parts.append(f"{name} {value:.3f}")
        if parts:
            lines.append(f"Macro over the {label}: " + ", ".join(parts) + ".")
    lines.append("")
    lines.append("Gaps are successes versus default (variant − default) on 100 online_eval episodes.")
    lines.append("")
    report = reports_dir() / "general_task_benchmark" / "pca8_e50_method_compare.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n")
    complete = all(
        row[key]["n_episodes"] == EPISODES for row in rows for key in ("default", "top1", "t01")
    )
    (_output() / "summary.json").write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "complete": complete,
                "encoder": ENCODER,
                "default_retrieval_encoder": DEFAULT_RETRIEVAL_ENCODER,
                "memory_size": MEMORY_SIZE,
                "held_out": held,
                "remaining_tasks": remaining,
                "scheduled_jobs": [f"{method}:{task}" for method, task in scheduled_jobs(held)],
                "tasks": rows,
            },
            indent=2,
            default=str,
        )
        + "\n"
    )
    print(report.read_text(), flush=True)
    return report


def evaluate(args) -> None:
    import yaml

    held_out = _held_out()
    remaining = remaining_eval_tasks(held_out)
    allowed = set(scheduled_jobs(held_out))
    if args.tasks:
        unknown = [task for task in args.tasks if task not in EVAL_TASKS]
        if unknown:
            raise SystemExit(f"unknown tasks {unknown}")
        wanted_tasks = list(args.tasks)
    else:
        wanted_tasks = list(EVAL_TASKS)
    methods = list(args.methods) if args.methods else list(RUN_METHODS)
    if "default" in methods:
        raise SystemExit("default PCA-8 intention_k3 is reused and must not be re-run")
    extra = [method for method in methods if method not in RUN_METHODS]
    if extra:
        raise SystemExit(f"methods must be {list(RUN_METHODS)}, got {methods}")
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
                "default_retrieval_encoder": DEFAULT_RETRIEVAL_ENCODER,
                "methods": methods,
                "tasks": wanted_tasks,
                "memory": f"nested same-task E{MEMORY_SIZE} seed 0",
                "replan": REPLAN_INTERVAL,
                "steer_time_min": STEER_TIME_MIN,
                "reuse": {
                    "default": "pca8_e50_remaining and holdout10_representation_ablation eval/pca8/n50",
                    "t01_holdout": "holdout10_intention_t01 / holdout10_diffusion_ablation intention_steer_t01",
                },
            },
            indent=2,
        )
        + "\n"
    )
    transform = _key_transform(ENCODER, 0)
    order = [task for task in remaining if task in wanted_tasks]
    order.extend(task for task in held_out if task in wanted_tasks)
    for task in order:
        dataset = dataset_dir_for(task)
        manifest = load_manifest(dataset / "manifest.json")
        online_ids = list(manifest["roles"]["online_eval"])[:EPISODES]
        pending = []
        for method in methods:
            if (method, task) not in allowed:
                print(f"reuse {method} {task}", flush=True)
                continue
            path = method_eval_path(method, task)
            if _complete(path, online_ids) is not None:
                print(f"skip {method} {task}", flush=True)
                continue
            pending.append(method)
        if not pending:
            write_report(held_out)
            continue
        bank = _pca8_bank(task, manifest)
        unique = list(dict.fromkeys(load_bank(_m300_path(task))["episode_id"]))
        nested = nested_ids(unique)
        assert_episode_roles_disjoint(nested[max(SIZES)], online_ids)
        runtime = load_runtime(task, config["policy"], args.device)
        policy = runtime["policy"]
        if int(policy.config.chunk_size) != CHUNK:
            raise SystemExit(f"{task} chunk size is {policy.config.chunk_size}")
        policy.config.n_action_steps = REPLAN_INTERVAL
        policy.reset()
        try:
            for method in pending:
                path = method_eval_path(method, task)
                path.parent.mkdir(parents=True, exist_ok=True)
                done = {row["episode_id"] for row in (read_jsonl(path) if path.exists() else [])}
                for episode_id in online_ids:
                    if episode_id in done:
                        continue
                    record = manifest["episodes"][episode_id]
                    steerer = _make_steerer(runtime, bank, rates[task], transform, method)
                    if steerer.encoder != "projected_h" or steerer.compressor is not None:
                        raise SystemExit(f"{method} {task} is not projected_h")
                    if method == "t01":
                        if float(steerer.steer_time_min) != STEER_TIME_MIN:
                            raise SystemExit(f"t01 steer_time_min is {steerer.steer_time_min}")
                    elif steerer.steer_time_min is not None:
                        raise SystemExit(f"{method} unexpectedly set steer_time_min")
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
                        "memory_size": MEMORY_SIZE,
                        "episode_id": episode_id,
                        "seed": int(record["seed"]),
                        "success": bool(episode["success"]),
                        "n_steps": int(episode["n_steps"]),
                        "n_memory_episodes": len(set(bank["episode_id"])),
                        "n_memory_windows": len(bank["episode_id"]),
                        "embedding_dim": DEFAULT_PROJECTION_WIDTH,
                        "n_steered_chunks": steerer.n_chunks,
                        "steer_time_min": STEER_TIME_MIN if method == "t01" else None,
                        "mean_selected_cosine": _mean(
                            [
                                float(row["selected_cosine"])
                                for row in plans
                                if row.get("selected_cosine") is not None
                            ]
                        ),
                    }
                    append_unique_jsonl(path, stored, "episode_id")
                    print(
                        f"{method} {task} {episode_id}: success={stored['success']} steps={stored['n_steps']}",
                        flush=True,
                    )
                if _complete(path, online_ids) is None:
                    raise SystemExit(f"{path} is still incomplete")
                write_report(held_out)
        finally:
            runtime["env"].close()
    write_report(held_out)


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
    if DEFAULT_RETRIEVAL_ENCODER != "pca8" or DEFAULT_PROJECTION_WIDTH != 8:
        raise SystemExit("default retrieval encoder is not PCA-8")
    require_pca8_fit()
    if abs(STEER_TIME_MIN - 0.1) > 1e-9:
        raise SystemExit(f"steer_time_min must be 0.1, got {STEER_TIME_MIN}")
    if args.mode == "report":
        write_report(_held_out())
        return 0
    evaluate(args)
    print("PCA8_E50_METHOD_COMPARE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
