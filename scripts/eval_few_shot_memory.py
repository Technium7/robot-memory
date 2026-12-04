#!/usr/bin/env python3
"""Few-shot screen of a frozen SmolVLA as target-task memories accumulate.

Memory windows are sliced from the published EMA bank. The VLA, the
compressor, and the EMA mean are not updated. Evaluation episodes are not
inserted. Diagnostic episodes after the first 30 stay unused.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.adaptive_steering import steering_exponent  # noqa: E402
from robot_memory.continual import (  # noqa: E402
    FEW_SHOT_CONDITIONS,
    FEW_SHOT_SIZES,
    ACQUISITION_SEEDS,
    RETRIEVAL_METHODS,
    assert_episode_roles_disjoint,
    assert_slice_is_screen,
    condition_episodes,
    cosine_scaled_exponent,
    few_shot_jobs,
    few_shot_roster,
    is_retrieval_method,
    materialize_condition,
    related_sources,
    retrieval_arm,
)
from robot_memory.intent_retrieval import select_episode_slice  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.memory_bank import load_bank  # noqa: E402
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.policy_runtime import action_norm_signature, load_runtime  # noqa: E402
from robot_memory.tasks import dataset_dir_for, fingerprint_version_for  # noqa: E402
from eval_cross_task_smoothness import _UnsteeredTap, _done, _silence_rollout_progress, _store_episode  # noqa: E402
from eval_intent_retrieval import _calibration, _make_steerer  # noqa: E402
from eval_kv_steering import _load_encoder, _rollout  # noqa: E402


def _job_dir(root: Path, job: dict, episode_ids: list[str] | None = None) -> Path:
    """Result directory. Completed K50 rows stay in the published bounded-intention tree."""
    direct = root / job["method"] / job["condition"] / f"n{job['size']}" / f"seed{job['seed']}" / job["task"]
    if job["method"] != "K50" or episode_ids is None:
        return direct
    published = root / "bounded_intention" / job["condition"] / f"n{job['size']}" / f"seed{job['seed']}" / job["task"]
    if not _pending(episode_ids, published / "episodes.jsonl"):
        return published
    return direct


def _pending(episode_ids: list[str], summary: Path) -> list[str]:
    done = _done(summary)
    return [episode_id for episode_id in episode_ids if episode_id not in done]


def _frozen_parameters(module):
    import torch

    return {name: parameter.detach().cpu().clone() for name, parameter in module.named_parameters()}


def main() -> int:
    _silence_rollout_progress()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "general_task_benchmark.yaml")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--sizes", nargs="*", type=int, default=list(FEW_SHOT_SIZES))
    parser.add_argument("--seeds", nargs="*", type=int, default=list(ACQUISITION_SEEDS))
    parser.add_argument("--conditions", nargs="*", default=["B", "T", "C", "TC"])
    parser.add_argument("--methods", nargs="*", default=list(RETRIEVAL_METHODS))
    parser.add_argument("--order", choices=("task", "method"), default="task")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--allow-reserved", action="store_true")
    args = parser.parse_args()
    apply_default_env()
    import torch
    import yaml

    unknown_conditions = [name for name in args.conditions if name not in FEW_SHOT_CONDITIONS]
    if unknown_conditions:
        raise SystemExit(f"unknown conditions {unknown_conditions}")
    unknown_methods = [name for name in args.methods if not is_retrieval_method(name)]
    if unknown_methods:
        raise SystemExit(f"unknown retrieval methods {unknown_methods}")
    shortlist_screen = any(name not in RETRIEVAL_METHODS for name in args.methods)
    shared_screen = shortlist_screen and "TC" in args.conditions
    tasks = list(args.tasks or few_shot_roster(bool(args.extended)))
    for task in tasks:
        assert_slice_is_screen(task, int(args.offset), allow_reserved=bool(args.allow_reserved))
    jobs = few_shot_jobs(tasks, args.sizes, args.seeds, args.conditions, args.methods)
    output = args.output or (results_dir() / "continual_memory_learning" / "few_shot")
    output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(args.config.read_text())
    manifest_path = results_dir() / "general_task_benchmark" / "steering_manifest.json"
    rates = {row["task"]: float(row["p_calibration"]) for row in json.loads(manifest_path.read_text())["tasks"]}
    bank_path = results_dir() / "general_task_benchmark" / "compressor_ema_cross_task" / "banks" / "shared_m50.npz"
    checkpoint = (
        results_dir()
        / "general_task_benchmark"
        / "compressor_ema_cross_task"
        / "checkpoints"
        / "general_last_h_ema_cross_task.pt"
    )
    bank = load_bank(bank_path)
    calibration = _calibration(results_dir() / "cross_task_intent_retrieval" / "offline_coverage" / "summary.json")
    episode_ids: dict[str, list[str]] = {}
    for task in tasks:
        if task not in rates:
            raise SystemExit(f"steering manifest has no calibration rate for {task}")
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        episode_ids[task] = select_episode_slice(list(manifest["roles"]["online_eval"]), int(args.offset), int(args.limit))
    protocol = {
        "stage": "optimized_shared" if shared_screen else "few_shot",
        "tasks": tasks,
        "extended": bool(args.extended),
        "sizes": [int(size) for size in args.sizes],
        "seeds": [int(seed) for seed in args.seeds],
        "conditions": list(args.conditions),
        "methods": list(args.methods),
        "jobs": len(jobs),
        "offset": int(args.offset),
        "limit": int(args.limit),
        "episode_ids": episode_ids,
        "bank": str(bank_path),
        "checkpoint": str(checkpoint),
        "exponent": "clip(p_calibration, 0.05, 4) from steering_manifest.json; original_ema also divides by the retrieved cosine",
        "related_sources": {task: list(related_sources(task)) for task in tasks},
        "reserved": "diagnostic online_eval[30:100] is not evaluated",
        "vla": "frozen Meta-World SmolVLA",
        "compressor": "frozen cross-task EMA",
        "evaluation_episodes_inserted": False,
    }
    protocol_name = (
        "optimized_shared_protocol.json"
        if shared_screen
        else "small_bank_protocol.json"
        if shortlist_screen
        else "protocol.json"
    )
    (output / protocol_name).write_text(json.dumps(protocol, indent=2) + "\n")
    by_task: dict[str, list[dict]] = {task: [] for task in tasks}
    for job in jobs:
        by_task[job["task"]].append(job)
    if shortlist_screen:
        _write_screen_reports(output, shortlist_screen, shared_screen)
    groups: list[tuple[str, list[dict]]] = []
    if args.order == "method":
        for method in args.methods:
            for task in tasks:
                chosen = [job for job in by_task[task] if job["method"] == method]
                if chosen:
                    groups.append((task, chosen))
    else:
        groups = [(task, by_task[task]) for task in tasks]
    for task, task_jobs in groups:
        pending_jobs = []
        for job in task_jobs:
            if _pending(episode_ids[task], _job_dir(output, job, episode_ids[task]) / "episodes.jsonl"):
                pending_jobs.append(job)
        if not pending_jobs:
            print(f"complete {task_jobs[0]['method']} {task}", flush=True)
            if shortlist_screen and args.order == "method" and task == tasks[-1]:
                _write_screen_reports(output, shortlist_screen, shared_screen)
            continue
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        runtime = load_runtime(task, config["policy"], args.device)
        policy = runtime["policy"]
        if int(policy.config.chunk_size) != 50 or int(policy.model.config.num_steps) != 10:
            raise SystemExit(
                f"{task} expected chunk 50 and 10 flow steps, "
                f"got {policy.config.chunk_size} and {policy.model.config.num_steps}"
            )
        needs_encoder = any(retrieval_arm(job["method"], 1)["kind"] != "base" for job in pending_jobs if job["method"] != "unsteered")
        module = None
        frozen = None
        ema = None
        if needs_encoder:
            module = _load_encoder(
                results_dir() / "general_task_benchmark" / "compressor_ema_cross_task",
                "last_h",
                args.device,
                checkpoint_path=checkpoint,
            )
            frozen = _frozen_parameters(module)
            ema = None if getattr(module, "center_mean", None) is None else module.center_mean.detach().cpu().clone()
        action_stats = action_norm_signature(runtime["normalizer"])
        mean = torch.tensor(action_stats["mean"][:4], dtype=torch.float32)
        std = torch.tensor(action_stats["std"][:4], dtype=torch.float32)
        try:
            for job in pending_jobs:
                directory = _job_dir(output, job, episode_ids[task])
                directory.mkdir(parents=True, exist_ok=True)
                summary_path = directory / "episodes.jsonl"
                memory_ids = condition_episodes(
                    bank,
                    condition=job["condition"],
                    target_task=task,
                    size=int(job["size"]),
                    seed=int(job["seed"]),
                )
                assert_episode_roles_disjoint(memory_ids, episode_ids[task])
                subset = materialize_condition(bank, memory_ids)
                n_windows = int(subset["z"].shape[0])
                method_name = "bounded_intention" if job["method"] == "unsteered" else job["method"]
                arm = retrieval_arm(method_name, n_windows)
                if job["method"] == "unsteered" and arm["kind"] != "base":
                    raise SystemExit("an empty condition resolved to a steered arm")
                (directory / "bank.json").write_text(
                    json.dumps(
                        {
                            "task": task,
                            "condition": job["condition"],
                            "method": job["method"],
                            "size": int(job["size"]),
                            "seed": int(job["seed"]),
                            "n_episodes": len(dict.fromkeys(memory_ids)),
                            "n_windows": n_windows,
                            "episode_ids": memory_ids,
                            "tasks": sorted(set(subset["task_id"])),
                        },
                        indent=2,
                    )
                    + "\n"
                )
                policy.config.n_action_steps = int(arm["replan"])
                for episode_id in _pending(episode_ids[task], summary_path):
                    record = manifest["episodes"][episode_id]
                    seed = int(record["seed"])
                    steerer = None
                    tap = None
                    if arm["kind"] == "base":
                        tap = _UnsteeredTap(policy)
                        tap.install()
                    else:
                        if module is None or calibration is None:
                            raise SystemExit("steered few-shot retrieval needs the EMA compressor and the intention calibration file")
                        steerer = _make_steerer(
                            arm,
                            runtime,
                            subset,
                            module,
                            task,
                            sorted(set(subset["task_id"])),
                            rates[task],
                            mean,
                            std,
                            calibration,
                            0,
                        )
                        if arm.get("cosine_scaled_exponent"):
                            steerer.schedule_from_cosine = cosine_scaled_exponent(rates[task])
                        if arm.get("record_direction"):
                            steerer.record_intention_agreement = True
                        steerer.install()
                    trace: list = []
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                    try:
                        episode = _rollout(
                            runtime,
                            seed,
                            seed,
                            None,
                            expected_fingerprint=str(record["config_fingerprint"]),
                            fingerprint_version=int(
                                record.get("fingerprint_version")
                                or manifest.get("fingerprint_version")
                                or fingerprint_version_for(task)
                            ),
                            task=task,
                            motion_trace=trace,
                        )
                    finally:
                        plans = list(tap.plan_log if tap is not None else steerer.plan_log)
                        if tap is not None:
                            tap.uninstall()
                        if steerer is not None:
                            steerer.uninstall()
                    extra = {
                        "condition": job["condition"],
                        "memory_size": int(job["size"]),
                        "acquisition_seed": int(job["seed"]),
                        "retrieval_method": job["method"],
                        "n_memory_episodes": len(dict.fromkeys(memory_ids)),
                        "n_memory_windows": n_windows,
                        "exponent_mode": "cosine" if arm.get("cosine_scaled_exponent") else "calibration",
                        "exponent_value": steering_exponent(rates[task]),
                        "evaluation_inserted": False,
                    }
                    if torch.cuda.is_available():
                        extra["peak_gpu_bytes"] = int(torch.cuda.max_memory_allocated())
                    _store_episode(
                        directory,
                        summary_path,
                        job["method"],
                        arm,
                        task,
                        episode_id,
                        seed,
                        episode,
                        trace,
                        plans,
                        mean.numpy(),
                        std.numpy(),
                        rates[task],
                        extra=extra,
                    )
                    print(
                        f"{job['method']} {job['condition']} n{job['size']} seed{job['seed']} "
                        f"{task} {episode_id} success={episode['success']} steps={episode['n_steps']}",
                        flush=True,
                    )
        finally:
            if module is not None and frozen is not None:
                for name, parameter in module.named_parameters():
                    if not torch.equal(frozen[name], parameter.detach().cpu()):
                        raise SystemExit(f"few-shot evaluation changed compressor parameter {name}")
                if ema is not None and not torch.equal(ema, module.center_mean.detach().cpu()):
                    raise SystemExit("few-shot evaluation changed the EMA mean")
            runtime["env"].close()
        if shortlist_screen and args.order == "method" and task == tasks[-1]:
            _write_screen_reports(output, shortlist_screen, shared_screen)
    print("FEW_SHOT_MEMORY_DONE", flush=True)
    _write_screen_reports(output, shortlist_screen, shared_screen)
    return 0


def _write_screen_reports(output: Path, shortlist_screen: bool, shared_screen: bool = False) -> None:
    """Refresh the report for this screen without rewriting a different published report."""
    from robot_memory.continual_report import (
        write_adaptive_shortlist_report,
        write_few_shot_report,
        write_optimized_shared_report,
        write_small_bank_report,
    )

    report_root = reports_dir() / "continual_memory_learning"
    if shared_screen:
        write_optimized_shared_report(output, report_root / "optimized_shared_memory.md")
        return
    if not shortlist_screen:
        write_few_shot_report(output, report_root / "few_shot_memory_scaling.md")
        return
    write_small_bank_report(output, report_root / "small_bank_retrieval.md")
    write_adaptive_shortlist_report(output, report_root / "adaptive_shortlist.md")


if __name__ == "__main__":
    raise SystemExit(main())
