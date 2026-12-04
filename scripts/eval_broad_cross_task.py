#!/usr/bin/env python3
"""35-task evaluation of unsteered SmolVLA, visual top-1, and bounded intention.

Reuses the EMA compressor, the shared 50-episode bank, and the existing
bounded steering mix. The query task is removed before retrieval. Diagnostic
``online_eval[60:100]`` is refused. Published development episodes for B20 and
I20 on the eight diagnostic tasks can be copied in with ``--reuse-published``
so those episodes are not executed again.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.adaptive_steering import steering_exponent  # noqa: E402
from robot_memory.broad_protocol import (  # noqa: E402
    ARMS,
    REPLAN10_ARMS,
    STAGE_A1_ARMS,
    allowed_memory_tasks,
    assert_slice_allowed,
)
from robot_memory.heldout import DIAGNOSTIC_TASKS  # noqa: E402
from robot_memory.intent_retrieval import select_episode_slice  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.memory_bank import load_bank  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.policy_runtime import action_norm_signature, load_runtime  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS  # noqa: E402
from robot_memory.tasks import dataset_dir_for, fingerprint_version_for  # noqa: E402
from eval_cross_task_smoothness import _UnsteeredTap, _done, _silence_rollout_progress, _store_episode  # noqa: E402
from eval_intent_retrieval import _calibration, _make_steerer  # noqa: E402
from eval_kv_steering import _load_encoder, _rollout  # noqa: E402

PUBLISHED = {
    "B20": ("cross_task_smoothness", "B20"),
    "I20": ("clipped_action_memory", "realistic_weight05", "RRR"),
}


def _published_file(arm: str, task: str) -> Path | None:
    parts = PUBLISHED.get(arm)
    if parts is None:
        return None
    return results_dir().joinpath(*parts, task, "episodes.jsonl")


def _reuse_published(output: Path, tasks: list[str], arms: list[str], episode_ids: dict[str, list[str]]) -> list[str]:
    reused = []
    for arm in arms:
        for task in tasks:
            source = _published_file(arm, task)
            if source is None or not source.exists():
                continue
            wanted = set(episode_ids[task])
            rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
            found = {row["episode_id"] for row in rows}
            if found != wanted:
                continue
            destination = output / arm / task / "episodes.jsonl"
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                shutil.copyfile(source, destination)
            reused.append(f"{arm}/{task}")
    return reused


def _pending(online_ids: list[str], summary: Path) -> list[str]:
    done = _done(summary)
    return [episode_id for episode_id in online_ids if episode_id not in done]


def main() -> int:
    _silence_rollout_progress()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "general_task_benchmark.yaml")
    parser.add_argument("--stage", choices=("a1", "replan10"), default="a1")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--arms", nargs="+", default=None)
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--reuse-published", action="store_true")
    parser.add_argument("--allow-reserved", action="store_true")
    args = parser.parse_args()
    apply_default_env()
    import torch
    import yaml

    default_arms = list(STAGE_A1_ARMS if args.stage == "a1" else REPLAN10_ARMS)
    arms = list(args.arms or default_arms)
    unknown = [arm for arm in arms if arm not in ARMS]
    if unknown:
        raise SystemExit(f"unknown arms {unknown}; known arms are {sorted(ARMS)}")
    if args.stage == "replan10" and args.tasks is None:
        tasks = list(DIAGNOSTIC_TASKS)
    else:
        tasks = list(args.tasks or EVAL_TASKS)
    for task in tasks:
        assert_slice_allowed(task, int(args.offset), allow_reserved=bool(args.allow_reserved))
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
    bank_tasks = [str(value) for value in bank["task_id"]]
    output = args.output or (results_dir() / "broad_cross_task_evaluation" / ("stage_a1" if args.stage == "a1" else "replan10_screen"))
    output.mkdir(parents=True, exist_ok=True)
    episode_ids: dict[str, list[str]] = {}
    roles: dict[str, str] = {}
    for task in tasks:
        if task not in rates:
            raise SystemExit(f"steering manifest has no calibration rate for {task}")
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        episode_ids[task] = select_episode_slice(list(manifest["roles"]["online_eval"]), int(args.offset), int(args.limit))
        roles[task] = assert_slice_allowed(task, int(args.offset), allow_reserved=bool(args.allow_reserved))
        allowed_memory_tasks(bank_tasks, task)
    reused = _reuse_published(output, tasks, arms, episode_ids) if args.reuse_published else []
    protocol = {
        "stage": args.stage,
        "arms": {arm: ARMS[arm] for arm in arms},
        "tasks": tasks,
        "slice_role": roles,
        "episode_ids": episode_ids,
        "offset": int(args.offset),
        "limit": int(args.limit),
        "bank": str(bank_path),
        "checkpoint": str(checkpoint),
        "exponent": "clip(p_calibration, 0.05, 4) from steering_manifest.json; not fit on these episodes",
        "query_task_excluded": True,
        "reused_published": reused,
        "reserved": "diagnostic online_eval[60:100] is not evaluated",
        "vla": "frozen Meta-World SmolVLA",
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    calibration = _calibration(results_dir() / "cross_task_intent_retrieval" / "offline_coverage" / "summary.json")
    needs_encoder = any(ARMS[arm]["kind"] != "base" for arm in arms)
    for task in tasks:
        pending = {
            arm: _pending(episode_ids[task], output / arm / task / "episodes.jsonl")
            for arm in arms
        }
        if not any(pending.values()):
            print(f"complete {task}", flush=True)
            continue
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        runtime = load_runtime(task, config["policy"], args.device)
        policy = runtime["policy"]
        if int(policy.config.chunk_size) != 50 or int(policy.model.config.num_steps) != 10:
            raise SystemExit(
                f"{task} expected chunk 50 and 10 flow steps, "
                f"got {policy.config.chunk_size} and {policy.model.config.num_steps}"
            )
        module = None
        if needs_encoder and any(ARMS[arm]["kind"] != "base" and pending[arm] for arm in arms):
            module = _load_encoder(
                results_dir() / "general_task_benchmark" / "compressor_ema_cross_task",
                "last_h",
                args.device,
                checkpoint_path=checkpoint,
            )
        action_stats = action_norm_signature(runtime["normalizer"])
        mean = torch.tensor(action_stats["mean"][:4], dtype=torch.float32)
        std = torch.tensor(action_stats["std"][:4], dtype=torch.float32)
        allowed = allowed_memory_tasks(bank_tasks, task)
        try:
            for arm_name in arms:
                if not pending[arm_name]:
                    continue
                arm = ARMS[arm_name]
                directory = output / arm_name / task
                directory.mkdir(parents=True, exist_ok=True)
                summary_path = directory / "episodes.jsonl"
                policy.config.n_action_steps = int(arm["replan"])
                for episode_id in pending[arm_name]:
                    record = manifest["episodes"][episode_id]
                    seed = int(record["seed"])
                    steerer = None
                    tap = None
                    if arm["kind"] == "base":
                        tap = _UnsteeredTap(policy)
                        tap.install()
                    else:
                        steerer = _make_steerer(
                            arm, runtime, bank, module, task, allowed, rates[task], mean, std, calibration, 0
                        )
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
                        "slice_role": roles[task],
                        "exponent_mode": "fixed" if arm.get("fixed_exponent") is not None else "calibration",
                        "exponent_value": (
                            float(arm["fixed_exponent"])
                            if arm.get("fixed_exponent") is not None
                            else steering_exponent(rates[task])
                        ),
                    }
                    if torch.cuda.is_available():
                        extra["peak_gpu_bytes"] = int(torch.cuda.max_memory_allocated())
                    _store_episode(
                        directory,
                        summary_path,
                        arm_name,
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
                        f"{arm_name} {task} {episode_id} success={episode['success']} "
                        f"steps={episode['n_steps']} role={roles[task]}",
                        flush=True,
                    )
        finally:
            runtime["env"].close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
