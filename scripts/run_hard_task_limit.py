#!/usr/bin/env python3
"""Check whether a same-scene expert demo can rescue tasks where SmolVLA fails.

Runs SmolVLA alone and with the expert demo of the test scene as the prior, at
several schedules, on the same scenes and flow noise. This is the upper limit on
retrieval: a task the expert prior can't rescue can't be rescued by a memory.
Scenes where the expert fails are dropped from the summary for every condition.
Finished episodes are skipped on restart.

Example:
    python scripts/run_hard_task_limit.py
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.survey import paired_comparison, wilson_interval  # noqa: E402

TASKS = ("handle-pull-side-v3", "pick-out-of-hole-v3", "soccer-v3", "lever-pull-v3", "pick-place-v3")
SCHEDULES = ("square", "sqrt", "constant")


def _load_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _run_worker(args, task: str, output: Path) -> int:
    from lerobot.envs import close_envs
    from run_oracle_steering import _load_runtime, _pad_normalized, _rollout_seed

    from robot_memory.expert_demo import record_expert_demo
    from robot_memory.flow_steering import OracleActionSteerer

    path = output / f"{task}.jsonl"
    done = {(r["condition"], r["seed"]) for r in _load_records(path)}
    conditions = ["unsteered", *args.schedules]
    seeds = range(args.seed, args.seed + args.scenes)
    # Closing the demo's environment disturbs the shared render context, so every
    # demo is recorded before the rollout environment exists.
    demos = {
        seed: record_expert_demo(task=task, seed=seed)
        for seed in seeds
        if any((condition, seed) not in done for condition in args.schedules)
    }
    runtime = _load_runtime(task, args.policy, args.device)
    policy = runtime["policy"]
    try:
        for seed in seeds:
            for condition in conditions:
                if (condition, seed) in done:
                    continue
                steerer = None
                if condition != "unsteered":
                    prior = _pad_normalized(demos[seed]["actions"], runtime["normalizer"], policy.config.max_action_dim)
                    steerer = OracleActionSteerer(policy, prior, beta=args.beta, schedule=condition)
                    steerer.install()
                start = time.perf_counter()
                try:
                    episode = _rollout_seed(runtime, seed, None, torch_seed=seed)
                finally:
                    if steerer is not None:
                        steerer.uninstall()
                record = {
                    "task": task,
                    "condition": condition,
                    "seed": seed,
                    "success": episode["success"],
                    "n_steps": episode["n_steps"],
                    "max_reward": episode["max_reward"],
                    "expert_success": demos[seed]["success"] if seed in demos else None,
                    "wall_s": time.perf_counter() - start,
                }
                with path.open("a") as handle:
                    handle.write(json.dumps(record) + "\n")
                print(f"{task} {condition} {seed} success={record['success']} steps={record['n_steps']}", flush=True)
    finally:
        close_envs(runtime["envs"])
    return 0


def _summarize(records: list[dict]) -> dict:
    failed = sorted({(r["task"], r["seed"]) for r in records if r["expert_success"] is False})
    kept = [r for r in records if (r["task"], r["seed"]) not in failed]
    report = {"dropped_failed_expert_scenes": [list(scene) for scene in failed], "per_task": {}}
    for task in sorted({r["task"] for r in kept}):
        rows = [r for r in kept if r["task"] == task]

        def outcomes(condition):
            return {r["seed"]: r["success"] for r in rows if r["condition"] == condition}

        conditions = {}
        for condition in sorted({r["condition"] for r in rows}):
            members = [r for r in rows if r["condition"] == condition]
            successes = sum(r["success"] for r in members)
            conditions[condition] = {
                "successes": successes,
                "episodes": len(members),
                "ci95": list(wilson_interval(successes, len(members))),
                "mean_steps": sum(r["n_steps"] for r in members) / len(members),
                "mean_max_reward": sum(r["max_reward"] for r in members) / len(members),
            }
        report["per_task"][task] = {
            "conditions": conditions,
            "paired_vs_unsteered": {
                condition: paired_comparison(outcomes("unsteered"), outcomes(condition))
                for condition in conditions
                if condition != "unsteered"
            },
        }
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=list(TASKS))
    parser.add_argument("--schedules", nargs="+", default=list(SCHEDULES))
    parser.add_argument("--seed", type=int, default=70000)
    parser.add_argument("--scenes", type=int, default=20)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--omp-threads", type=int, default=2)
    parser.add_argument("--render-threads", type=int, default=4)
    parser.add_argument("--policy", default="lerobot/smolvla_metaworld")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--worker-task", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    apply_default_env()

    output = args.output or (results_dir() / "hard_task_limit")
    output.mkdir(parents=True, exist_ok=True)
    if args.worker_task is not None:
        return _run_worker(args, args.worker_task, output)

    environment = {**os.environ, "OMP_NUM_THREADS": str(args.omp_threads), "LP_NUM_THREADS": str(args.render_threads)}
    logs = output / "logs"
    logs.mkdir(exist_ok=True)
    pending = list(args.tasks)
    running: dict[str, subprocess.Popen] = {}
    failed = []
    while pending or running:
        while pending and len(running) < args.workers:
            task = pending.pop(0)
            with (logs / f"{task}.log").open("a") as log:
                running[task] = subprocess.Popen(
                    [
                        sys.executable, str(Path(__file__).resolve()), "--worker-task", task,
                        "--schedules", *args.schedules, "--seed", str(args.seed), "--scenes", str(args.scenes),
                        "--beta", str(args.beta), "--policy", args.policy, "--device", args.device,
                        "--output", str(output),
                    ],  # fmt: skip
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=environment,
                )
        for task, process in list(running.items()):
            code = process.poll()
            if code is not None:
                del running[task]
                print(f"{task} exit={code}", flush=True)
                if code != 0:
                    failed.append(task)
        time.sleep(1)

    records = [record for task in args.tasks for record in _load_records(output / f"{task}.jsonl")]
    if records:
        summary = _summarize(records)
        summary["settings"] = {key: str(value) for key, value in vars(args).items()}
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if failed:
        print(f"Failed tasks: {failed}. Rerun the same command to resume.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
