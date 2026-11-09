#!/usr/bin/env python3
"""Measure unsteered SmolVLA and the scripted expert across Meta-World tasks.

Every episode is fixed by its (task, scene seed, noise seed), so the survey can
stop and resume, and finished episodes are skipped. Tasks run in separate
batch-size-1 processes with no video. Writes to ``<output>``:

- ``<task>.jsonl``: one record per episode and per expert demo
- ``summary.csv``: success rates with 95% intervals
- ``shortlist.json``: mid-range tasks whose expert works and whose scenes vary
- ``run_metadata.json``: settings, versions, and the policy revision

Example:
    python scripts/run_task_survey.py
    python scripts/run_task_survey.py --tasks push-wall-v3 --scenes 20 --noises 3
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.paths import apply_default_env, hf_home, results_dir  # noqa: E402
from robot_memory.survey import summarize_task  # noqa: E402
from robot_memory.versions import collect_versions  # noqa: E402

TASK_TABLE = ROOT / "third_party/lerobot/src/lerobot/envs/metaworld_config.json"


def _all_tasks() -> list[str]:
    return sorted(json.loads(TASK_TABLE.read_text())["TASK_NAME_TO_ID"])


def _load_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _wanted(args) -> tuple[list[int], list[tuple[int, int]]]:
    scenes = list(range(args.seed, args.seed + args.scenes))
    return scenes, [(scene, noise) for scene in scenes for noise in range(args.noises)]


def _missing(args, task: str, output: Path) -> tuple[list[int], list[tuple[int, int]]]:
    records = _load_records(output / f"{task}.jsonl")
    experts = {r["seed"] for r in records if r["kind"] == "expert"}
    episodes = {(r["seed"], r["noise"]) for r in records if r["kind"] == "episode"}
    scenes, wanted = _wanted(args)
    return [s for s in scenes if s not in experts], [e for e in wanted if e not in episodes]


def _append(path: Path, record: dict) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(record) + "\n")


def _run_worker(args, task: str, output: Path) -> int:
    from lerobot.envs import close_envs
    from run_oracle_steering import _load_runtime, _rollout_seed

    from robot_memory.expert_demo import record_expert_demo

    path = output / f"{task}.jsonl"
    missing_experts, missing_episodes = _missing(args, task, output)
    for seed in missing_experts:
        demo = record_expert_demo(task=task, seed=seed)
        _append(
            path,
            {
                "kind": "expert",
                "task": task,
                "seed": seed,
                "success": demo["success"],
                "n_steps": demo["n_steps"],
                "sum_reward": demo["sum_reward"],
                "max_reward": demo["max_reward"],
                "scene": demo["scene"],
            },
        )
    if not missing_episodes:
        return 0
    runtime = _load_runtime(task, args.policy, args.device)
    runtime["policy"].config.n_action_steps = args.n_action_steps
    try:
        for seed, noise in missing_episodes:
            start = time.perf_counter()
            episode = _rollout_seed(runtime, seed, None, torch_seed=noise)
            _append(
                path,
                {
                    "kind": "episode",
                    "task": task,
                    "seed": seed,
                    "noise": noise,
                    "n_action_steps": args.n_action_steps,
                    "success": episode["success"],
                    "n_steps": episode["n_steps"],
                    "sum_reward": episode["sum_reward"],
                    "max_reward": episode["max_reward"],
                    "wall_s": time.perf_counter() - start,
                },
            )
    finally:
        close_envs(runtime["envs"])
    return 0


def _run_pool(args, tasks: list[str], output: Path) -> list[str]:
    """Run one process per task, at most ``--workers`` at a time."""
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    environment = {
        **os.environ,
        "OMP_NUM_THREADS": str(args.omp_threads),
        "LP_NUM_THREADS": str(args.render_threads),
    }
    pending = list(tasks)
    running: dict[str, tuple[subprocess.Popen, object]] = {}
    failed: list[str] = []
    finished = 0
    while pending or running:
        while pending and len(running) < args.workers:
            task = pending.pop(0)
            log = (logs / f"{task}.log").open("a")
            command = [
                sys.executable, str(Path(__file__).resolve()), "--worker-task", task,
                "--output", str(output), "--seed", str(args.seed), "--scenes", str(args.scenes),
                "--noises", str(args.noises), "--n-action-steps", str(args.n_action_steps),
                "--policy", args.policy, "--device", args.device,
            ]  # fmt: skip
            running[task] = (subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment), log)
        for task, (process, log) in list(running.items()):
            code = process.poll()
            if code is None:
                continue
            log.close()
            del running[task]
            finished += 1
            if code != 0:
                failed.append(task)
            print(f"[{finished}/{len(tasks)}] {task} exit={code}", flush=True)
        time.sleep(1)
    return failed


def _write_summary(args, tasks: list[str], output: Path) -> list[dict]:
    rows = []
    for task in tasks:
        records = _load_records(output / f"{task}.jsonl")
        if any(record["kind"] == "episode" for record in records):
            rows.append(summarize_task(task, records, min_rate=args.min_rate, max_rate=args.max_rate))
    rows.sort(key=lambda row: row["success_rate"])
    if rows:
        with (output / "summary.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (output / "shortlist.json").write_text(
        json.dumps([row["task"] for row in rows if row["candidate"]], indent=2) + "\n"
    )
    return rows


def _write_metadata(args, tasks: list[str], output: Path, failed: list[str], wall_s: float) -> None:
    ref = hf_home() / "hub" / "models--lerobot--smolvla_metaworld" / "refs" / "main"
    payload = {
        "command": sys.argv,
        "tasks": tasks,
        "failed_tasks": failed,
        "policy": args.policy,
        "policy_revision": ref.read_text().strip() if ref.is_file() else None,
        "seed": args.seed,
        "scenes": args.scenes,
        "noises": args.noises,
        "n_action_steps": args.n_action_steps,
        "batch_size": 1,
        "workers": args.workers,
        "omp_threads": args.omp_threads,
        "render_threads": args.render_threads,
        "min_rate": args.min_rate,
        "max_rate": args.max_rate,
        "wall_clock_s": wall_s,
        "mujoco_gl": os.environ.get("MUJOCO_GL"),
        "versions": collect_versions(ROOT),
    }
    (output / "run_metadata.json").write_text(json.dumps(payload, indent=2) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=None, help="Defaults to every Meta-World task.")
    parser.add_argument("--seed", type=int, default=1000, help="First scene seed.")
    parser.add_argument("--scenes", type=int, default=5)
    parser.add_argument("--noises", type=int, default=2, help="Noise seeds per scene, counted from 0.")
    parser.add_argument("--n-action-steps", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--omp-threads", type=int, default=2)
    parser.add_argument("--render-threads", type=int, default=4)
    parser.add_argument("--min-rate", type=float, default=0.2)
    parser.add_argument("--max-rate", type=float, default=0.8)
    parser.add_argument("--policy", default="lerobot/smolvla_metaworld")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--worker-task", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    apply_default_env()

    output = args.output or (results_dir() / "task_survey")
    output.mkdir(parents=True, exist_ok=True)
    if args.worker_task is not None:
        return _run_worker(args, args.worker_task, output)

    tasks = args.tasks or _all_tasks()
    unknown = sorted(set(tasks) - set(_all_tasks()))
    if unknown:
        print(f"Unknown Meta-World tasks: {unknown}")
        return 2
    todo = [task for task in tasks if any(_missing(args, task, output))]
    print(f"{len(tasks)} tasks, {len(todo)} with episodes to run", flush=True)
    start = time.perf_counter()
    failed = _run_pool(args, todo, output)
    _write_metadata(args, tasks, output, failed, time.perf_counter() - start)
    rows = _write_summary(args, tasks, output)
    candidates = [row["task"] for row in rows if row["candidate"]]
    print(f"Summarized {len(rows)} tasks, {len(candidates)} candidates: {candidates}")
    if failed:
        print(f"Failed tasks: {failed}. Rerun the same command to retry them.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
