#!/usr/bin/env python3
"""Compare retrieval methods by task success on the same scenes and noise.

Conditions, with one schedule and beta fixed for all, so only the prior differs:

- unsteered: SmolVLA alone
- raw: nearest memory by the raw prefix output
- compressor: nearest memory by the trained compressor
- random: a uniform memory from the same task
- oracle: the expert demo recorded on the test scene, as an upper limit

Raw and compressor search the whole bank and can return another task. Scene
seeds must not appear in the bank. Finished episodes are skipped on restart.
Scenes where the expert fails are dropped from the summary for every condition,
so the comparison stays paired and the oracle is always a successful demo.

Example:
    python scripts/run_retrieval_steering.py \
        --compressor results/kiran_wsl/compressor/prefix_dtw_tau0.1/compressor.pt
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

from robot_memory.paths import apply_default_env, data_dir, results_dir  # noqa: E402
from robot_memory.survey import paired_comparison, wilson_interval  # noqa: E402

CONDITIONS = ("unsteered", "raw", "compressor", "random", "oracle")
TASKS = ("stick-push-v3", "hand-insert-v3", "drawer-open-v3", "shelf-place-v3")
LATENT_DIM = 64
HIDDEN_DIM = 256


def _load_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _load_bank(args):
    import torch
    from train_compressor import _load_samples

    from robot_memory.compressor import Compressor
    from robot_memory.retrieval_steering import ActionMemory

    samples = _load_samples(args.bank or (data_dir() / "hidden_states"), "prefix")
    inputs = torch.as_tensor(samples["inputs"], dtype=torch.float32)
    chunks = torch.as_tensor(samples["chunks"], dtype=torch.float32)
    tasks = samples["tasks"].tolist()
    steps = samples["steps"].tolist()
    model = Compressor(inputs.shape[1], LATENT_DIM, HIDDEN_DIM)
    model.load_state_dict(torch.load(args.compressor, map_location="cpu"))
    model.eval()
    with torch.no_grad():
        latents = model(inputs)
    overlap = set(samples["seeds"].tolist()) & set(range(args.seed, args.seed + args.scenes))
    if overlap:
        raise SystemExit(f"Test scenes appear in the bank: {sorted(overlap)}")
    return model, ActionMemory(inputs, chunks, tasks, steps), ActionMemory(latents, chunks, tasks, steps)


def _make_selector(condition, task, seed, noise, runtime, model, raw_bank, latent_bank):
    import torch
    from run_oracle_steering import _pad_normalized

    max_dim = runtime["policy"].config.max_action_dim

    def info_for(bank, index, similarity):
        return {
            "index": index,
            "similarity": similarity,
            "task": bank.tasks[index],
            "memory_step": bank.steps[index],
        }

    def finish(bank, index, similarity):
        prior = _pad_normalized(bank.chunks[index], runtime["normalizer"], max_dim)
        return prior, info_for(bank, index, similarity)

    if condition == "raw":
        return lambda query: finish(raw_bank, *raw_bank.nearest(query))
    if condition == "compressor":

        def select(query):
            with torch.no_grad():
                return finish(latent_bank, *latent_bank.nearest(model(query)))

        return select
    generator = torch.Generator().manual_seed(seed * 1000 + noise)
    return lambda query: finish(raw_bank, raw_bank.random_from_task(task, generator), None)


def _run_worker(args, task: str, output: Path) -> int:
    from lerobot.envs import close_envs
    from run_oracle_steering import _load_runtime, _pad_normalized, _rollout_seed

    from robot_memory.expert_demo import record_expert_demo
    from robot_memory.flow_steering import OracleActionSteerer
    from robot_memory.retrieval_steering import RetrievalSteerer

    path = output / f"{task}.jsonl"
    done = {(r["condition"], r["seed"], r["noise"]) for r in _load_records(path)}
    model, raw_bank, latent_bank = _load_bank(args)
    # Closing the demo's environment disturbs the shared render context, so every
    # demo is recorded before the rollout environment exists.
    demos = {
        seed: record_expert_demo(task=task, seed=seed)
        for seed in range(args.seed, args.seed + args.scenes)
        if any(("oracle", seed, noise) not in done for noise in range(args.noises))
    }
    runtime = _load_runtime(task, args.policy, args.device)
    policy = runtime["policy"]
    try:
        for seed in range(args.seed, args.seed + args.scenes):
            for noise in range(args.noises):
                for condition in CONDITIONS:
                    if (condition, seed, noise) in done:
                        continue
                    steerer = None
                    if condition == "oracle":
                        prior = _pad_normalized(
                            demos[seed]["actions"], runtime["normalizer"], policy.config.max_action_dim
                        )
                        steerer = OracleActionSteerer(policy, prior, beta=args.beta, schedule=args.schedule)
                    elif condition != "unsteered":
                        select = _make_selector(condition, task, seed, noise, runtime, model, raw_bank, latent_bank)
                        steerer = RetrievalSteerer(policy, select, beta=args.beta, schedule=args.schedule)
                    if steerer is not None:
                        steerer.install()
                    start = time.perf_counter()
                    try:
                        episode = _rollout_seed(runtime, seed, None, torch_seed=noise)
                    finally:
                        if steerer is not None:
                            steerer.uninstall()
                    plans = getattr(steerer, "plans", [])
                    record = {
                        "task": task,
                        "condition": condition,
                        "seed": seed,
                        "noise": noise,
                        "schedule": None if condition == "unsteered" else args.schedule,
                        "beta": None if condition == "unsteered" else args.beta,
                        "success": episode["success"],
                        "n_steps": episode["n_steps"],
                        "sum_reward": episode["sum_reward"],
                        "max_reward": episode["max_reward"],
                        "expert_success": None if condition != "oracle" else demos[seed]["success"],
                        "plans": plans,
                        "wall_s": time.perf_counter() - start,
                    }
                    with path.open("a") as handle:
                        handle.write(json.dumps(record) + "\n")
                    print(f"{task} {condition} {seed}/{noise} success={record['success']} steps={record['n_steps']}", flush=True)
    finally:
        close_envs(runtime["envs"])
    return 0


def _drop_failed_expert_scenes(records: list[dict]) -> tuple[list[dict], list[list]]:
    failed = {(r["task"], r["seed"]) for r in records if r["condition"] == "oracle" and not r["expert_success"]}
    return [r for r in records if (r["task"], r["seed"]) not in failed], sorted(list(scene) for scene in failed)


def _summarize(records: list[dict]) -> dict:
    records, dropped = _drop_failed_expert_scenes(records)

    def outcomes(rows, condition):
        return {(r["task"], r["seed"], r["noise"]): r["success"] for r in rows if r["condition"] == condition}

    def group(rows):
        report = {}
        for condition in CONDITIONS:
            members = [r for r in rows if r["condition"] == condition]
            if not members:
                continue
            successes = sum(r["success"] for r in members)
            low, high = wilson_interval(successes, len(members))
            plans = [plan for r in members for plan in r["plans"]]
            similar = [plan["similarity"] for plan in plans if plan.get("similarity") is not None]
            report[condition] = {
                "episodes": len(members),
                "successes": successes,
                "success_rate": successes / len(members),
                "ci95": [low, high],
                "mean_steps": sum(r["n_steps"] for r in members) / len(members),
                "mean_similarity": sum(similar) / len(similar) if similar else None,
                "same_task_rate": (
                    sum(plan["task"] == r["task"] for r in members for plan in r["plans"]) / len(plans)
                    if plans
                    else None
                ),
            }
        comparisons = {}
        for treatment, control in (
            ("raw", "unsteered"),
            ("compressor", "unsteered"),
            ("random", "unsteered"),
            ("oracle", "unsteered"),
            ("compressor", "raw"),
            ("compressor", "random"),
            ("raw", "random"),
        ):
            comparisons[f"{treatment}_vs_{control}"] = paired_comparison(
                outcomes(rows, control), outcomes(rows, treatment)
            )
        return {"conditions": report, "paired": comparisons}

    tasks = sorted({r["task"] for r in records})
    return {
        "note": "Noise seeds on one scene are not independent, so p-values and intervals are optimistic.",
        "dropped_failed_expert_scenes": dropped,
        "overall": group(records),
        "per_task": {task: group([r for r in records if r["task"] == task]) for task in tasks},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compressor", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", default=list(TASKS))
    parser.add_argument("--bank", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=3000)
    parser.add_argument("--scenes", type=int, default=10)
    parser.add_argument("--noises", type=int, default=2)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--schedule", default="early")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--omp-threads", type=int, default=2)
    parser.add_argument("--render-threads", type=int, default=4)
    parser.add_argument("--policy", default="lerobot/smolvla_metaworld")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--worker-task", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    apply_default_env()

    output = args.output or (results_dir() / "retrieval_steering")
    output.mkdir(parents=True, exist_ok=True)
    if args.worker_task is not None:
        return _run_worker(args, args.worker_task, output)

    environment = {
        **os.environ,
        "OMP_NUM_THREADS": str(args.omp_threads),
        "LP_NUM_THREADS": str(args.render_threads),
    }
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
                        "--compressor", str(args.compressor), "--output", str(output),
                        "--seed", str(args.seed), "--scenes", str(args.scenes), "--noises", str(args.noises),
                        "--beta", str(args.beta), "--schedule", args.schedule,
                        "--policy", args.policy, "--device", args.device,
                        *(["--bank", str(args.bank)] if args.bank else []),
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
