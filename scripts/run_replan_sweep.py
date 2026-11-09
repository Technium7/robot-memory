#!/usr/bin/env python3
"""Compare unsteered SmolVLA across replanning intervals, without videos.

SmolVLA still predicts a full chunk at every plan. ``n_action_steps`` only sets
how many of those actions run before the next plan. Each interval replays the
episodes of the committed push-wall-v3 runs:

- baseline: seeds 1000-1009, seeded once before loading like ``lerobot-eval``,
  so interval 50 should repeat the 10-episode baseline
- failure_noise: the fixed failures used by ``--schedule-compare``

A finished episode is skipped when the sweep is restarted.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.paths import apply_default_env, results_dir  # noqa: E402

TASK = "push-wall-v3"
BASELINE_SEED = 1000
BASELINE_EPISODES = 10
FAILURE_NOISE = ((1002, 1), (1004, 3))


def _load_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _run_group(args, group: str, steps: int, path: Path) -> None:
    import torch
    from lerobot.envs import close_envs
    from lerobot.utils.random_utils import set_seed
    from run_oracle_steering import _load_runtime, _rollout_seed

    if group == "baseline":
        episodes = [(seed, None) for seed in range(BASELINE_SEED, BASELINE_SEED + BASELINE_EPISODES)]
    else:
        episodes = list(FAILURE_NOISE)
    done = {(r["group"], r["n_action_steps"], r["seed"]) for r in _load_records(path)}
    if group == "baseline" and any((group, steps, seed) in done for seed, _ in episodes):
        # Skipping part of a shared noise stream would change the later episodes.
        if not all((group, steps, seed) in done for seed, _ in episodes):
            raise SystemExit(f"Partial baseline stream for interval {steps}. Remove it from {path}.")
    if all((group, steps, seed) in done for seed, _ in episodes):
        return

    torch.backends.cudnn.benchmark = True
    set_seed(BASELINE_SEED)
    runtime = _load_runtime(TASK, args.policy, args.device)
    runtime["policy"].config.n_action_steps = steps
    model = runtime["policy"].model
    original_sample = model.sample_actions
    n_plans = 0

    def counted_sample(*sample_args, **sample_kwargs):
        nonlocal n_plans
        n_plans += 1
        return original_sample(*sample_args, **sample_kwargs)

    model.sample_actions = counted_sample
    try:
        for seed, noise in episodes:
            if (group, steps, seed) in done:
                continue
            n_plans = 0
            start = time.perf_counter()
            episode = _rollout_seed(runtime, seed, None, torch_seed=noise, reseed=noise is not None)
            record = {
                "group": group,
                "task": TASK,
                "n_action_steps": steps,
                "seed": seed,
                "noise": noise,
                "success": episode["success"],
                "n_steps": episode["n_steps"],
                "n_plans": n_plans,
                "sum_reward": episode["sum_reward"],
                "max_reward": episode["max_reward"],
                "wall_s": time.perf_counter() - start,
            }
            with path.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            print(
                f"{group} every {steps}: seed {seed} noise {noise} success={record['success']} "
                f"steps={record['n_steps']} plans={n_plans} wall={record['wall_s']:.1f}s",
                flush=True,
            )
    finally:
        model.sample_actions = original_sample
        close_envs(runtime["envs"])


def _summarize(records: list[dict]) -> list[dict]:
    rows = []
    for group, steps in sorted({(r["group"], r["n_action_steps"]) for r in records}, reverse=True):
        members = [r for r in records if r["group"] == group and r["n_action_steps"] == steps]
        rows.append(
            {
                "group": group,
                "n_action_steps": steps,
                "episodes": len(members),
                "successes": sum(r["success"] for r in members),
                "failed_seeds": [r["seed"] for r in members if not r["success"]],
                "sum_rewards": [round(r["sum_reward"], 1) for r in members],
                "mean_steps": sum(r["n_steps"] for r in members) / len(members),
                "mean_plans": sum(r["n_plans"] for r in members) / len(members),
                "mean_wall_s": sum(r["wall_s"] for r in members) / len(members),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", nargs="+", type=int, default=[50, 20, 10])
    parser.add_argument("--policy", default="lerobot/smolvla_metaworld")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    apply_default_env()

    output = args.output or (results_dir() / "replan_sweep")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "episodes.jsonl"
    for steps in args.steps:
        for group in ("baseline", "failure_noise"):
            _run_group(args, group, steps, path)

    rows = _summarize(_load_records(path))
    (output / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    for row in rows:
        print(json.dumps(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
