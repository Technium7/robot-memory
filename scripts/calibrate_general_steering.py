#!/usr/bin/env python3
"""Measure unsteered success on held-out scenes and freeze alpha(p).

The scenes are disjoint from every dataset role. Online-eval outcomes are not
read. The exponent is written once per task before the final evaluation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.general_benchmark import (  # noqa: E402
    CALIBRATION_NOISES,
    CALIBRATION_SCENES,
    assert_calibration_disjoint,
    calibration_plan,
    freeze_steering,
    read_jsonl,
    append_unique_jsonl,
)
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS, EXPERIMENT_NAME  # noqa: E402
from robot_memory.tasks import dataset_dir_for, fingerprint_version_for  # noqa: E402


def _rollout(runtime, seed: int, noise: int, task: str) -> dict:
    sys.path.insert(0, str(ROOT / "scripts"))
    from eval_kv_steering import _rollout as rollout_episode

    version = fingerprint_version_for(task)
    captured: dict = {}
    episode = rollout_episode(
        runtime,
        seed,
        noise,
        None,
        expected_fingerprint=None,
        fingerprint_version=version,
        task=task,
        captured=captured,
    )
    episode["config_fingerprint"] = captured["config_fingerprint"]
    episode["noise_seed"] = noise
    episode["task"] = task
    return episode


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--scenes", type=int, default=CALIBRATION_SCENES)
    parser.add_argument("--noises", type=int, default=CALIBRATION_NOISES)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--policy", default="lerobot/smolvla_metaworld")
    args = parser.parse_args()
    apply_default_env()
    from robot_memory.policy_runtime import load_runtime

    tasks = list(args.tasks) if args.tasks else list(EVAL_TASKS)
    root = results_dir() / "general_task_benchmark" / "calibration"
    root.mkdir(parents=True, exist_ok=True)
    path = results_dir() / "general_task_benchmark" / "steering_manifest.json"
    frozen = {}
    if path.exists():
        for row in json.loads(path.read_text()).get("tasks", []):
            frozen[row["task"]] = row
    for task in tasks:
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        log = root / f"{task}.jsonl"
        done = {(int(row["seed"]), int(row["noise_seed"])) for row in read_jsonl(log)}
        pending = [
            (seed, noise)
            for seed in calibration_plan(manifest, scenes=args.scenes)
            for noise in range(args.noises)
            if (seed, noise) not in done
        ]
        if pending:
            runtime = load_runtime(task, args.policy, args.device)
            try:
                for seed, noise in pending:
                    episode = _rollout(runtime, seed, noise, task)
                    episode["episode_key"] = f"{seed}:{noise}"
                    append_unique_jsonl(log, episode, "episode_key")
                    print(f"{task} seed {seed} noise {noise}: success={episode['success']}", flush=True)
            finally:
                from lerobot.envs import close_envs

                close_envs(runtime["envs"])
        rows = read_jsonl(log)
        expected = args.scenes * args.noises
        if len(rows) != expected:
            raise SystemExit(f"{task} calibration has {len(rows)} episodes, expected {expected}")
        assert_calibration_disjoint(rows, manifest)
        successes = sum(bool(row["success"]) for row in rows)
        record = freeze_steering(task, successes, len(rows))
        record["scenes"] = args.scenes
        record["noises"] = args.noises
        frozen[task] = record
        (root / f"{task}.json").write_text(json.dumps(record, indent=2) + "\n")
        payload = {
            "experiment": EXPERIMENT_NAME,
            "tasks": [frozen[name] for name in EVAL_TASKS if name in frozen],
            "uses_online_eval": False,
        }
        path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
