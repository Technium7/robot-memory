#!/usr/bin/env python3
"""Unsteered SmolVLA on out-of-distribution Meta-World scenes (object/goal outside the training box).

Scenes come from a JSON file {task: [{rand_vec, out_cm, expert_steps}]} (make_ood_scenes.py): every scene is solvable
by the scripted expert. The scene is injected by overriding SawyerXYZEnv._get_state_rand_vec for the rollout's own
reset, and the reset scene is checked against it. Writes results/general_task_benchmark/ood/base_replan<R>/<task>.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from robot_memory.general_benchmark import append_unique_jsonl, read_jsonl  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402

STATE = {"vec": None}


def install_scene_override() -> None:
    from metaworld.sawyer_xyz_env import SawyerXYZEnv

    original = SawyerXYZEnv._get_state_rand_vec

    def override(self):
        if STATE["vec"] is None:
            return original(self)
        self._last_rand_vec = np.array(STATE["vec"], dtype=np.float64)
        return self._last_rand_vec

    SawyerXYZEnv._get_state_rand_vec = override


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--replan", type=int, default=50)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--policy", default="lerobot/smolvla_metaworld")
    args = parser.parse_args()
    apply_default_env()
    install_scene_override()
    from lerobot.envs import close_envs

    from eval_kv_steering import _rollout
    from robot_memory.policy_runtime import load_runtime

    scenes = json.loads(args.scenes.read_text())
    root = results_dir() / "general_task_benchmark" / "ood" / f"base_replan{args.replan}"
    root.mkdir(parents=True, exist_ok=True)
    mine = args.tasks[args.worker :: args.workers]
    print(f"worker {args.worker}/{args.workers}: {mine}", flush=True)
    for task in mine:
        log_path = root / f"{task}.jsonl"
        done = {str(r["episode_id"]) for r in read_jsonl(log_path)} if log_path.exists() else set()
        todo = [(i, s) for i, s in enumerate(scenes[task][: args.limit]) if f"{task}-ood-{i:03d}" not in done]
        if not todo:
            print(f"skip {task}: complete", flush=True)
            continue
        runtime = load_runtime(task, args.policy, args.device)
        runtime["policy"].config.n_action_steps = args.replan
        for sub in runtime["env"].envs:  # LeRobot creates the Meta-World env lazily; build it before injecting scenes
            ensure = getattr(sub.unwrapped, "_ensure_env", None)
            if ensure is not None:
                ensure()
        try:
            for i, scene in todo:
                seed = 700000 + i
                STATE["vec"] = scene["rand_vec"]
                captured: dict = {}
                try:
                    episode = _rollout(runtime, seed, seed, None, task=task, fingerprint_version=2, captured=captured)
                finally:
                    STATE["vec"] = None
                got = np.array(captured["scene"].get("_last_rand_vec", []), dtype=float)
                if got.shape != np.array(scene["rand_vec"]).shape or not np.allclose(got, scene["rand_vec"], atol=1e-6):
                    raise SystemExit(f"{task} scene {i}: reset to {got}, wanted {scene['rand_vec']}")
                episode.pop("retrieval", None)
                episode.update({"episode_id": f"{task}-ood-{i:03d}", "noise_seed": seed, "rand_vec": scene["rand_vec"],
                                "out_cm": scene["out_cm"], "expert_steps": scene["expert_steps"],
                                "config_fingerprint": captured["config_fingerprint"], "replan": args.replan, "arm": "base"})
                append_unique_jsonl(log_path, episode, "episode_id")
                print(f"ood base r{args.replan} {task} {i}: success={episode['success']} steps={episode['n_steps']}", flush=True)
        finally:
            close_envs(runtime["envs"])
    print("OOD_BASE_WORKER_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
