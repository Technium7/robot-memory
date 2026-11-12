#!/usr/bin/env python3
"""Append successful scripted demonstrations to an existing memory pool.

The new episodes are disjoint in seed and scene fingerprint from every role
already in the manifest. They are not added to compressor training, validation,
retrieval test, or the held-out online evaluation set.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env  # noqa: E402


def _log_attempt(path: Path | None, record: dict) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(record) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--start-seed", type=int, required=True)
    parser.add_argument("--max-attempts", type=int, default=5000)
    parser.add_argument("--attempt-log", type=Path, default=None)
    args = parser.parse_args()
    apply_default_env()
    from lerobot.envs.metaworld import TASK_POLICY_MAPPING, MetaworldEnv

    from robot_memory.episodes import record_successful_demo, save_demo_episode
    from robot_memory.manifest import load_manifest, write_manifest
    from robot_memory.tasks import episode_index, fingerprint_version_for, make_episode_id

    manifest = load_manifest(args.dataset / "manifest.json")
    task = str(manifest["task"])
    version = fingerprint_version_for(task)
    used_seeds = {int(record["seed"]) for record in manifest["episodes"].values()}
    fingerprints = {record["config_fingerprint"] for record in manifest["episodes"].values()}
    next_index = max(episode_index(episode_id) for episode_id in manifest["episodes"]) + 1
    template = json.loads(
        (args.dataset / "episodes" / manifest["roles"]["memory_pool"][0] / "meta.json").read_text()
    )
    provenance = {
        key: template[key]
        for key in ("policy_id", "policy_revision", "lerobot_commit", "lerobot_version", "metaworld_version", "mujoco_version", "camera", "obs_type", "image_dtype", "expert")
        if key in template
    }
    env = MetaworldEnv(task=task, obs_type="pixels_agent_pos", render_mode="rgb_array")
    seed = args.start_seed
    attempts = 0
    added = []
    try:
        while len(added) < args.count:
            if attempts >= args.max_attempts:
                raise SystemExit(f"stopped after {attempts} seeds with {len(added)} new demos")
            attempts += 1
            while seed in used_seeds:
                seed += 1
            current = seed
            seed += 1
            demo = record_successful_demo(
                env,
                TASK_POLICY_MAPPING[task](),
                seed=current,
                task=task,
                fingerprint_version=version,
            )
            if demo is None:
                print(f"seed {current}: expert failed")
                _log_attempt(args.attempt_log, {"task": task, "seed": current, "outcome": "expert_failed"})
                continue
            if demo["config_fingerprint"] in fingerprints:
                print(f"seed {current}: duplicate configuration")
                _log_attempt(args.attempt_log, {"task": task, "seed": current, "outcome": "duplicate_config"})
                continue
            episode_id = make_episode_id(task, next_index)
            next_index += 1
            demo.update(provenance)
            demo["task"] = task
            demo["episode_id"] = episode_id
            demo["role"] = "memory_pool"
            save_demo_episode(args.dataset / "episodes" / episode_id, demo)
            fingerprints.add(demo["config_fingerprint"])
            used_seeds.add(current)
            added.append(episode_id)
            record = {
                "episode_id": episode_id,
                "role": "memory_pool",
                "task": task,
                "seed": current,
                "success": True,
                "has_demo": True,
                "n_steps": int(demo["n_steps"]),
                "config_fingerprint": demo["config_fingerprint"],
                "scene": demo["scene"],
                "task_description": demo.get("task_description"),
                "fingerprint_version": version,
            }
            manifest["episodes"][episode_id] = record
            manifest["roles"]["memory_pool"].append(episode_id)
            print(f"memory {episode_id} seed {current} steps {demo['n_steps']} ({len(added)}/{args.count})")
            _log_attempt(
                args.attempt_log,
                {"task": task, "seed": current, "outcome": "accepted_memory", "episode_id": episode_id},
            )
    finally:
        env.close()
    manifest["expected_sizes"]["memory_pool"] = len(manifest["roles"]["memory_pool"])
    manifest.setdefault("extra_memory_note", "memory_pool was extended with held-out scripted successes")
    write_manifest(args.dataset / "manifest.json", manifest)
    print(f"memory_pool now {len(manifest['roles']['memory_pool'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
