#!/usr/bin/env python3
"""Collect disjoint scripted-expert datasets for one Meta-World task.

Demonstrations come from Meta-World's scripted expert. Roles are assigned by
a fixed shuffle after collection, so seed order is not the split. Online
evaluation entries are held-out reset configurations and do not store a trajectory.
The task name is stored on every episode. Push-wall keeps its existing ids
and directory. Other tasks use ``<task>-######`` ids.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env, project_root  # noqa: E402


def _load_config(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text())


def _policy_revision(root: Path) -> str | None:
    snapshots = root / ".cache" / "huggingface" / "hub" / "models--lerobot--smolvla_metaworld" / "snapshots"
    if not snapshots.exists():
        return None
    names = sorted(path.name for path in snapshots.iterdir() if path.is_dir())
    return names[-1] if names else None


def _existing(output: Path) -> tuple[list[dict], list[dict], set[str], set[int]]:
    demos = []
    online = []
    fingerprints: set[str] = set()
    seeds: set[int] = set()
    episodes = output / "episodes"
    if not episodes.exists():
        return demos, online, fingerprints, seeds
    for directory in sorted(path for path in episodes.iterdir() if (path / "meta.json").exists()):
        meta = json.loads((directory / "meta.json").read_text())
        fingerprints.add(meta["config_fingerprint"])
        seeds.add(int(meta["seed"]))
        if (directory / "actions.npy").exists():
            demos.append(meta)
        else:
            online.append(meta)
    return demos, online, fingerprints, seeds


def _rewrite_role(output: Path, episode_id: str, role: str) -> dict:
    path = output / "episodes" / episode_id / "meta.json"
    meta = json.loads(path.read_text())
    meta["role"] = role
    meta["has_demo"] = role != "online_eval"
    path.write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def _log_attempt(path: Path | None, record: dict) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(record) + "\n")


def collect(args: argparse.Namespace) -> None:
    import numpy as np
    from lerobot.envs.metaworld import TASK_POLICY_MAPPING, MetaworldEnv

    from robot_memory.episodes import record_online_config, record_successful_demo, save_demo_episode, save_online_episode
    from robot_memory.manifest import ALL_ROLES, validate_manifest, write_manifest
    from robot_memory.scene import varying_fields
    from robot_memory.tasks import fingerprint_version_for, make_episode_id, episode_index
    from robot_memory.versions import collect_versions

    output = args.output
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and not args.force:
        raise SystemExit(f"{manifest_path} already exists. Refusing to change the split.")
    if args.force and manifest_path.exists():
        manifest_path.unlink()

    sizes = {
        "compressor_train": args.train,
        "compressor_val": args.val,
        "retrieval_test": args.test,
        "memory_pool": args.memory,
        "online_eval": args.online,
    }
    n_demo = sum(sizes[role] for role in ("compressor_train", "compressor_val", "retrieval_test", "memory_pool"))
    demos, online, fingerprints, used_seeds = _existing(output)
    versions = collect_versions(project_root())
    revision = _policy_revision(project_root())
    provenance = {
        "task": args.task,
        "policy_id": args.policy,
        "policy_revision": revision,
        "lerobot_commit": versions.get("lerobot_commit"),
        "lerobot_version": (versions.get("packages") or {}).get("lerobot"),
        "metaworld_version": (versions.get("packages") or {}).get("metaworld"),
        "mujoco_version": (versions.get("packages") or {}).get("mujoco"),
        "camera": "corner2",
        "obs_type": "pixels_agent_pos",
        "image_dtype": "uint8",
        "expert": "metaworld.policies.TASK_POLICY_MAPPING",
    }

    env = MetaworldEnv(task=args.task, obs_type="pixels_agent_pos", render_mode="rgb_array")
    runtime = None
    signature = None
    seed = args.start_seed
    attempts = 0
    fingerprint_version = fingerprint_version_for(args.task)
    next_index = 0
    for meta in demos + online:
        next_index = max(next_index, episode_index(meta["episode_id"]) + 1)
    reproduced = None
    try:
        if getattr(args, "prefix_only", False):
            from robot_memory.policy_runtime import action_norm_signature, load_runtime

            runtime = load_runtime(args.task, args.policy, args.device)
            signature = action_norm_signature(runtime["normalizer"])
        while len(demos) < n_demo or len(online) < sizes["online_eval"]:
            if attempts >= args.max_attempts:
                raise SystemExit(f"stopped after {attempts} seeds with {len(demos)} demos and {len(online)} online configs")
            attempts += 1
            while seed in used_seeds:
                seed += 1
            current = seed
            seed += 1
            if len(demos) < n_demo:
                expert = TASK_POLICY_MAPPING[args.task]()
                demo = record_successful_demo(
                    env, expert, seed=current, task=args.task, fingerprint_version=fingerprint_version
                )
                if demo is None:
                    print(f"seed {current}: expert failed")
                    _log_attempt(getattr(args, "attempt_log", None), {"task": args.task, "seed": current, "outcome": "expert_failed"})
                    continue
                if int(demo["n_steps"]) < int(args.action_horizon):
                    print(
                        f"seed {current}: {demo['n_steps']} steps is shorter than the action horizon {args.action_horizon}"
                    )
                    _log_attempt(
                        getattr(args, "attempt_log", None),
                        {
                            "task": args.task,
                            "seed": current,
                            "outcome": "shorter_than_horizon",
                            "n_steps": int(demo["n_steps"]),
                        },
                    )
                    continue
                if demo["config_fingerprint"] in fingerprints:
                    print(f"seed {current}: duplicate configuration")
                    _log_attempt(getattr(args, "attempt_log", None), {"task": args.task, "seed": current, "outcome": "duplicate_config"})
                    continue
                if reproduced is None:
                    again = record_successful_demo(
                        env,
                        TASK_POLICY_MAPPING[args.task](),
                        seed=current,
                        task=args.task,
                        fingerprint_version=fingerprint_version,
                    )
                    reproduced = again is not None and again["config_fingerprint"] == demo["config_fingerprint"]
                    if not reproduced:
                        raise SystemExit(f"seed {current} did not reproduce its object/goal configuration")
                episode_id = make_episode_id(args.task, next_index)
                next_index += 1
                demo.update(provenance)
                demo["episode_id"] = episode_id
                demo["role"] = "unassigned"
                if getattr(args, "prefix_only", False):
                    from robot_memory.prefix_store import store_prefix_demo

                    shape = store_prefix_demo(
                        output,
                        demo,
                        runtime,
                        action_horizon=args.action_horizon,
                        sample_stride=args.sample_stride,
                        batch_size=args.batch_size,
                    )
                    demo.pop("images", None)
                    print(f"prefix {episode_id}: {shape}")
                else:
                    save_demo_episode(output / "episodes" / episode_id, demo)
                fingerprints.add(demo["config_fingerprint"])
                used_seeds.add(current)
                demos.append(json.loads((output / "episodes" / episode_id / "meta.json").read_text()))
                print(f"demo {episode_id} seed {current} steps {demo['n_steps']} ({len(demos)}/{n_demo})")
                _log_attempt(
                    getattr(args, "attempt_log", None),
                    {"task": args.task, "seed": current, "outcome": "accepted_demo", "episode_id": episode_id},
                )
                continue
            config = record_online_config(
                env, seed=current, task=args.task, fingerprint_version=fingerprint_version
            )
            if config["config_fingerprint"] in fingerprints:
                print(f"seed {current}: duplicate configuration")
                _log_attempt(getattr(args, "attempt_log", None), {"task": args.task, "seed": current, "outcome": "duplicate_config"})
                continue
            episode_id = make_episode_id(args.task, next_index)
            next_index += 1
            config.update(provenance)
            config["episode_id"] = episode_id
            config["role"] = "online_eval"
            save_online_episode(output / "episodes" / episode_id, config)
            fingerprints.add(config["config_fingerprint"])
            used_seeds.add(current)
            online.append(config)
            print(f"online {episode_id} seed {current} ({len(online)}/{sizes['online_eval']})")
            _log_attempt(
                getattr(args, "attempt_log", None),
                {"task": args.task, "seed": current, "outcome": "accepted_online", "episode_id": episode_id},
            )
    finally:
        env.close()
        if runtime is not None:
            from lerobot.envs import close_envs

            close_envs(runtime["envs"])

    if len(demos) < n_demo or len(online) < sizes["online_eval"]:
        raise SystemExit("collection finished short of the requested sizes")

    generator = np.random.default_rng(args.seed)
    order = list(range(len(demos)))
    generator.shuffle(order)
    # Extra demos beyond the requested pool stay out of every role.
    chosen = [demos[index] for index in order[:n_demo]]
    cursor = 0
    roles: dict[str, list[str]] = {role: [] for role in ALL_ROLES}
    episodes = {}
    for role in ("compressor_train", "compressor_val", "retrieval_test", "memory_pool"):
        for _ in range(sizes[role]):
            meta = _rewrite_role(output, chosen[cursor]["episode_id"], role)
            roles[role].append(meta["episode_id"])
            episodes[meta["episode_id"]] = _manifest_record(meta)
            cursor += 1
    for meta in online[: sizes["online_eval"]]:
        meta = _rewrite_role(output, meta["episode_id"], "online_eval")
        roles["online_eval"].append(meta["episode_id"])
        episodes[meta["episode_id"]] = _manifest_record(meta)

    scenes = [episodes[episode_id]["scene"] for episode_id in episodes]
    manifest = {
        "task": args.task,
        "policy": args.policy,
        "policy_revision": revision,
        "seed": args.seed,
        "start_seed": args.start_seed,
        "seed_reproduced_configuration": reproduced,
        "fields_that_vary": varying_fields(scenes),
        "fingerprint_version": fingerprint_version,
        "expected_sizes": sizes,
        "versions": versions,
        "provenance": provenance,
        "roles": roles,
        "episodes": episodes,
        "note": (
            "Roles are a seeded shuffle of successful scripted demonstrations, plus held-out "
            "online configurations that store no trajectory. Gradients may use compressor_train only."
        ),
    }
    validate_manifest(manifest, output)
    write_manifest(manifest_path, manifest)
    if getattr(args, "prefix_only", False):
        from robot_memory.manifest import DEMO_ROLES
        from robot_memory.prefix_store import write_prefix_index

        write_prefix_index(
            output / "features_last_h" / "index.json",
            action_horizon=int(args.action_horizon),
            sample_stride=int(args.sample_stride),
            action_norm=signature,
            task=args.task,
            roles=list(DEMO_ROLES),
        )
    print(f"Wrote {manifest_path}")


def _manifest_record(meta: dict) -> dict:
    return {
        "episode_id": meta["episode_id"],
        "role": meta["role"],
        "seed": int(meta["seed"]),
        "success": meta.get("success"),
        "has_demo": bool(meta.get("has_demo", meta["role"] != "online_eval")),
        "n_steps": int(meta.get("n_steps") or 0),
        "config_fingerprint": meta["config_fingerprint"],
        "scene": meta["scene"],
        "task_description": meta.get("task_description"),
        "task": meta.get("task"),
        "fingerprint_version": meta.get("fingerprint_version"),
    }


def check(path: Path) -> None:
    from robot_memory.manifest import load_manifest

    manifest = load_manifest(path)
    print(
        f"OK {path}: "
        + ", ".join(f"{role}={len(ids)}" for role, ids in manifest["roles"].items())
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "kv_compressor.yaml")
    parser.add_argument("--task", default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--train", type=int, default=None)
    parser.add_argument("--val", type=int, default=None)
    parser.add_argument("--test", type=int, default=None)
    parser.add_argument("--memory", type=int, default=None)
    parser.add_argument("--online", type=int, default=None)
    parser.add_argument("--start-seed", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-attempts", type=int, default=20000)
    parser.add_argument("--prefix-only", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--check", type=Path, default=None)
    parser.add_argument("--attempt-log", type=Path, default=None)
    args = parser.parse_args()
    apply_default_env()
    if args.check is not None:
        check(args.check)
        return 0
    config = _load_config(args.config)
    sizes = config["dataset_sizes"]
    args.task = args.task or config["task"]
    if isinstance(args.task, list):
        raise SystemExit("pass one task with --task")
    args.policy = config["policy"]
    args.train = sizes["compressor_train"] if args.train is None else args.train
    args.val = sizes["compressor_val"] if args.val is None else args.val
    args.test = sizes["retrieval_test"] if args.test is None else args.test
    args.memory = sizes["memory_pool"] if args.memory is None else args.memory
    args.online = sizes["online_eval"] if args.online is None else args.online
    args.start_seed = config["start_seed"] if args.start_seed is None else args.start_seed
    args.seed = config["seed"] if args.seed is None else args.seed
    args.device = args.device or config["device"]
    args.batch_size = int(config["extract_batch_size"] if args.batch_size is None else args.batch_size)
    args.action_horizon = int(config["action_horizon"])
    args.sample_stride = int(config["sample_stride"])
    if args.output is None:
        from robot_memory.tasks import dataset_dir_for

        args.output = dataset_dir_for(args.task)
    collect(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
