#!/usr/bin/env python3
"""Run serial paired SmolVLA rollouts using the sync20_mask25 protocol."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env, data_dir  # noqa: E402
from robot_memory.tasks import LEGACY_PUSH_WALL_DIR  # noqa: E402

BENCHMARK = ROOT / "results/general_task_benchmark"
REFERENCE = BENCHMARK / "sync20_mask25"
OUTPUT = ROOT / "results/diffusion_steps"
CONFIG = ROOT / "configs/general_task_benchmark.yaml"
CHECKPOINT = BENCHMARK / "compressor/checkpoints/general_last_h.pt"
BANK = BENCHMARK / "banks/shared_m50.npz"
PIN = "2b8aeee410753fcfaa44ec259707474bf6141b62"
ARMS = {"base": "base_a20", "last_h": "last_h_m50_a20_s25"}
PILOT = (
    "assembly-v3", "push-wall-v3", "dial-turn-v3", "basketball-v3", "handle-pull-v3",
    "lever-pull-v3", "pick-out-of-hole-v3", "reach-v3",
)


def read_json(path):
    return json.loads(path.read_text())


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=2) + "\n")
    temporary.replace(path)


def result_path(output, task, steps, arm):
    return output / f"flow{steps}" / arm / task / f"{ARMS[arm]}_flow{steps}.jsonl"


def run_id(plan, task, steps, arm):
    return hashlib.sha256(json.dumps([plan, task, steps, arm], sort_keys=True).encode()).hexdigest()


def validated_rows(path, plan, task, steps, arm):
    expected = plan["episodes"][task]
    identity = run_id(plan, task, steps, arm)
    rows = {}
    for row in read_rows(path):
        episode_id = row["episode_id"]
        scene = expected.get(episode_id)
        if (episode_id in rows or scene is None or row.get("flow_run_id") != identity
                or row.get("num_flow_steps") != steps
                or any(row.get(key) != value for key, value in scene.items())):
            raise SystemExit(f"Incompatible resume row in {path}: {episode_id}")
        rows[episode_id] = row
    return rows


def runtime_metadata(device, policy_id, policy_revision=None):
    source = ROOT / "third_party/lerobot"
    if not (source / ".git").exists():
        raise SystemExit(f"LeRobot submodule missing at {source}. Expected {PIN}.")
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True)
    if revision != PIN or dirty:
        raise SystemExit(f"Expected a clean LeRobot submodule at {PIN}; found {revision}.")
    import lerobot
    import torch
    from huggingface_hub import snapshot_download

    if not Path(lerobot.__file__).resolve().is_relative_to(source / "src"):
        raise SystemExit(f"Expected editable install from pinned submodule, found {lerobot.__file__}")
    accelerator = platform.processor()
    driver = None
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is unavailable")
        accelerator = torch.cuda.get_device_name(torch.device(device))
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).splitlines()[0]
    snapshot = Path(snapshot_download(
        repo_id=policy_id, revision=policy_revision,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken"],
    ))
    return {
        "policy_revision": snapshot.name, "policy_snapshot": str(snapshot),
        "host": platform.node(), "platform": platform.platform(), "device": device,
        "accelerator": accelerator, "cuda_build": torch.version.cuda, "cuda_driver": driver,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "python": platform.python_version(), "lerobot_commit": revision,
        "versions": {name: importlib.metadata.version(name) for name in (
            "lerobot", "torch", "torchvision", "transformers", "numpy", "mujoco", "metaworld", "gymnasium",
        )},
        "rendering": {key: os.environ.get(key) for key in ("MUJOCO_GL", "PYOPENGL_PLATFORM", "MUJOCO_EGL_DEVICE_ID")},
        "simulator_workers": 1, "concurrent_conditions": 1, "warmup_replans_per_task_arm": 1,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "pilot", "full"))
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--steps", type=int, nargs="+")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    roster = read_json(BENCHMARK / "summary.json")["roster"]
    selected = {"smoke": ("assembly-v3", "dial-turn-v3"), "pilot": PILOT}
    tasks = args.tasks or selected.get(args.stage, roster["evaluation_tasks"])
    steps = args.steps or ([10, 4, 1] if args.stage == "smoke" else [10, 8, 6, 4])
    limit = args.limit if args.limit is not None else {"smoke": 3, "pilot": 25, "full": 100}[args.stage]
    for values, allowed in ((tasks, roster["evaluation_tasks"]), (steps, None)):
        if len(set(values)) != len(values) or (allowed and not set(values) <= set(allowed)):
            parser.error(f"invalid or repeated selection {values}")
    if min(steps) < 1 or args.offset < 0 or not 1 <= limit <= 100 - args.offset:
        parser.error("positive flow steps and an episode slice within the first 100 are required")
    output = (args.output or OUTPUT / args.stage).resolve()
    if not output.is_relative_to(OUTPUT.resolve()) or output == OUTPUT.resolve():
        parser.error(f"choose a run directory below {OUTPUT}")
    apply_default_env()
    calibration = BENCHMARK / "steering_manifest.json"
    rates = {row["task"]: f"{row['p_calibration']:.8f}" for row in read_json(calibration)["tasks"]}
    manifests = {
        task: data_dir() / (LEGACY_PUSH_WALL_DIR if task == "push-wall-v3" else f"tasks/{task}") / "manifest.json"
        for task in roster["evaluation_tasks"]
    }
    episodes = {}
    for task in tasks:
        manifest = read_json(manifests[task])
        episodes[task] = {}
        for episode_id in manifest["roles"]["online_eval"][args.offset:args.offset + limit]:
            record = manifest["episodes"][episode_id]
            episodes[task][episode_id] = {key: record[key] for key in ("seed", "config_fingerprint")}
            episodes[task][episode_id]["noise_seed"] = record["seed"]
        if len(episodes[task]) != limit:
            raise SystemExit(f"Insufficient evaluation episodes for {task}")
    norm_indexes = []
    for task in tasks:
        for layout in ("features", "features_last_h"):
            index = manifests[task].parent / layout / "index.json"
            if index.exists():
                norm_indexes.append(index)
                break
    plan = {
        "schema": 1, "stage": args.stage, "tasks": list(tasks), "steps": steps, "arms": list(ARMS),
        "offset": args.offset, "limit": limit, "device": args.device, "episodes": episodes,
        "tiers": {task: tier for tier, members in roster["tiers"].items() for task in members if task in tasks},
        "calibration": {task: rates[task] for task in tasks},
        "protocol": {"policy": roster["policy"], "chunk": 50, "execute": 20, "mask": 25,
                     "beta": 1, "retrieval": "top1", "bank": "shared_m50",
                     "schedule": "t^clip(calibration/cosine,0.05,4)", "noise": "noise_at_one",
                     "audit_noise": args.stage == "smoke"},
        "artifacts": {str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path): digest(path)
                      for path in (CONFIG, calibration, CHECKPOINT, BANK, *manifests.values(), *norm_indexes)},
        "sources": {str(path.relative_to(ROOT)): digest(path) for path in [
            Path(__file__).resolve(), ROOT / "scripts/eval_kv_steering.py",
            *sorted((ROOT / "src/robot_memory").glob("*.py")),
        ]},
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = output / "plan.json"
        if protocol.exists() and read_json(protocol) != plan:
            raise SystemExit(f"Run plan changed for {output}; choose a new directory")
        write_json(protocol, plan)
        if args.plan_only:
            return 0
        metadata = output / "metadata.json"
        if metadata.exists() and not args.resume:
            raise SystemExit("Run exists; pass --resume")
        # Check existing rows before attempting to import the rollout runtime.
        saved = read_json(metadata) if metadata.exists() else None
        if saved is not None:
            for task in tasks:
                for budget in steps:
                    for arm in ARMS:
                        validated_rows(result_path(output, task, budget, arm), saved, task, budget, arm)
        revision = saved["runtime"]["policy_revision"] if saved is not None else None
        try:
            plan["runtime"] = runtime_metadata(args.device, roster["policy"], revision)
        except (Exception, SystemExit) as error:
            write_json(output / "preflight_failure.json", {"error_type": type(error).__name__, "error": str(error)})
            raise
        (output / "preflight_failure.json").unlink(missing_ok=True)
        if saved is not None and saved != plan:
            raise SystemExit("Runtime changed; choose a new directory")
        write_json(metadata, plan)
        env = dict(os.environ, SLURM_JOB_ID=os.environ.get("SLURM_JOB_ID", "sync20-mask25"), PYTHONUNBUFFERED="1")
        task_failures = []
        for task in tasks:
            for budget in steps:
                for arm in ARMS:
                    path = result_path(output, task, budget, arm)
                    rows = validated_rows(path, plan, task, budget, arm)
                    if len(rows) == limit and path.with_suffix(".json").exists():
                        continue
                    path.parent.mkdir(parents=True, exist_ok=True)
                    command = [
                        sys.executable, "scripts/eval_kv_steering.py",
                        "--config", str(CONFIG), "--task", task, "--checkpoint", str(CHECKPOINT),
                        "--bank", str(BANK), "--methods", arm, "--memory-sizes", "50",
                        "--success-rate", rates[task], "--example-videos", "0", "--device", args.device,
                        "--n-action-steps", "20", "--steer-steps", "25", "--result-dir", str(path.parent),
                        "--run", str(CHECKPOINT.parents[1]), "--resume-episodes", "--force",
                        "--num-flow-steps", str(budget), "--flow-run-id", run_id(plan, task, budget, arm),
                        "--offset", str(args.offset), "--limit", str(limit),
                        "--policy-snapshot", plan["runtime"]["policy_snapshot"],
                    ]
                    if args.stage == "smoke":
                        command.append("--audit-flow")
                    print(f"{task} {budget} {arm} ({len(rows)}/{limit})", flush=True)
                    with path.with_suffix(".log").open("a") as log:
                        result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                    if result.returncode:
                        task_failures.append({"task": task, "steps": budget, "arm": arm,
                                              "exit_code": result.returncode, "log": str(path.with_suffix(".log"))})
                        write_json(output / "failed_conditions.json", task_failures)
        write_json(output / "failed_conditions.json", task_failures)
        return bool(task_failures)


if __name__ == "__main__":
    raise SystemExit(main())
