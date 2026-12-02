#!/usr/bin/env python3
"""Run serial paired SmolVLA rollouts using the sync20_mask25 protocol."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager, nullcontext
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


def read_rows(path, *, repair_tail=False):
    if not path.exists():
        return []
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    rows = []
    complete_tail = False
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError) as error:
            if repair_tail and number == len(lines) and not line.endswith(b"\n"):
                # Only a torn final record is recoverable. Preserve its bytes for diagnosis.
                timestamp = time.time_ns()
                backup = path.with_name(f"{path.name}.torn-{timestamp}")
                backup.write_bytes(line)
                with path.open("r+b") as handle:
                    handle.truncate(len(data) - len(line))
                    handle.flush()
                    os.fsync(handle.fileno())
                print(f"Recovered incomplete final record in {path}; saved bytes to {backup}", flush=True)
                break
            raise SystemExit(f"Invalid JSONL at {path}:{number}: {error}") from error
        if not isinstance(row, dict):
            raise SystemExit(f"Expected a JSON object at {path}:{number}")
        rows.append(row)
        complete_tail = number == len(lines) and not line.endswith(b"\n")
    if repair_tail and complete_tail:
        # A complete JSON record can survive even if its final newline did not.
        with path.open("ab") as handle:
            handle.write(b"\n")
            handle.flush()
            os.fsync(handle.fileno())
    return rows


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, content):
    handle = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            json.dump(content, handle, indent=2, allow_nan=False)
            handle.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def result_path(output, task, steps, arm):
    return output / f"flow{steps}" / arm / task / f"{ARMS[arm]}_flow{steps}.jsonl"


def run_id(plan, task, steps, arm):
    return hashlib.sha256(json.dumps([plan, task, steps, arm], sort_keys=True).encode()).hexdigest()


def validated_rows(path, plan, task, steps, arm, *, repair_tail=False):
    expected = plan["episodes"][task]
    identity = run_id(plan, task, steps, arm)
    rows = {}
    for row in read_rows(path, repair_tail=repair_tail):
        episode_id = row.get("episode_id")
        if not isinstance(episode_id, str):
            raise SystemExit(f"Invalid episode ID in {path}: {episode_id!r}")
        scene = expected.get(episode_id)
        if episode_id in rows:
            raise SystemExit(f"Duplicate episode ID in {path}: {episode_id}")
        if (scene is None or row.get("flow_run_id") != identity or row.get("num_flow_steps") != steps
                or any(row.get(key) != value for key, value in scene.items())):
            raise SystemExit(f"Incompatible resume row in {path}: {episode_id}")
        replan_count = row.get("n_replans")
        replans = row.get("flow_plans")
        wall = row.get("wall_seconds")
        if (type(row.get("success")) is not bool or type(row.get("n_steps")) is not int or row["n_steps"] < 1
                or type(wall) not in (int, float) or not math.isfinite(wall) or wall < 0
                or type(replan_count) is not int or replan_count < 1
                or not isinstance(replans, list) or len(replans) != replan_count
                or not all(isinstance(replan, dict) for replan in replans)
                or type(row.get("denoiser_calls")) is not int or row["denoiser_calls"] != replan_count * steps
                or any(type(row.get(key)) is not int or row[key] < 0 for key in ("prefix_calls", "extra_backbone_calls"))):
            raise SystemExit(f"Invalid completed result in {path}: {episode_id}")
        rows[episode_id] = row
    return rows


def require_files(paths):
    for path in paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise SystemExit(f"Required asset is missing or empty: {path}")


def require_space(directory, requested_bytes):
    directory.mkdir(parents=True, exist_ok=True)
    space = shutil.disk_usage(directory).free
    if space < requested_bytes:
        raise SystemExit(f"Insufficient free space under {directory}: {space:,} bytes available, "
                         f"{requested_bytes:,} required for this run")


@contextmanager
def exclusive_lock(path):
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another diffusion sweep holds {path}") from None
        yield lock


def safe_output(output, path):
    if path.resolve() != path or not path.is_relative_to(output):
        raise SystemExit(f"Refusing redirected sweep output path: {path}")
    return path


def execution_order(tasks, budgets):
    # Rotate conditions by task and visit the arms in alternating order so
    # both see early and late thermal/clock states. Record the exact order.
    conditions = [(budget, arm) for budget in budgets for arm in ARMS]
    order = []
    for index, task in enumerate(tasks):
        start = index % len(conditions)
        rotated = conditions[start:] + conditions[:start]
        order.extend((task, budget, arm) for budget, arm in rotated)
    return order


def policy_assets(policy_id, revisions):
    from huggingface_hub import snapshot_download, try_to_load_from_cache
    from huggingface_hub.constants import HF_HUB_CACHE
    from lerobot.configs.policies import PreTrainedConfig
    from transformers import AutoProcessor, AutoTokenizer

    patterns = ["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken", "*.jinja"]
    policy_cached = isinstance(
        try_to_load_from_cache(policy_id, "model.safetensors", revision=revisions.get(policy_id)), str
    )
    if not policy_cached:
        require_space(Path(HF_HUB_CACHE), 2 * 1024**3)
    snapshot = Path(snapshot_download(
        repo_id=policy_id, revision=revisions.get(policy_id), allow_patterns=patterns,
        local_files_only=policy_cached and revisions.get(policy_id) is not None,
    ))
    processor_paths = [snapshot / f"policy_{name}processor.json" for name in ("pre", "post")]
    require_files([snapshot / "config.json", snapshot / "model.safetensors", *processor_paths])
    policy_config = PreTrainedConfig.from_pretrained(str(snapshot))
    if (policy_config.type != "smolvla" or policy_config.num_steps != 10 or policy_config.chunk_size != 50
            or policy_config.max_action_dim != 32 or policy_config.compile_model
            or getattr(policy_config.rtc_config, "enabled", False)):
        raise SystemExit(f"Policy config does not match the published SmolVLA protocol: {snapshot / 'config.json'}")
    if policy_config.use_amp:
        raise SystemExit(f"Policy checkpoint activates AMP, unlike the reference: {snapshot / 'config.json'}")
    auxiliary_repos = {policy_config.vlm_model_name}
    tokenizer_repos = set()
    for path in processor_paths:
        for step in read_json(path)["steps"]:
            if state_file := step.get("state_file"):
                require_files([snapshot / state_file])
            if tokenizer := step.get("config", {}).get("tokenizer_name"):
                if not (snapshot / tokenizer).exists():
                    auxiliary_repos.add(tokenizer)
                    tokenizer_repos.add(tokenizer)

    resolved = {policy_id: snapshot.name}
    for repo in sorted(auxiliary_repos):
        expected = revisions.get(repo)
        # The pinned LeRobot resolves these explicit repository IDs at their
        # default ref. Retain that lookup in workers while forcing offline mode.
        needs_weights = repo == policy_config.vlm_model_name and policy_config.load_vlm_weights
        asset = "model.safetensors" if needs_weights else "tokenizer_config.json"
        asset_cached = isinstance(try_to_load_from_cache(repo, asset), str)
        if needs_weights and not asset_cached:
            require_space(Path(HF_HUB_CACHE), 3 * 1024**3)
        aux = Path(snapshot_download(
            repo_id=repo, allow_patterns=patterns, ignore_patterns=["onnx/*"],
            local_files_only=expected is not None and asset_cached,
        ))
        require_files([aux / asset])
        if expected is not None and aux.name != expected:
            raise SystemExit(f"Cached default ref for {repo} points to {aux.name}, expected {expected}. "
                             "Use the original HF cache or a fresh stage matched to the current assets.")
        if repo == policy_config.vlm_model_name:
            require_files([aux / "config.json", aux / "preprocessor_config.json"])
            AutoProcessor.from_pretrained(str(aux), local_files_only=True)
        if repo in tokenizer_repos:
            AutoTokenizer.from_pretrained(str(aux), local_files_only=True)
        resolved[repo] = aux.name
    if set(revisions) - set(resolved):
        raise SystemExit(f"HF dependencies changed: {sorted(set(revisions) - set(resolved))}")
    return snapshot, resolved


def runtime_metadata(device, policy_id, revisions, config, manifests, task, episode_id):
    source = ROOT / "third_party/lerobot"
    if not (source / ".git").exists():
        raise SystemExit(f"LeRobot submodule missing at {source}. Expected {PIN}.")
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True)
    if revision != PIN or dirty:
        raise SystemExit(f"Expected an unmodified LeRobot submodule at {PIN}; found {revision}.")
    packages = ("lerobot", "torch", "torchvision", "transformers", "numpy", "mujoco", "metaworld",
                "gymnasium", "huggingface_hub", "safetensors", "scipy", "PyYAML", "matplotlib")
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError as error:
            raise SystemExit(f"Missing package {package}; run scripts/setup.sh in the active environment") from error
    if versions["mujoco"] != "3.3.0" or versions["metaworld"] != "3.0.0":
        raise SystemExit("The reference environment requires MuJoCo 3.3.0 and Meta-World 3.0.0")

    import lerobot
    import numpy as np
    import torch
    from lerobot.envs import close_envs, make_env, make_env_config
    from lerobot.envs.utils import NEW_ROLLOUT_OPTION
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # verify import
    from lerobot.scripts.lerobot_eval import rollout  # verify import
    from eval_kv_steering import _load_encoder
    from robot_memory.manifest import config_fingerprint
    from robot_memory.memory_bank import load_bank
    from robot_memory.multitask import assert_bank_sources
    from robot_memory.scene import find_raw_env, snapshot_raw_env

    if not Path(lerobot.__file__).resolve().is_relative_to(source / "src"):
        raise SystemExit(f"Expected editable install from pinned submodule, found {lerobot.__file__}")
    if not callable(SmolVLAPolicy) or not callable(rollout):
        raise SystemExit("Pinned LeRobot SmolVLA rollout entry points are unavailable")
    accelerator = platform.processor()
    driver = None
    memory_bytes = None
    capability = None
    physical_device = None
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is unavailable in the active PyTorch environment")
        target = torch.device(device)
        with torch.cuda.device(target):
            # Check that CUDA accepts a real kernel launch and synchronize to surface launch errors.
            probe = torch.ones((16, 16), dtype=torch.bfloat16, device=target)
            _ = probe @ probe
            torch.cuda.synchronize(target)
            properties = torch.cuda.get_device_properties(target)
            accelerator = properties.name
            memory_bytes = properties.total_memory
            capability = [properties.major, properties.minor]
            physical_device = str(getattr(properties, "uuid", torch.cuda.current_device()))
            free, _ = torch.cuda.mem_get_info(target)
            print(f"CUDA {accelerator}: {free / 1024**3:.1f}/{memory_bytes / 1024**3:.1f} GiB free", flush=True)
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).splitlines()[0]

    print("Preflight: checking the compressor, bank and Meta-World renderer", flush=True)
    compressor = _load_encoder(CHECKPOINT.parents[1], "last_h", "cpu", checkpoint_path=CHECKPOINT)
    if compressor.transform_net is not None:
        raise SystemExit(f"Reference sweep requires the plain last_h checkpoint: {CHECKPOINT}")
    if any(not bool(torch.isfinite(param).all()) for param in compressor.parameters()):
        raise SystemExit(f"Nonfinite compressor weights in {CHECKPOINT}")
    bank = load_bank(BANK)
    actions, embeddings = bank["action_chunk"], bank["z"]
    if (len(actions) == 0 or actions.shape != (len(embeddings), config["chunk_size"], config["max_action_dim"])
            or embeddings.shape != (len(bank["episode_id"]), config["embedding_dim"])
            or not bool(torch.isfinite(actions).all()) or not bool(torch.isfinite(embeddings).all())):
        raise SystemExit(f"Invalid arrays in {BANK}")
    assert_bank_sources(bank, manifests)
    counts = {task: set() for task in manifests}
    for source, episode in zip(bank["task_id"], bank["episode_id"], strict=True):
        counts[source].add(episode)
    if any(len(ids) != config["shared_episodes_per_task"] for ids in counts.values()):
        raise SystemExit(f"Bank does not have 50 source episodes per task: {BANK}")
    envs = make_env(make_env_config("metaworld", task=task), n_envs=1, use_async_envs=False)
    try:
        env = next(iter(next(iter(envs.values())).values()))
        record = manifests[task]["episodes"][episode_id]
        observation, _ = env.reset(seed=[record["seed"]], options={NEW_ROLLOUT_OPTION: True})
        if not observation or not all(np.asarray(value).size and np.isfinite(value).all() for value in observation.values()):
            raise SystemExit(f"Invalid initial observation for {task}")
        version = int(record.get("fingerprint_version") or manifests[task].get("fingerprint_version", 1))
        actual = config_fingerprint(snapshot_raw_env(find_raw_env(env)), version=version, task=task)
        if actual != record["config_fingerprint"]:
            raise SystemExit(f"Meta-World scene mismatch for {task}/{episode_id}: "
                             f"expected {record['config_fingerprint']}, got {actual}")
        env.step(np.zeros(env.action_space.shape, dtype=env.action_space.dtype))
    finally:
        close_envs(envs)

    print("Preflight: resolving Hugging Face models and processors", flush=True)
    snapshot, resolved = policy_assets(policy_id, revisions)
    return {
        "policy_revision": snapshot.name, "policy_snapshot": str(snapshot), "hf_revisions": resolved,
        "host": platform.node(), "platform": platform.platform(), "device": device,
        "accelerator": accelerator, "cuda_build": torch.version.cuda, "cuda_driver": driver,
        "cuda_device_id": physical_device, "cuda_memory_bytes": memory_bytes, "cuda_capability": capability,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "python": platform.python_version(), "lerobot_commit": revision, "versions": versions,
        "rendering": {key: os.environ.get(key) for key in ("MUJOCO_GL", "PYOPENGL_PLATFORM", "MUJOCO_EGL_DEVICE_ID")},
        "simulator_workers": 1, "concurrent_conditions": 1, "warmup_replans_per_task_arm": 3,
    }


def assert_worker_assets(runtime, policy_id):
    from huggingface_hub import try_to_load_from_cache

    for repo, revision in runtime["hf_revisions"].items():
        if repo == policy_id:
            continue
        for asset in ("config.json", "tokenizer_config.json", "tokenizer.json"):
            cached = try_to_load_from_cache(repo, asset)
            if isinstance(cached, str):
                path = Path(cached)
                if path.parent.name == revision:
                    break
                raise SystemExit(f"HF cache ref changed during the run for {repo}: "
                                 f"expected {revision}, found {path.parent.name}")
        else:
            raise SystemExit(f"Required model or tokenizer files are absent from the HF cache for {repo}")


def run_condition(command, env, log_path, row_prefix, on_episode, lock_fds=()):
    # A separate session leaves one owner for interruption. A regular Ctrl-C
    # stops the worker and releases the locks once its process has exited.
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        log.write(f"\n--- Condition attempt started {time.strftime('%Y-%m-%d %H:%M:%S %z')} ---\n")
        with subprocess.Popen(
            command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors="replace", start_new_session=True, pass_fds=lock_fds,
        ) as worker:
            try:
                for line in worker.stdout:
                    log.write(line)
                    if line.startswith(row_prefix) and " seed " in line and " success=" in line:
                        episode_id = line[len(row_prefix):].split(maxsplit=1)[0]
                        on_episode(episode_id)
                return worker.wait()
            except BaseException:
                if worker.poll() is None:
                    worker.terminate()
                    try:
                        worker.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        worker.kill()
                        worker.wait()
                raise


def check_config(policy_id):
    import yaml

    config = yaml.safe_load(CONFIG.read_text())
    expected = {"policy": policy_id, "device": "cuda", "chunk_size": 50, "max_action_dim": 32,
                "embedding_dim": 64, "memory_sizes": [50], "steering_beta": 1,
                "retrieval_mode": "top1", "retrieval_k": 1, "shared_episodes_per_task": 50,
                "similarity_beta": False, "cosine_gamma": False}
    mismatches = [key for key, value in expected.items() if config.get(key) != value]
    if mismatches:
        raise SystemExit(f"{CONFIG} differs from the reference protocol: {', '.join(mismatches)}")
    return config


def planned_episodes(manifests, tasks, offset, limit):
    episodes = {}
    for task in tasks:
        manifest = manifests[task]
        episodes[task] = {}
        selected = manifest["roles"]["online_eval"][offset:offset + limit]
        for episode_id in selected:
            record = manifest["episodes"][episode_id]
            if type(record["seed"]) is not int or not isinstance(record["config_fingerprint"], str):
                raise SystemExit(f"Invalid seed or fingerprint for {task}/{episode_id}")
            episodes[task][episode_id] = {key: record[key] for key in ("seed", "config_fingerprint")}
            episodes[task][episode_id]["noise_seed"] = record["seed"]
        if len(episodes[task]) != limit:
            raise SystemExit(f"Insufficient or duplicated evaluation episodes for {task}")
    return episodes


def build_plan(args, tasks, steps, limit, roster, assets, manifests, calibration):
    rates = {}
    for row in read_json(calibration)["tasks"]:
        task = row["task"]
        rate = row["p_calibration"]
        if task in rates or type(rate) not in (int, float) or not 0 <= rate <= 1:
            raise SystemExit(f"Invalid or duplicate calibration rate for {task} in {calibration}")
        rates[task] = f"{rate:.8f}"
    if set(tasks) - set(rates):
        raise SystemExit(f"Missing calibration for {sorted(set(tasks) - set(rates))}")
    order = execution_order(tasks, steps)
    return {
        "schema": 2, "stage": args.stage, "tasks": list(tasks), "steps": steps, "arms": list(ARMS),
        "offset": args.offset, "limit": limit, "device": args.device,
        "episodes": planned_episodes(manifests, tasks, args.offset, limit),
        "planned_conditions": len(order), "planned_episodes": len(order) * limit,
        "execution_order": [list(condition) for condition in order],
        "tiers": {task: tier for tier, members in roster["tiers"].items() for task in members if task in tasks},
        "calibration": {task: rates[task] for task in tasks},
        "protocol": {"policy": roster["policy"], "chunk": 50, "execute": 20, "mask": 25,
                     "beta": 1, "retrieval": "top1", "bank": "shared_m50",
                     "schedule": "t^clip(calibration/cosine,0.05,4)", "noise": "noise_at_one",
                     "audit_noise": args.stage == "smoke"},
        "artifacts": {str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path): digest(path)
                      for path in assets},
        "sources": {str(path.relative_to(ROOT)): digest(path) for path in [
            Path(__file__).resolve(), ROOT / "scripts/eval_kv_steering.py",
            *sorted((ROOT / "src/robot_memory").glob("*.py")),
        ]},
    }


def checked_paths(output, plan):
    paths = {}
    for task, budget, arm in plan["execution_order"]:
        path = result_path(output, task, budget, arm)
        for member in (path, path.with_suffix(".json"), path.with_suffix(".log"), path.with_suffix(".failures.jsonl")):
            safe_output(output, member)
        paths[task, budget, arm] = path
    return paths


def read_saved_run(output, plan, paths, resume):
    metadata = safe_output(output, output / "metadata.json")
    saved = read_json(metadata) if metadata.exists() else None
    if saved is not None and {key: value for key, value in saved.items() if key != "runtime"} != plan:
        raise SystemExit(f"Run metadata does not match the plan for {output}")
    started_run = (output / "progress.json").exists() or any(
        member.exists() for path in paths.values() for member in (path, path.with_suffix(".json"), path.with_suffix(".log"))
    )
    if started_run and saved is None:
        raise SystemExit("Existing run output has no metadata; restore metadata.json or use a fresh directory")
    if started_run and not resume:
        raise SystemExit("Run exists; pass --resume")
    return saved


def dependency_revisions(args, saved, policy_id):
    revisions = dict(saved["runtime"]["hf_revisions"]) if saved is not None else {}
    if args.reference_run is not None:
        reference = read_json(args.reference_run / "metadata.json")["runtime"]["hf_revisions"]
        if revisions and revisions != reference:
            raise SystemExit("--reference-run pins different Hugging Face assets than this run")
        revisions = reference.copy()
    if args.policy_revision is not None:
        if policy_id in revisions and revisions[policy_id] != args.policy_revision:
            raise SystemExit("--policy-revision differs from this run's pinned asset")
        revisions[policy_id] = args.policy_revision
    return revisions


def validate_assets(args, roster, manifests, plan, saved):
    from robot_memory.manifest import validate_manifest

    revisions = dependency_revisions(args, saved, roster["policy"])
    config = check_config(roster["policy"])
    if read_json(CHECKPOINT.with_suffix(".json"))["sha256"] != digest(CHECKPOINT):
        raise SystemExit(f"Compressor checkpoint does not match its sidecar hash: {CHECKPOINT}")
    bank_metadata = read_json(BANK.with_suffix(".json"))
    if bank_metadata["episodes_per_task"] != 50 or bank_metadata["source_tasks"] != len(manifests):
        raise SystemExit(f"Bank sidecar does not describe the shared m50 bank: {BANK.with_suffix('.json')}")
    for manifest in manifests.values():
        validate_manifest(manifest)
    task = plan["tasks"][0]
    episode_id = next(iter(plan["episodes"][task]))
    return runtime_metadata(args.device, roster["policy"], revisions, config, manifests, task, episode_id)


def progress_tracker(output, total, complete):
    path = output / "progress.json"
    progress = read_json(path) if path.exists() else {}
    previous_seconds = progress.get("elapsed_seconds", 0)
    started = time.monotonic()
    started_episodes = complete
    attempts = progress.get("condition_attempts", [])

    def update(completed, status, *, active=None, show=False):
        duration = time.monotonic() - started
        interval_episodes = completed - started_episodes
        estimate = duration / interval_episodes * (total - completed) if interval_episodes > 0 else None
        payload = {
            "status": status, "active_condition": active, "completed_episodes": completed, "planned_episodes": total,
            "elapsed_seconds": previous_seconds + duration, "active_elapsed_seconds": duration,
            "eta_seconds": estimate, "condition_attempts": attempts,
        }
        write_json(path, payload)
        if show:
            eta = f"{estimate / 60:.1f}m" if estimate is not None else "pending"
            print(f"{completed}/{total} episodes | elapsed {payload['elapsed_seconds'] / 60:.1f}m | ETA {eta} | {status}", flush=True)

    return attempts, update


def evaluator_command(path, plan, task, budget, arm):
    command = [
        sys.executable, "scripts/eval_kv_steering.py",
        "--config", str(CONFIG), "--task", task, "--checkpoint", str(CHECKPOINT),
        "--bank", str(BANK), "--methods", arm, "--memory-sizes", "50",
        "--success-rate", plan["calibration"][task], "--example-videos", "0", "--device", plan["device"],
        "--n-action-steps", "20", "--steer-steps", "25", "--result-dir", str(path.parent),
        "--run", str(CHECKPOINT.parents[1]), "--resume-episodes", "--force",
        "--num-flow-steps", str(budget), "--flow-run-id", run_id(plan, task, budget, arm),
        "--offset", str(plan["offset"]), "--limit", str(plan["limit"]),
        "--policy-snapshot", plan["runtime"]["policy_snapshot"],
    ]
    if plan["protocol"]["audit_noise"]:
        command.append("--audit-flow")
    return command


def execute_conditions(output, plan, paths, rows, lock_fds):
    total = plan["planned_episodes"]
    limit = plan["limit"]
    completed = sum(len(value) for value in rows.values())
    attempts, update = progress_tracker(output, total, completed)
    failures_path = output / "failed_conditions.json"
    failures = read_json(failures_path) if failures_path.exists() else []
    env = dict(os.environ, SLURM_JOB_ID=os.environ.get("SLURM_JOB_ID", "sync20-mask25"),
               PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    update(completed, "running", show=True)
    for number, ((task, budget, arm), path) in enumerate(paths.items(), start=1):
        done = rows[task, budget, arm]
        if len(done) == limit and path.with_suffix(".json").exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Condition {number}/{len(paths)}: {task} {budget} {arm} ({len(done)}/{limit})", flush=True)
        active = {"task": task, "steps": budget, "arm": arm, "log": str(path.with_suffix(".log").relative_to(output))}
        before = completed
        observed = set(done)
        attempt_start = time.monotonic()
        update(completed, "running", active=active)

        def on_episode(episode_id):
            nonlocal completed
            if episode_id in plan["episodes"][task] and episode_id not in observed:
                observed.add(episode_id)
                completed += 1
                update(completed, "running", active=active, show=True)

        code = None
        problem = None
        interrupted = False
        try:
            assert_worker_assets(plan["runtime"], plan["protocol"]["policy"])
            code = run_condition(evaluator_command(path, plan, task, budget, arm), env,
                                 path.with_suffix(".log"), f"{path.stem} ", on_episode, lock_fds)
            if code != 0:
                problem = f"Evaluator exited with status {code}"
            else:
                verified = validated_rows(path, plan, task, budget, arm)
                completed = before + len(verified) - len(done)
                if len(verified) != limit or not path.with_suffix(".json").exists():
                    problem = "Evaluator did not write all planned rows and the condition summary"
                else:
                    validate_summary(path, plan, (task, budget, arm), verified)
        except KeyboardInterrupt:
            interrupted = True
        except (Exception, SystemExit) as error:
            problem = f"{type(error).__name__}: {error}"
        attempts.append({**active, "elapsed_seconds": time.monotonic() - attempt_start,
                         "completed_episodes": completed - before, "exit_code": code,
                         "interrupted": interrupted, "error": problem})
        if interrupted:
            update(completed, "interrupted", active=active, show=True)
            print("Run interrupted. Resume with the original command plus --resume.", flush=True)
            return 130
        if problem is not None:
            failures.append({**active, "exit_code": code, "error": problem, "resolved": False})
            write_json(failures_path, failures)
            update(completed, "failed", active=active, show=True)
            print(f"Stopped after first failed condition: {problem}. Inspect {path.with_suffix('.log')}.", flush=True)
            return 1
        for failure in failures:
            if all(failure[key] == active[key] for key in ("task", "steps", "arm")):
                failure["resolved"] = True
        if failures:
            write_json(failures_path, failures)
        update(completed, "running", show=True)
    update(completed, "complete", show=True)
    return 0


def validate_summary(path, plan, condition, logged):
    summary_path = path.with_suffix(".json")
    summary = read_json(summary_path)
    if (not isinstance(summary, dict) or summary.get("n_episodes") != len(logged)
            or summary.get("n_success") != sum(row["success"] for row in logged.values())
            or summary.get("flow_run_id") != run_id(plan, *condition)):
        raise SystemExit(f"Invalid condition summary: {summary_path}")


def interrupt_on_sigterm(signum, frame):
    raise KeyboardInterrupt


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
    parser.add_argument("--reference-run", type=Path, help="Reuse the Hugging Face revisions from this run directory.")
    parser.add_argument("--policy-revision", help="Hugging Face policy commit SHA for an initial run.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan-only", action="store_true", help="Write and verify a plan without importing the rollout runtime.")
    mode.add_argument("--preflight", action="store_true", help="Validate runtime and cache assets, then exit before rollouts.")
    args = parser.parse_args()
    if args.policy_revision and (len(args.policy_revision) != 40
                                 or not all(char in "0123456789abcdef" for char in args.policy_revision)):
        parser.error("--policy-revision must be a full 40-character Hugging Face commit SHA")
    summary = BENCHMARK / "summary.json"
    calibration = BENCHMARK / "steering_manifest.json"
    assets = [summary, CONFIG, calibration, CHECKPOINT, CHECKPOINT.with_suffix(".json"),
              BANK, BANK.with_suffix(".json")]
    require_files(assets)
    roster = read_json(summary)["roster"]
    selected = {"smoke": ("assembly-v3", "dial-turn-v3"), "pilot": PILOT}
    tasks = args.tasks or selected.get(args.stage, roster["evaluation_tasks"])
    steps = args.steps or ([10, 4, 1] if args.stage == "smoke" else [10, 8, 6, 4])
    limit = args.limit if args.limit is not None else {"smoke": 3, "pilot": 25, "full": 100}[args.stage]
    for values, allowed in ((tasks, roster["evaluation_tasks"]), (steps, None)):
        if len(set(values)) != len(values) or (allowed and not set(values) <= set(allowed)):
            parser.error(f"invalid or repeated selection {values}")
    if min(steps) < 1 or args.offset < 0 or not 1 <= limit <= 100 - args.offset:
        parser.error("positive flow steps and an episode slice within the first 100 are required")
    requested_output = (args.output or OUTPUT / args.stage).absolute()
    output = requested_output.resolve()
    if not output.is_relative_to(OUTPUT.resolve()) or output == OUTPUT.resolve() or OUTPUT.resolve() != OUTPUT:
        parser.error(f"choose a run directory below {OUTPUT}")
    if requested_output != output:
        parser.error("output path must not contain symlinks or unresolved parent components")
    apply_default_env()
    manifest_paths = {
        task: data_dir() / (LEGACY_PUSH_WALL_DIR if task == "push-wall-v3" else f"tasks/{task}") / "manifest.json"
        for task in roster["evaluation_tasks"]
    }
    require_files(manifest_paths.values())
    manifests = {task: read_json(path) for task, path in manifest_paths.items()}
    plan = build_plan(args, tasks, steps, limit, roster, assets + list(manifest_paths.values()), manifests, calibration)
    require_space(output, 1024**2)
    # Serialize stages across worktrees for the invoking user. GPU contention
    # from other applications or accounts remains the operator's responsibility.
    host_lock = Path(tempfile.gettempdir()) / f"robot-memory-diffusion-{os.getuid()}.lock"
    runtime_lock = nullcontext() if args.plan_only else exclusive_lock(host_lock)
    with exclusive_lock(safe_output(output, output / ".lock")) as stage_lock, runtime_lock as sweep_lock:
        for name in ("plan.json", "metadata.json", "progress.json", "failed_conditions.json", "preflight_failure.json"):
            safe_output(output, output / name)
        paths = checked_paths(output, plan)
        protocol = output / "plan.json"
        if protocol.exists() and read_json(protocol) != plan:
            raise SystemExit(f"Run plan changed for {output}; choose a new directory")
        write_json(protocol, plan)
        print(f"{args.stage}: {len(tasks)} tasks, {len(paths)} conditions, {plan['planned_episodes']} episodes", flush=True)
        if args.plan_only:
            return 0
        saved = read_saved_run(output, plan, paths, args.resume)
        # Validate all existing rows before importing the GPU runtime. A
        # truncated final record is quarantined only on an explicit resume.
        rows = {
            condition: validated_rows(path, saved, *condition, repair_tail=args.resume and not args.preflight)
            if saved is not None else {}
            for condition, path in paths.items()
        }
        for condition, logged in rows.items():
            if len(logged) == limit and paths[condition].with_suffix(".json").exists():
                validate_summary(paths[condition], saved, condition, logged)
        if not args.preflight:
            remaining = plan["planned_episodes"] - sum(len(logged) for logged in rows.values())
            require_space(output, 32 * 1024**2 + remaining * 64 * 1024)
        try:
            plan["runtime"] = validate_assets(args, roster, manifests, plan, saved)
            if saved is not None and saved != plan:
                raise SystemExit("Runtime or assets changed; resume on the original environment or use a new directory")
        except (Exception, SystemExit) as error:
            write_json(output / "preflight_failure.json", {"error_type": type(error).__name__, "error": str(error)})
            raise
        (output / "preflight_failure.json").unlink(missing_ok=True)
        write_json(output / "metadata.json", plan)
        print("Preflight passed", flush=True)
        if args.preflight:
            return 0
        old_sigterm = signal.signal(signal.SIGTERM, interrupt_on_sigterm)
        try:
            return execute_conditions(output, plan, paths, rows, (stage_lock.fileno(), sweep_lock.fileno()))
        finally:
            signal.signal(signal.SIGTERM, old_sigterm)


if __name__ == "__main__":
    raise SystemExit(main())
