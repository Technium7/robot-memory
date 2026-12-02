#!/usr/bin/env python3
"""Closed-loop push-wall steering with the existing flow-matching mixer.

``oracle`` is the existing uncompressed steerer: the scripted expert for that
same reset, indexed by time. It is not a memory_pool lookup. ``random``,
``last_kv``, ``all_kv``, and ``last_h`` retrieve action chunks from the
memory_pool bank.

Top-1 cosine retrieval is the default and keeps the historical result names.
Passing ``--retrieval-k`` or ``--retrieval-mode`` writes a separate ``topk``
result whose prior is the weighted aggregate of the retrieved chunks.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import nullcontext
from math import isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env, results_dir  # noqa: E402


def _config(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text())


def _append_sweep_row(path: Path, row: dict) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to append to symlink: {path}")
    line = json.dumps(row, allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def _rollout(
    runtime,
    seed: int,
    torch_seed: int,
    video_path: Path | None,
    expected_fingerprint: str | None = None,
    fingerprint_version: int = 1,
    task: str | None = None,
    captured: dict | None = None,
    motion_trace: list | None = None,
    flow_probe=None,
) -> dict:
    import time

    import numpy as np
    import torch
    from lerobot.scripts.lerobot_eval import rollout
    from lerobot.utils.io_utils import write_video

    # Seed immediately before LeRobot's rollout. Do not reset the vector env
    # here. An earlier reset that omits LeRobot's new-rollout option leaves
    # FreezeAfterEpisodeEnd frozen, and a real extra reset still changes the
    # first image SmolVLA sees. The fingerprint is read from the reset that
    # rollout itself performs.
    torch.manual_seed(torch_seed)
    np.random.seed(torch_seed)
    frames: list[np.ndarray] = []
    seen: dict[str, str] = {}

    def render(_env) -> None:
        if (expected_fingerprint is not None or captured is not None) and "fingerprint" not in seen:
            from robot_memory.manifest import config_fingerprint
            from robot_memory.scene import find_raw_env, snapshot_raw_env

            scene = snapshot_raw_env(find_raw_env(runtime["env"]))
            seen["fingerprint"] = config_fingerprint(
                scene,
                version=fingerprint_version,
                task=task if fingerprint_version >= 2 else None,
            )
            if flow_probe is not None and expected_fingerprint is not None and seen["fingerprint"] != expected_fingerprint:
                raise ValueError(
                    f"seed {seed} reset to {seen['fingerprint']}, manifest has {expected_fingerprint}"
                )
            if captured is not None:
                captured["config_fingerprint"] = seen["fingerprint"]
                captured["scene"] = scene
        if video_path is not None:
            frames.append(np.asarray(runtime["env"].envs[0].render()).copy())
        if motion_trace is not None:
            from robot_memory.motion_trace import snapshot_simulator

            motion_trace.append(snapshot_simulator(runtime["env"]))

    runtime["policy"].eval()
    started = time.perf_counter()
    with flow_probe.observe(rollout) if flow_probe is not None else nullcontext():
        data = rollout(
            env=runtime["env"],
            policy=runtime["policy"],
            env_preprocessor=runtime["env_preprocessor"],
            env_postprocessor=runtime["env_postprocessor"],
            preprocessor=runtime["preprocessor"],
            postprocessor=runtime["postprocessor"],
            seeds=[seed],
            render_callback=render if (video_path is not None or expected_fingerprint is not None or captured is not None or motion_trace is not None) else None,
        )
    if expected_fingerprint is not None and seen.get("fingerprint") != expected_fingerprint:
        raise SystemExit(
            f"seed {seed} reset to {seen.get('fingerprint')}, manifest has {expected_fingerprint}"
        )
    done = data["done"][0].to(dtype=torch.int)
    done_index = int(torch.argmax(done).item()) if bool(done.any()) else data["done"].shape[1] - 1
    keep = done_index + 1
    success = bool(data["success"][0, :keep].any().item())
    rewards = data["reward"][0, :keep]
    if frames and video_path is not None:
        video_path.parent.mkdir(parents=True, exist_ok=True)
        fps = int(runtime["env"].unwrapped.metadata["render_fps"])
        write_video(video_path, frames[: keep + 1], fps)
    result = {
        "seed": seed,
        "success": success,
        "n_steps": int(keep),
        "sum_reward": float(rewards.sum().item()),
        "max_reward": float(rewards.max().item()),
        "wall_seconds": time.perf_counter() - started,
        "video_path": None if video_path is None else str(video_path),
    }
    if motion_trace is not None:
        result["action"] = data["action"][0, :keep].detach().cpu()
        result["success_trace"] = data["success"][0, :keep].detach().cpu()
        result["done_trace"] = data["done"][0, :keep].detach().cpu()
    return result


def _oracle_prior(runtime, task: str, seed: int):
    import torch
    from lerobot.policies.common.vla_utils import pad_vector

    from robot_memory.expert_demo import record_expert_demo
    from robot_memory.flow_steering import normalize_env_actions

    demo = record_expert_demo(task, seed)
    normalized = normalize_env_actions(torch.as_tensor(demo["actions"]), runtime["normalizer"])
    return pad_vector(normalized, runtime["policy"].config.max_action_dim).cpu(), bool(demo["success"])


def _load_encoder(run: Path, encoder: str, device: str, filename: str | None = None, checkpoint_path: Path | None = None):
    import torch

    from robot_memory.compressors import build_compressor, mlp_hidden_layers_from_checkpoint
    from robot_memory.kv_cache import freeze_module

    path = checkpoint_path or (run / "checkpoints" / f"{filename or encoder}.pt")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    module = build_compressor(
        encoder,
        n_layers=checkpoint["n_layers"],
        layer_dim=checkpoint["layer_dim"],
        embedding_dim=checkpoint["embedding_dim"],
        mlp_hidden_layers=mlp_hidden_layers_from_checkpoint(checkpoint),
    )
    module.load_state_dict(checkpoint["state_dict"])
    module.feature_representation = checkpoint.get("representation", "vlm_prefix_output")
    freeze_module(module)
    module.to(device)
    transform_state = checkpoint.get("transform_state_dict")
    module.transform_net = None
    if transform_state:
        kind = checkpoint.get("transform_kind")
        if kind in {"command_rigid", "command_similarity"}:
            from robot_memory.command_correction import CommandCorrectionNet

            transform = CommandCorrectionNet(
                int(checkpoint["embedding_dim"]),
                with_scale=kind == "command_similarity",
            )
        else:
            from robot_memory.action_invariant import ActionTransformNet

            transform = ActionTransformNet(int(checkpoint["embedding_dim"]))
        transform.load_state_dict(transform_state)
        freeze_module(transform)
        transform.to(device)
        module.transform_net = transform
    from robot_memory.embedding_geometry import checkpoint_retrieval_center

    center_mean, center_source = checkpoint_retrieval_center(checkpoint)
    module.center_mean = center_mean
    module.center_mean_source = center_source
    module.ema_centered = bool(checkpoint.get("ema_centered", False))
    module.ema_momentum = checkpoint.get("ema_momentum")
    return module


def _load_trajectory_head(path: Path, device: str):
    import torch

    from robot_memory.kv_cache import freeze_module
    from robot_memory.trajectory_correction import TrajectoryCorrectionNet

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    spec = checkpoint["trajectory_correction"]
    head = TrajectoryCorrectionNet(
        int(checkpoint["embedding_dim"]),
        mode=str(spec["mode"]),
        translation_limit=tuple(float(value) for value in spec["translation_limit"]),
        rotation_limit=float(spec["rotation_limit"]),
        use_gate=bool(spec.get("use_gate", True)),
    )
    head.load_state_dict(checkpoint["state_dict"])
    head.action_scale = float(spec.get("action_scale", 0.01))
    freeze_module(head)
    head.to(device)
    head.checkpoint_sha256 = checkpoint.get("sha256")
    return head


def _retrieval_summary(log: list[dict] | None, query_task: str | None = None) -> dict | None:
    if not log:
        return None
    disagreements = [float(row["disagreement"]) for row in log if row.get("disagreement") is not None]
    distinct = [float(row["n_distinct_episodes"]) for row in log if row.get("n_distinct_episodes") is not None]
    top_scores = [float(row["scores"][0]) for row in log if row.get("scores") and row["scores"][0] is not None]
    steering_betas = [float(row["steering_beta"]) for row in log if row.get("steering_beta") is not None]
    sources = []
    for row in log:
        row_sources = row.get("source_tasks") or []
        if row_sources:
            sources.append(str(row_sources[0]))
    correct = None
    if query_task is not None and sources:
        correct = sum(source == query_task for source in sources) / len(sources)
    return {
        "n_queries": len(log),
        "mean_disagreement": (sum(disagreements) / len(disagreements)) if disagreements else None,
        "mean_distinct_source_episodes": (sum(distinct) / len(distinct)) if distinct else None,
        "mean_top_score": (sum(top_scores) / len(top_scores)) if top_scores else None,
        "mean_steering_beta": (sum(steering_betas) / len(steering_betas)) if steering_betas else None,
        "query_task": query_task,
        "source_tasks": sources,
        "fraction_correct_task": correct,
        "queries": list(log),
    }


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _condition_retrieval_stats(episodes: list[dict]) -> dict:
    disagreements = []
    distinct = []
    top_scores = []
    steering_betas = []
    for episode in episodes:
        retrieval = episode.get("retrieval") or {}
        if retrieval.get("mean_disagreement") is not None:
            disagreements.append(float(retrieval["mean_disagreement"]))
        if retrieval.get("mean_distinct_source_episodes") is not None:
            distinct.append(float(retrieval["mean_distinct_source_episodes"]))
        if retrieval.get("mean_top_score") is not None:
            top_scores.append(float(retrieval["mean_top_score"]))
        if retrieval.get("mean_steering_beta") is not None:
            steering_betas.append(float(retrieval["mean_steering_beta"]))
    correct = [
        float(episode["retrieval"]["fraction_correct_task"])
        for episode in episodes
        if (episode.get("retrieval") or {}).get("fraction_correct_task") is not None
    ]
    walls = [float(episode["wall_seconds"]) for episode in episodes if episode.get("wall_seconds") is not None]
    return {
        "mean_action_disagreement": _mean(disagreements),
        "mean_distinct_source_episodes": _mean(distinct),
        "mean_top_score": _mean(top_scores),
        "mean_steering_beta": _mean(steering_betas),
        "fraction_correct_task": _mean(correct),
        "mean_wall_seconds": _mean(walls),
    }


def _summarize(method: str, memory_episodes, episodes: list[dict], extra: dict) -> dict:
    from robot_memory.reporting import wilson_interval

    successes = sum(1 for episode in episodes if episode["success"])
    total = len(episodes)
    low, high = wilson_interval(successes, total)
    return {
        "method": method,
        "memory_episodes": memory_episodes,
        "n_success": successes,
        "n_episodes": total,
        "success_rate": successes / total if total else None,
        "wilson_low": low,
        "wilson_high": high,
        "episodes": episodes,
        **extra,
    }


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "kv_compressor.yaml")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--task", default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--correction-checkpoint",
        type=Path,
        default=None,
        help="Frozen trajectory-correction head. Does not replace the compressor checkpoint.",
    )
    parser.add_argument("--bank", type=Path, default=None)
    parser.add_argument("--allowed-tasks", nargs="*", default=None)
    parser.add_argument("--run", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--methods", nargs="+", default=["base", "oracle", "random", "last_kv", "all_kv"])
    parser.add_argument("--memory-sizes", type=int, nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--example-videos", type=int, default=1)
    parser.add_argument("--schedule", choices=["square", "early", "sqrt", "constant"], default=None)
    parser.add_argument(
        "--gamma-power",
        type=float,
        default=None,
        help="Use gamma(t) = t^power with beta 1. Overrides --schedule.",
    )
    parser.add_argument(
        "--success-rate",
        type=float,
        default=None,
        help="Base success rate r. Each retrieval uses p = clip(r / cosine, 0.05, 4).",
    )
    parser.add_argument("--variant", default=None)
    parser.add_argument("--retrieval-k", type=int, default=None)
    parser.add_argument("--retrieval-mode", choices=["top1", "uniform", "softmax"], default=None)
    parser.add_argument("--retrieval-temperature", type=float, default=None)
    parser.add_argument("--result-dir", type=Path, default=None)
    parser.add_argument(
        "--similarity-beta",
        action="store_true",
        help="Set beta to max(0, cosine) of the retrieved memory, as in the proposal.",
    )
    parser.add_argument(
        "--cosine-gamma",
        action="store_true",
        help="Use gamma(t) = t ** (1 + max(0, cosine)) instead of beta times a fixed schedule.",
    )
    parser.add_argument(
        "--center-embeddings",
        action="store_true",
        help="Subtract the mean of the normalized bank embeddings and L2-normalize again before cosine retrieval.",
    )
    parser.add_argument(
        "--steer-steps",
        type=int,
        default=None,
        help="Steer only the first N actions in each chunk. Later actions follow the base field. 16 uses a 16-step memory prior padded to the 50-step chunk.",
    )
    parser.add_argument(
        "--n-action-steps",
        type=int,
        default=None,
        help="Execute this many predicted actions before replanning. The checkpoint default is 50.",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--resume-episodes",
        action="store_true",
        help="Append each finished episode to a jsonl and skip ids already in that file.",
    )
    parser.add_argument("--num-flow-steps", type=positive_int)
    parser.add_argument("--audit-flow", action="store_true", help="Record actual time tensors and noise hashes.")
    parser.add_argument("--flow-run-id", help="Provenance fingerprint for resumable sweep rows.")
    parser.add_argument("--policy-snapshot", type=Path, help="Immutable local HF snapshot for the sweep.")
    args = parser.parse_args()
    if args.offset < 0:
        parser.error("--offset must be non-negative")
    if args.num_flow_steps is not None and args.resume_episodes and not args.flow_run_id:
        parser.error("resuming a flow sweep requires --flow-run-id from the sweep runner")
    if args.num_flow_steps is not None and args.result_dir is not None:
        published = ROOT / "results/general_task_benchmark/sync20_mask25"
        if args.result_dir.resolve().is_relative_to(published.resolve()):
            parser.error("flow sweeps require a new output directory")
    apply_default_env()
    config = _config(args.config)
    import numpy as np

    from lerobot.envs import close_envs

    from robot_memory.flow_steering import ClosestActionSteerer, OracleActionSteerer
    from robot_memory.manifest import assert_memory_episode_ids, load_manifest, validate_manifest
    from robot_memory.memory_bank import load_bank
    from robot_memory.tasks import dataset_dir_for
    from robot_memory.policy_runtime import load_runtime
    from robot_memory.retrieved_steering import (
        CosineRetriever,
        RandomRetriever,
        RetrievedActionSteerer,
        retrieval_result_suffix,
    )

    retrieval_explicit = (
        args.retrieval_k is not None or args.retrieval_mode is not None or args.retrieval_temperature is not None
    )
    retrieval_k = 1 if args.retrieval_k is None else int(args.retrieval_k)
    retrieval_mode = "top1" if args.retrieval_mode is None else args.retrieval_mode
    retrieval_temperature = 0.05 if args.retrieval_temperature is None else float(args.retrieval_temperature)
    if retrieval_k < 1:
        raise SystemExit(f"--retrieval-k must be positive, got {retrieval_k}")
    if retrieval_mode == "top1" and args.retrieval_k not in (None, 1):
        raise SystemExit("top1 retrieval uses --retrieval-k 1")
    if retrieval_mode == "top1":
        retrieval_k = 1
    if args.similarity_beta and args.cosine_gamma:
        raise SystemExit("--similarity-beta and --cosine-gamma cannot be combined")
    if args.steer_steps is not None and int(args.steer_steps) < 1:
        raise SystemExit(f"--steer-steps must be positive, got {args.steer_steps}")
    if args.n_action_steps is not None and int(args.n_action_steps) < 1:
        raise SystemExit(f"--n-action-steps must be positive, got {args.n_action_steps}")
    if retrieval_mode == "softmax" and retrieval_temperature <= 0:
        raise SystemExit(f"--retrieval-temperature must be positive, got {retrieval_temperature}")
    retrieved_methods = {"last_kv", "all_kv", "last_h", "full_h"}

    task = args.task or config["task"]
    if isinstance(task, list):
        raise SystemExit("pass one task with --task")
    dataset = args.dataset or dataset_dir_for(str(task))
    run = args.run or (results_dir() / "kv_compression")
    device = args.device or config["device"]
    sizes = args.memory_sizes or [int(size) for size in config["memory_sizes"]]
    def read_eval_manifest(path: Path) -> dict:
        if args.flow_run_id is None:
            return load_manifest(path)
        # The sweep replays live scenes and reads actions from the shared bank.
        manifest = json.loads(path.read_text())
        validate_manifest(manifest)
        return manifest

    manifest = read_eval_manifest(dataset / "manifest.json")
    if manifest.get("task") and str(manifest["task"]) != str(task):
        raise SystemExit(f"manifest task is {manifest['task']}, requested {task}")
    fingerprint_version = int(manifest.get("fingerprint_version", 1))
    import torch

    norm_index = dataset / "features" / "index.json"
    if not norm_index.exists():
        norm_index = dataset / "features_last_h" / "index.json"
    signature = None
    if args.flow_run_id is None and (norm_index.exists() or args.num_flow_steps is None):
        signature = json.loads(norm_index.read_text())["action_norm"]
    online_ids = list(manifest["roles"]["online_eval"])[args.offset:]
    if args.limit is not None:
        online_ids = online_ids[: args.limit]
    beta = float(config["steering_beta"])
    if args.success_rate is not None and (args.gamma_power is not None or args.schedule is not None):
        raise SystemExit("--success-rate replaces --gamma-power and --schedule")
    if args.success_rate is not None and (args.similarity_beta or args.cosine_gamma):
        raise SystemExit("--success-rate cannot be combined with similarity beta or cosine gamma")
    if args.gamma_power is not None and args.gamma_power <= 0:
        raise SystemExit(f"--gamma-power must be positive, got {args.gamma_power}")
    from robot_memory.adaptive_steering import gamma_schedule, steering_exponent

    exponent_for = None
    if args.success_rate is not None:
        rate = float(args.success_rate)
        if not 0.0 <= rate <= 1.0:
            raise SystemExit(f"--success-rate must be in [0, 1], got {rate}")
        schedule = gamma_schedule(rate)

        def exponent_for(cosine: float, success_rate: float = rate) -> float:
            return steering_exponent(success_rate, cosine)
    else:
        task_schedule = (config.get("task_schedules") or {}).get(str(task))
        schedule = (
            f"pow:{args.gamma_power:g}"
            if args.gamma_power is not None
            else (args.schedule or task_schedule or str(config["steering_schedule"]))
        )
    runtime = load_runtime(str(task), str(args.policy_snapshot or config["policy"]), device)
    if signature is None and args.flow_run_id is None:
        from robot_memory.policy_runtime import action_norm_signature

        signature = action_norm_signature(runtime["normalizer"])
    action_mean = None if signature is None else torch.tensor(signature["mean"], dtype=torch.float32)
    action_std = None if signature is None else torch.tensor(signature["std"], dtype=torch.float32)
    if args.num_flow_steps is not None:
        policy = runtime["policy"]
        if args.flow_run_id is not None:
            if int(policy.config.chunk_size) != 50 or int(policy.model.config.num_steps) != 10:
                raise SystemExit("Expected a 50-action SmolVLA policy with a native 10-step budget")
            if policy.model._rtc_enabled():
                raise SystemExit("The synchronous sweep requires SmolVLA real-time chunking to be disabled")
        policy.config.num_steps = args.num_flow_steps
        policy.model.config.num_steps = args.num_flow_steps
    effective_steps = int(runtime["policy"].model.config.num_steps)
    if args.n_action_steps is not None:
        chunk_size = int(runtime["policy"].config.chunk_size)
        if int(args.n_action_steps) > chunk_size:
            raise SystemExit(
                f"--n-action-steps {args.n_action_steps} exceeds the predicted chunk size {chunk_size}"
            )
        runtime["policy"].config.n_action_steps = int(args.n_action_steps)
        runtime["policy"].reset()
    if args.num_flow_steps is not None:
        policy_parameters = list(runtime["policy"].parameters())
        inference_runtime = {
            "policy_parameter_dtypes": sorted({str(parameter.dtype) for parameter in policy_parameters}),
            "policy_parameter_devices": sorted({str(parameter.device) for parameter in policy_parameters}),
            "noise_dtype": "torch.float32",
            "policy_mode": "eval",
            "gradient_mode": "inference_mode",
            "autocast": False,
        }
    if args.result_dir is not None:
        out_dir = args.result_dir
    elif args.num_flow_steps is not None:
        out_dir = run / "flow_steps" / str(effective_steps)
    elif retrieval_explicit:
        out_dir = run / "topk"
    elif args.schedule is None:
        out_dir = run / "steering"
    else:
        out_dir = run / "steering" / "by_schedule" / schedule
    out_dir.mkdir(parents=True, exist_ok=True)
    modules = {}
    # Record same-scene expert priors before the eval env renders. Opening
    # another MuJoCo env after that env has started changes the images the
    # next steered rollout sees, while the object pose stays the same.
    oracle_priors: dict[int, tuple] = {}
    if "oracle" in args.methods or "closest_action" in args.methods:
        for episode_id in online_ids:
            seed = int(manifest["episodes"][episode_id]["seed"])
            oracle_priors[seed] = _oracle_prior(runtime, str(task), seed)
    try:
        conditions = []
        if "base" in args.methods:
            conditions.append(("base", None, None))
        if "oracle" in args.methods:
            conditions.append(("oracle", None, None))
        for size in sizes:
            for method in ("random", "last_kv", "all_kv", "last_h", "full_h", "closest_action"):
                if method in args.methods:
                    conditions.append((method, size, None))
        for method, size, _ in conditions:
            label = method if size is None else f"{method}_m{size}"
            if args.variant and method == "last_h" and size is not None:
                label = f"last_h_{args.variant}_m{size}"
            elif args.variant and method in {"last_kv", "all_kv"}:
                label = f"{label}_{args.variant}"
            if retrieval_explicit and method in retrieved_methods:
                label = f"{label}_{retrieval_result_suffix(retrieval_k, retrieval_mode, retrieval_temperature)}"
            if args.similarity_beta and method in retrieved_methods:
                label = f"{label}_simbeta"
            if args.cosine_gamma and method in retrieved_methods:
                label = f"{label}_cosgamma"
            if args.center_embeddings and method in retrieved_methods:
                label = f"{label}_centered"
            if args.n_action_steps is not None:
                label = f"{label}_a{int(args.n_action_steps)}"
            if args.steer_steps is not None and method != "base":
                label = f"{label}_s{int(args.steer_steps)}"
            if args.num_flow_steps is not None:
                label = f"{label}_flow{effective_steps}"
            path = out_dir / f"{label}.json"
            if path.exists() and not args.force:
                print(f"skip {label}")
                continue
            bank = None
            bank_path = None
            module = None
            checkpoint_sha = None
            if method in {"random", "last_kv", "all_kv", "last_h", "full_h", "closest_action"}:
                if args.bank is not None:
                    bank_path = args.bank
                elif method == "closest_action":
                    bank_name = "last_h"
                    bank_path = run / "banks" / bank_name / f"m{size}.npz"
                elif method == "full_h":
                    bank_name = "full_h"
                    bank_path = run / "banks" / bank_name / f"m{size}.npz"
                else:
                    encoder = "last_kv" if method == "random" else method
                    bank_name = f"{encoder}_{args.variant}" if args.variant and method != "random" else encoder
                    bank_path = run / "banks" / bank_name / f"m{size}.npz"
                bank = load_bank(bank_path)
                if bank.get("task_id"):
                    from robot_memory.multitask import assert_bank_sources
                    from robot_memory.tasks import dataset_dir_for

                    manifests = {}
                    for task_name in sorted(set(bank["task_id"])):
                        manifest_path = dataset_dir_for(task_name) / "manifest.json"
                        manifests[task_name] = read_eval_manifest(manifest_path)
                    assert_bank_sources(bank, manifests)
                else:
                    assert_memory_episode_ids(set(bank["episode_id"]), manifest)
                if method in {"last_kv", "all_kv", "last_h"}:
                    filename = f"{method}_{args.variant}" if args.variant else method
                    modules[method] = modules.get(method) or _load_encoder(
                        run, method, device, filename=filename, checkpoint_path=args.checkpoint
                    )
                    module = modules[method]
                    if args.flow_run_id is not None and getattr(module, "transform_net", None) is not None:
                        raise SystemExit("The sweep checkpoint must not include an action transform")
                    if args.correction_checkpoint is not None and not getattr(module, "trajectory_head_loaded", False):
                        module.transform_net = _load_trajectory_head(args.correction_checkpoint, device)
                        module.trajectory_head_loaded = True
                    sidecar = (args.checkpoint.with_suffix(".json") if args.checkpoint is not None else run / "checkpoints" / f"{filename}.json")
                    if sidecar.exists():
                        checkpoint_sha = json.loads(sidecar.read_text()).get("sha256")
            saved_success = 0
            saved_failure = 0
            episodes = []
            log_path = out_dir / f"{label}.jsonl" if args.resume_episodes else None
            done_ids: set[str] = set()
            if log_path is not None:
                from robot_memory.general_benchmark import read_jsonl

                logged = read_jsonl(log_path)
                if args.num_flow_steps is not None:
                    expected = {str(episode_id) for episode_id in online_ids}
                    for row in logged:
                        episode_id = str(row["episode_id"])
                        if (row.get("flow_run_id") != args.flow_run_id
                            or row.get("num_flow_steps") != effective_steps
                            or episode_id not in expected
                            or row.get("seed") != manifest["episodes"][episode_id]["seed"]):
                            raise SystemExit(f"Incompatible sweep row in {log_path}: {episode_id}")
                done_ids = {str(row["episode_id"]) for row in logged}
                if len(done_ids) != len(logged):
                    raise SystemExit(f"{log_path} repeats an episode id")
            warmup_replans_remaining = 3
            for episode_id in online_ids:
                if episode_id in done_ids:
                    print(f"skip {label} {episode_id}")
                    continue
                record = manifest["episodes"][episode_id]
                seed = int(record["seed"])
                torch_seed = seed
                video = None
                # The path is filled after we know success, so render into a temp list only
                # when we still need an example. Rendering every episode is expensive; the
                # first episodes are always rendered up to the example budget times two.
                want_video = saved_success < args.example_videos or saved_failure < args.example_videos
                video = out_dir / "videos" / f"{label}_{episode_id}.mp4" if want_video else None
                steerer = None
                expert_success = None
                if method == "oracle":
                    prior, expert_success = oracle_priors[seed]
                    steerer = OracleActionSteerer(
                        runtime["policy"], prior, beta=beta, schedule=schedule, steer_steps=args.steer_steps
                    )
                elif method == "closest_action":
                    prior, expert_success = oracle_priors[seed]
                    steerer = ClosestActionSteerer(
                        runtime["policy"],
                        prior,
                        bank["action_chunk"],
                        beta=beta,
                        schedule=schedule,
                        episode_ids=list(bank["episode_id"]),
                        steer_steps=args.steer_steps,
                    )
                elif method == "full_h":
                    steerer = RetrievedActionSteerer(
                        runtime["policy"],
                        None,
                        "full_h",
                        _bank_retriever(
                            bank,
                            retrieval_k=retrieval_k if retrieval_explicit else 1,
                            retrieval_mode=retrieval_mode if retrieval_explicit else "top1",
                            retrieval_temperature=retrieval_temperature,
                            allowed_tasks=args.allowed_tasks,
                            center=args.center_embeddings,
                        ),
                        beta=beta,
                        schedule=schedule,
                        similarity_beta=args.similarity_beta,
                        cosine_gamma=args.cosine_gamma,
                        schedule_from_cosine=exponent_for,
                        steer_steps=args.steer_steps,
                    )
                elif method == "random":
                    steerer = RetrievedActionSteerer(
                        runtime["policy"],
                        module if module is not None else _identity_module(device),
                        "last_kv",
                        RandomRetriever(
                            bank["action_chunk"],
                            np.random.default_rng(torch_seed + 17),
                            episode_ids=list(bank["episode_id"]),
                            task_ids=list(bank["task_id"]) if bank.get("task_id") else None,
                            timesteps=[int(value) for value in bank["timestep"].tolist()],
                        ),
                        beta=beta,
                        schedule=schedule,
                        steer_steps=args.steer_steps,
                    )
                elif method in retrieved_methods:
                    transform = getattr(module, "transform_net", None)
                    if args.variant == "invariant" and transform is None:
                        raise SystemExit("invariant checkpoint has no learned scale/rotation network")
                    checkpoint_center = getattr(module, "center_mean", None)
                    retriever = _bank_retriever(
                        bank,
                        retrieval_k=retrieval_k if retrieval_explicit else 1,
                        retrieval_mode=retrieval_mode if retrieval_explicit else "top1",
                        retrieval_temperature=retrieval_temperature,
                        allowed_tasks=args.allowed_tasks,
                        center=bool(args.center_embeddings) and checkpoint_center is None,
                        center_mean=checkpoint_center,
                    )
                    steerer = RetrievedActionSteerer(
                        runtime["policy"],
                        module,
                        method,
                        retriever,
                        beta=beta,
                        schedule=schedule,
                        transform=transform,
                        action_mean=action_mean,
                        action_std=action_std,
                        similarity_beta=args.similarity_beta,
                        cosine_gamma=args.cosine_gamma,
                        representation=getattr(module, "feature_representation", "vlm_prefix_output"),
                        schedule_from_cosine=exponent_for,
                        steer_steps=args.steer_steps,
                    )
                probe = None
                if args.num_flow_steps is not None:
                    from robot_memory.flow_probe import FlowProbe

                    retrieval_timer = None
                    if method == "last_h":
                        retrieval_timer = lambda: steerer._retrieval_s
                    probe = FlowProbe(
                        runtime, effective_steps, audit=args.audit_flow, retrieval_timer=retrieval_timer,
                    )
                if steerer is not None:
                    steerer.install()
                try:
                    episode = _rollout(
                        runtime,
                        seed,
                        torch_seed,
                        video,
                        expected_fingerprint=str(record["config_fingerprint"]),
                        fingerprint_version=int(record.get("fingerprint_version") or fingerprint_version),
                        task=str(task),
                        flow_probe=probe,
                    )
                    if probe is not None:
                        actions_per_replan = int(runtime["policy"].config.n_action_steps)
                        expected_replans = (episode["n_steps"] + actions_per_replan - 1) // actions_per_replan
                        if len(probe.plans) != expected_replans:
                            raise RuntimeError(
                                f"Observed {len(probe.plans)} replans, expected {expected_replans} for "
                                f"{episode['n_steps']} executed actions",
                            )
                        from robot_memory.flow_steering import require_schedule, steering_strength

                        grid = probe.plans[0]["times"]
                        grid_tensor = torch.tensor(grid, dtype=torch.float32)
                        for index, plan in enumerate(probe.plans):
                            plan["warmup"] = warmup_replans_remaining > 0
                            warmup_replans_remaining -= int(plan["warmup"])
                            if method == "last_h" and exponent_for is not None:
                                retrieval = steerer.retrieval_log[index]
                                plan["retrieval_cosine"] = retrieval["retrieval_cosine"]
                                exponent = retrieval["gamma_exponent"]
                                if not isfinite(plan["retrieval_cosine"]) or not isfinite(exponent):
                                    raise FloatingPointError("Memory retrieval produced non-finite steering data")
                                applied_schedule = require_schedule(f"pow:{exponent:.8f}")
                                plan["steering_schedule"] = applied_schedule
                                plan["prefix_weights"] = (
                                    beta * steering_strength(grid_tensor, applied_schedule)
                                ).clamp(0, 1).tolist()
                            elif method == "base":
                                plan["retrieval_seconds"] = 0.
                                plan["prefix_weights"] = [0.] * effective_steps
                        episode.update(
                            flow_run_id=args.flow_run_id,
                            num_flow_steps=effective_steps,
                            n_replans=len(probe.plans),
                            denoiser_calls=sum(plan["denoiser_calls"] for plan in probe.plans),
                            prefix_calls=sum(plan["prefix_calls"] for plan in probe.plans),
                            extra_backbone_calls=sum(plan["extra_backbone_calls"] for plan in probe.plans),
                            flow_time_grid=grid,
                            flow_plans=probe.plans,
                            environment_reset_seconds=probe.environment_reset_seconds,
                            environment_step_seconds=probe.environment_step_seconds,
                            peak_cuda_allocated_bytes=probe.peak_cuda_allocated_bytes,
                        )
                except (Exception, SystemExit) as error:
                    if probe is not None:
                        _append_sweep_row(out_dir / f"{label}.failures.jsonl", {
                            "episode_id": episode_id, "seed": seed, "flow_run_id": args.flow_run_id,
                            "error_type": type(error).__name__, "error": str(error),
                        })
                    raise
                finally:
                    if steerer is not None:
                        steerer.uninstall()
                if video is not None:
                    keep = (episode["success"] and saved_success < args.example_videos) or (
                        (not episode["success"]) and saved_failure < args.example_videos
                    )
                    if episode["success"]:
                        saved_success += 1
                    else:
                        saved_failure += 1
                    if not keep and video.exists():
                        video.unlink()
                        episode["video_path"] = None
                episode["episode_id"] = episode_id
                episode["noise_seed"] = int(torch_seed)
                episode["config_fingerprint"] = str(record["config_fingerprint"])
                episode["expert_success"] = expert_success
                episode["n_steered_chunks"] = None if steerer is None else steerer.n_chunks
                retrieval = _retrieval_summary(
                    None if steerer is None else getattr(steerer, "retrieval_log", None),
                    query_task=str(task),
                )
                if retrieval is not None:
                    episode["retrieval"] = retrieval
                episodes.append(episode)
                if log_path is not None:
                    if probe is not None:
                        _append_sweep_row(log_path, episode)
                    else:
                        from robot_memory.general_benchmark import append_unique_jsonl

                        append_unique_jsonl(log_path, episode, "episode_id")
                print(f"{label} {episode_id} seed {seed}: success={episode['success']} steps={episode['n_steps']}")
            if log_path is not None:
                from robot_memory.general_benchmark import read_jsonl

                by_id = {str(row["episode_id"]): row for row in read_jsonl(log_path)}
                missing = [episode_id for episode_id in online_ids if episode_id not in by_id]
                if missing:
                    raise SystemExit(f"{label} is still missing {len(missing)} episodes")
                episodes = [by_id[episode_id] for episode_id in online_ids]
            extra = {
                "beta": None if method == "base" or args.cosine_gamma else beta,
                "schedule": "cosine_power" if args.cosine_gamma and method in retrieved_methods else (None if method == "base" else schedule),
                "gamma": "t^(1+max(0, cosine))" if args.cosine_gamma and method in retrieved_methods else None,
                "n_entries": None if bank is None else len(bank["episode_id"]),
                "bank_role": None if method in {"base", "oracle"} else "memory_pool",
                "variant": args.variant,
                "task": str(task),
                "allowed_tasks": args.allowed_tasks,
                "mean_wall_seconds": _mean(
                    [float(episode["wall_seconds"]) for episode in episodes if episode.get("wall_seconds") is not None]
                ),
                "policy": config["policy"],
                "num_flow_steps": effective_steps,
                "steer_steps": None if method == "base" else args.steer_steps,
                "n_action_steps": int(runtime["policy"].config.n_action_steps),
            }
            if args.num_flow_steps is not None:
                extra["flow_run_id"] = args.flow_run_id
                extra["inference_runtime"] = {
                    **inference_runtime,
                    "compressor_parameter_dtypes": (
                        sorted({str(parameter.dtype) for parameter in module.parameters()})
                        if module is not None else []
                    ),
                }
            if method == "closest_action":
                extra.update(
                    {
                        "retrieval_k": 1,
                        "retrieval_mode": "closest_action",
                        "retrieval_temperature": None,
                        "checkpoint_sha256": None,
                        "bank_path": None if bank_path is None else str(bank_path),
                        "privileged_query": "expert_chunk_l2",
                        "torch_seed_equals_env_seed": True,
                    }
                )
                extra.update(_condition_retrieval_stats(episodes))
            elif method in retrieved_methods:
                extra.update(
                    {
                        "retrieval_k": retrieval_k if retrieval_explicit else 1,
                        "retrieval_mode": retrieval_mode if retrieval_explicit else "top1",
                        "retrieval_temperature": retrieval_temperature if retrieval_explicit and retrieval_mode == "softmax" else None,
                        "checkpoint_sha256": checkpoint_sha,
                        "bank_path": None if bank_path is None else str(bank_path),
                        "torch_seed_equals_env_seed": True,
                        "similarity_beta": bool(args.similarity_beta),
                        "cosine_gamma": bool(args.cosine_gamma),
                        "center_embeddings": bool(args.center_embeddings) or getattr(module, "center_mean", None) is not None,
                        "center_mean_source": getattr(module, "center_mean_source", None)
                        or ("bank" if args.center_embeddings else None),
                        "ema_centered": bool(getattr(module, "ema_centered", False)),
                        "ema_momentum": getattr(module, "ema_momentum", None),
                        "correction_checkpoint": None if args.correction_checkpoint is None else str(args.correction_checkpoint),
                        "correction_sha256": getattr(getattr(module, "transform_net", None), "checkpoint_sha256", None),
                    }
                )
                extra.update(_condition_retrieval_stats(episodes))
            payload = _summarize(
                method,
                size,
                episodes,
                extra,
            )
            if args.num_flow_steps is not None:
                temporary = path.with_suffix(".json.tmp")
                temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
                temporary.replace(path)
            else:
                path.write_text(json.dumps(payload, indent=2) + "\n")
            print(f"{label}: {payload['n_success']}/{payload['n_episodes']} = {payload['success_rate']}")
            if retrieval_explicit and args.result_dir is None:
                from robot_memory.paths import reports_dir
                from robot_memory.topk_report import write_topk_report

                write_topk_report(out_dir, reports_dir() / "topk_steering.md")
    finally:
        close_envs(runtime["envs"])
    return 0


def _bank_retriever(
    bank: dict,
    *,
    retrieval_k: int,
    retrieval_mode: str,
    retrieval_temperature: float,
    allowed_tasks,
    center: bool = False,
    center_mean=None,
):
    from robot_memory.retrieved_steering import CosineRetriever

    return CosineRetriever(
        bank["z"],
        bank["action_chunk"],
        episode_ids=list(bank["episode_id"]),
        task_ids=list(bank["task_id"]) if bank.get("task_id") else None,
        timesteps=[int(value) for value in bank["timestep"].tolist()],
        allowed_tasks=allowed_tasks,
        top_k=retrieval_k,
        mode=retrieval_mode,
        temperature=retrieval_temperature,
        center=center,
        center_mean=center_mean,
    )


def _identity_module(device: str):
    """Random retrieval still has to pass features through a module; use a frozen Last-KV.

    The retriever ignores the embedding. A real checkpoint is unnecessary, but
    the steerer pools KV and calls the module, so it must match the SmolVLA width.
    """
    from robot_memory.compressors import LastKVCompressor
    from robot_memory.kv_cache import freeze_module

    module = LastKVCompressor()
    freeze_module(module)
    module.to(device)
    return module


if __name__ == "__main__":
    raise SystemExit(main())
