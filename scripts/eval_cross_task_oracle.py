#!/usr/bin/env python3
"""Closed-loop oracle and cross-task steering on the diagnostic tasks.

The evaluated task is removed from the bank. Oracle retrieval rolls the
scripted expert from the current simulator state, restores that state, and
steers the frozen VLA toward the retrieved memory. The expert trajectory is
not executed in the oracle conditions.

Results are appended to JSONL files and can be resumed. They are written
under ``results/cross_task_residual`` and do not replace published rollouts.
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

from robot_memory.adaptive_steering import gamma_schedule, steering_exponent  # noqa: E402
from robot_memory.heldout import DIAGNOSTIC_TASKS  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.memory_bank import load_bank  # noqa: E402
from robot_memory.online_oracle import ActionDistanceSteerer, LiveOracleSteerer  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.policy_runtime import action_norm_signature, load_runtime  # noqa: E402
from robot_memory.residual_memory import make_residual_prior_builder  # noqa: E402
from robot_memory.retrieved_steering import CosineRetriever, RetrievedActionSteerer  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from eval_kv_steering import _load_encoder, _rollout  # noqa: E402


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(row) + "\n")


def _done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    found = set()
    for line in path.read_text().splitlines():
        if line.strip():
            found.add(str(json.loads(line)["episode_id"]))
    return found


def _tag(steer_steps: int | None, n_action_steps: int) -> str:
    steer = "full" if steer_steps is None else f"k{int(steer_steps)}"
    return f"{steer}_replan{int(n_action_steps)}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "general_task_benchmark.yaml")
    parser.add_argument("--tasks", nargs="*", default=list(DIAGNOSTIC_TASKS))
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--methods", nargs="+", default=["base", "cross_task", "oracle_cross", "oracle_same", "expert"])
    parser.add_argument("--steer-steps", type=int, default=None)
    parser.add_argument("--n-action-steps", type=int, default=50)
    parser.add_argument("--residual-bank", type=Path, default=None)
    parser.add_argument("--residual-weight", type=float, default=0.5)
    parser.add_argument("--residual-parts", choices=["xyz", "gripper", "both"], default="both")
    parser.add_argument("--residual-steps", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--success-rate-manifest", type=Path, default=None)
    args = parser.parse_args()
    apply_default_env()
    import yaml

    config = yaml.safe_load(args.config.read_text())
    manifest_path = args.success_rate_manifest or (
        results_dir() / "general_task_benchmark" / "steering_manifest.json"
    )
    rates = {row["task"]: float(row["p_calibration"]) for row in json.loads(manifest_path.read_text())["tasks"]}
    bank_path = results_dir() / "general_task_benchmark" / "compressor_ema_cross_task" / "banks" / "shared_m50.npz"
    checkpoint = (
        results_dir()
        / "general_task_benchmark"
        / "compressor_ema_cross_task"
        / "checkpoints"
        / "general_last_h_ema_cross_task.pt"
    )
    bank = load_bank(bank_path)
    tag = _tag(args.steer_steps, args.n_action_steps)
    root = results_dir() / "cross_task_residual" / "online" / tag
    for task in args.tasks:
        if task not in rates:
            raise SystemExit(f"steering manifest has no base rate for {task}")
        dataset = dataset_dir_for(task)
        manifest = load_manifest(dataset / "manifest.json")
        online_ids = list(manifest["roles"]["online_eval"])[: int(args.limit)]
        task_dir = root / task
        if "expert" in args.methods:
            from robot_memory.expert_demo import record_expert_demo

            path = task_dir / "expert.jsonl"
            done = _done(path)
            for episode_id in online_ids:
                if episode_id in done:
                    continue
                seed = int(manifest["episodes"][episode_id]["seed"])
                started = time.perf_counter()
                demo = record_expert_demo(task, seed)
                _append(
                    path,
                    {
                        "episode_id": episode_id,
                        "seed": seed,
                        "method": "expert",
                        "success": bool(demo["success"]),
                        "n_steps": int(demo["n_steps"]),
                        "wall_seconds": time.perf_counter() - started,
                        "task": task,
                    },
                )
                print(f"expert {episode_id} success={demo['success']}", flush=True)
        policy_methods = [method for method in args.methods if method != "expert"]
        if not policy_methods:
            continue
        runtime = load_runtime(task, config["policy"], args.device)
        runtime["policy"].config.n_action_steps = int(args.n_action_steps)
        runtime["policy"].reset()
        module = None
        if any(method in {"cross_task", "residual_cross"} for method in policy_methods):
            module = _load_encoder(
                results_dir() / "general_task_benchmark" / "compressor_ema_cross_task",
                "last_h",
                args.device,
                checkpoint_path=checkpoint,
            )
        allowed = sorted({str(value) for value in bank["task_id"] if str(value) != task})
        for method in policy_methods:
            path = task_dir / f"{method}.jsonl"
            done = _done(path)
            for episode_id in online_ids:
                if episode_id in done:
                    continue
                record = manifest["episodes"][episode_id]
                seed = int(record["seed"])
                steerer = None
                torch = torch_module()
                action_stats = action_norm_signature(runtime["normalizer"])
                action_mean = torch.tensor(action_stats["mean"][:4], dtype=torch.float32)
                action_std = torch.tensor(action_stats["std"][:4], dtype=torch.float32)
                action_dim = int(runtime["policy"].model.config.max_action_dim)
                align_mode = None
                dim_mask = None
                if method.startswith("oracle_align_"):
                    align_mode = method.removeprefix("oracle_align_")
                elif method == "oracle_xyz":
                    dim_mask = torch.zeros(action_dim)
                    dim_mask[:3] = 1
                elif method == "oracle_gripper":
                    dim_mask = torch.zeros(action_dim)
                    dim_mask[3] = 1
                if method in {"cross_task", "residual_cross"}:
                    retriever = CosineRetriever(
                        bank["z"],
                        bank["action_chunk"],
                        episode_ids=list(bank["episode_id"]),
                        task_ids=list(bank["task_id"]),
                        timesteps=[int(value) for value in bank["timestep"].tolist()],
                        allowed_tasks=allowed,
                        center_mean=module.center_mean,
                    )
                    schedule = gamma_schedule(rates[task])

                    def exponent_for(cosine: float, success_rate: float = rates[task]) -> float:
                        return steering_exponent(success_rate, cosine)

                    steerer = RetrievedActionSteerer(
                        runtime["policy"],
                        module,
                        "last_h",
                        retriever,
                        beta=1.0,
                        schedule=schedule,
                        schedule_from_cosine=exponent_for,
                        steer_steps=args.steer_steps,
                        representation=getattr(module, "feature_representation", "vlm_prefix_output"),
                    )
                    if method == "residual_cross":
                        steerer.prior_builder = make_residual_prior_builder(
                            _residual_deltas(args.residual_bank),
                            steerer.retrieval_log,
                            weight=float(args.residual_weight),
                            parts=args.residual_parts,
                            steps=args.residual_steps or args.steer_steps,
                            mean=action_mean,
                            std=action_std,
                        )
                elif method in {"oracle_cross", "oracle_same"} or align_mode is not None or dim_mask is not None:
                    steerer = LiveOracleSteerer(
                        runtime["policy"],
                        runtime["env"],
                        bank["action_chunk"],
                        list(bank["task_id"]),
                        task,
                        runtime["normalizer"],
                        beta=1.0,
                        schedule=gamma_schedule(rates[task]),
                        steer_steps=args.steer_steps,
                        same_task=method == "oracle_same",
                        align_mode=align_mode or "none",
                        action_mean=action_mean,
                        action_std=action_std,
                        dim_mask=dim_mask,
                    )
                elif method.startswith("action_conditioned_"):
                    mode = method.removeprefix("action_conditioned_")
                    fuse, fused_bank = _load_fused(mode, args.device)
                    allowed_fused = sorted({str(value) for value in fused_bank["task_id"] if str(value) != task})
                    retriever = CosineRetriever(
                        fused_bank["z"],
                        fused_bank["action_chunk"],
                        episode_ids=list(fused_bank["episode_id"]),
                        task_ids=list(fused_bank["task_id"]),
                        timesteps=[int(value) for value in fused_bank["timestep"].tolist()],
                        allowed_tasks=allowed_fused,
                    )
                    schedule = gamma_schedule(rates[task])

                    def exponent_for(cosine: float, success_rate: float = rates[task]) -> float:
                        return steering_exponent(success_rate, cosine)

                    steerer = RetrievedActionSteerer(
                        runtime["policy"],
                        fuse,
                        "last_h",
                        retriever,
                        beta=1.0,
                        schedule=schedule,
                        schedule_from_cosine=exponent_for,
                        steer_steps=args.steer_steps,
                        action_fuse=fuse,
                    )
                elif method == "action_distance":
                    steerer = ActionDistanceSteerer(
                        runtime["policy"],
                        bank["action_chunk"],
                        list(bank["task_id"]),
                        task,
                        beta=1.0,
                        schedule=gamma_schedule(rates[task]),
                        steer_steps=args.steer_steps,
                    )
                elif method != "base":
                    raise SystemExit(f"unknown method {method}")
                if steerer is not None:
                    steerer.install()
                try:
                    if torch_cuda():
                        torch_module().cuda.reset_peak_memory_stats()
                    episode = _rollout(
                        runtime,
                        seed,
                        seed,
                        None,
                        expected_fingerprint=str(record["config_fingerprint"]),
                        fingerprint_version=int(record.get("fingerprint_version") or manifest.get("fingerprint_version", 2)),
                        task=task,
                    )
                finally:
                    if steerer is not None:
                        steerer.uninstall()
                episode["episode_id"] = episode_id
                episode["method"] = method
                episode["task"] = task
                episode["steer_steps"] = args.steer_steps
                episode["n_action_steps"] = int(args.n_action_steps)
                episode["protocol"] = "memory-held-out"
                log = None if steerer is None else getattr(steerer, "retrieval_log", None)
                if log:
                    sources = [row.get("source_tasks", [None])[0] for row in log]
                    episode["source_tasks"] = sources
                    distances = [row.get("dtw") for row in log if row.get("dtw") is not None]
                    episode["mean_oracle_dtw"] = None if not distances else float(sum(distances) / len(distances))
                    episode["n_steered_chunks"] = len(log)
                    complete = [row.get("expert_complete") for row in log if row.get("expert_complete") is not None]
                    if complete:
                        episode["expert_complete_fraction"] = float(sum(bool(flag) for flag in complete) / len(complete))
                    _mean_log_field(episode, log, "align_scale")
                    _mean_log_field(episode, log, "align_angle_deg")
                    _mean_log_field(episode, log, "align_clip_fraction")
                    rejected = [row.get("align_rejected") for row in log if row.get("align_rejected") is not None]
                    if rejected:
                        episode["align_rejected_fraction"] = float(sum(bool(flag) for flag in rejected) / len(rejected))
                    _mean_log_field(episode, log, "residual_correction_norm")
                    _mean_log_field(episode, log, "residual_clip_fraction")
                    _mean_log_field(episode, log, "residual_shortened_fraction")
                    _mean_log_field(episode, log, "residual_parallel_norm")
                    _mean_log_field(episode, log, "residual_perpendicular_norm")
                if torch_cuda():
                    episode["peak_gpu_bytes"] = int(torch_module().cuda.max_memory_allocated())
                _append(path, episode)
                print(
                    f"{method} {episode_id} success={episode['success']} steps={episode['n_steps']}",
                    flush=True,
                )
        runtime["env"].close()
    return 0


def _mean_log_field(episode: dict, log: list, key: str) -> None:
    values = [float(row[key]) for row in log if row.get(key) is not None]
    if values:
        episode[f"mean_{key}"] = float(sum(values) / len(values))


def _load_fused(mode: str, device: str):
    """Load one action-conditioned checkpoint and the bank it embedded."""
    import torch

    from robot_memory.action_conditioned import MODES, ActionConditionedCompressor

    if mode not in MODES:
        raise SystemExit(f"action-conditioned mode must be one of {MODES}, got {mode}")
    cache = getattr(_load_fused, "cache", {})
    if mode in cache:
        return cache[mode]
    root = results_dir() / "cross_task_residual" / "action_conditioned" / mode
    checkpoint_path = root / "checkpoint.pt"
    bank_path = root / "bank.npz"
    if not checkpoint_path.exists() or not bank_path.exists():
        raise SystemExit(f"missing action-conditioned {mode} checkpoint or bank under {root}")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("mode") != mode:
        raise SystemExit(f"{checkpoint_path} mode is {payload.get('mode')}, expected {mode}")
    module = ActionConditionedCompressor(
        mode=mode,
        scene_dim=int(payload.get("scene_dim", 960)),
        action_steps=int(payload.get("action_steps", 16)),
        action_dim=int(payload.get("action_dim", 4)),
        embed_dim=int(payload.get("embed_dim", 64)),
    )
    module.load_state_dict(payload["state_dict"])
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    module.to(device)
    bank = load_bank(bank_path)
    cache[mode] = (module, bank)
    _load_fused.cache = cache
    return module, bank


def _residual_deltas(path: Path | None):
    import numpy as np

    if path is None:
        raise SystemExit("residual_cross requires --residual-bank")
    if not path.exists():
        raise SystemExit(f"residual bank does not exist: {path}")
    cached = getattr(_residual_deltas, "cache", None)
    if cached is not None and cached[0] == str(path):
        return cached[1]
    data = np.load(path)
    deltas = torch_module().from_numpy(data["delta"].astype("float32"))
    _residual_deltas.cache = (str(path), deltas)
    return deltas


def torch_module():
    import torch

    return torch


def torch_cuda() -> bool:
    torch = torch_module()
    return bool(torch.cuda.is_available())


if __name__ == "__main__":
    raise SystemExit(main())
