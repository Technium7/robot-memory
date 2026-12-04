#!/usr/bin/env python3
"""Cross-task prefix, top-K blending, and smoothness evaluation.

The frozen Meta-World SmolVLA, the EMA cross-task compressor, and the shared
50-episode bank are unchanged. Each arm writes a resumable JSONL summary and
a compressed trajectory per episode under ``results/cross_task_smoothness``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.action_blend import BlendedRetriever  # noqa: E402
from robot_memory.adaptive_steering import gamma_schedule, steering_exponent  # noqa: E402
from robot_memory.heldout import DIAGNOSTIC_TASKS  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.memory_bank import load_bank  # noqa: E402
from robot_memory.motion_metrics import episode_smoothness, summarize_retrieval  # noqa: E402
from robot_memory.motion_trace import executed_xyz, observed_ee_positions, stack_snapshots  # noqa: E402
from robot_memory.online_oracle import LiveOracleSteerer  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.policy_runtime import action_norm_signature, load_runtime  # noqa: E402
from robot_memory.retrieved_steering import RetrievedActionSteerer  # noqa: E402
from robot_memory.smoothness_protocol import ARMS, FIRST_WAVE, execution_coordinates  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from eval_kv_steering import _load_encoder, _rollout  # noqa: E402


def _silence_rollout_progress() -> None:
    """The LeRobot rollout bar forces itself on outside SLURM and hides the episode log."""
    import lerobot.scripts.lerobot_eval as lerobot_eval
    from tqdm import trange

    def quiet(*args, **kwargs):
        kwargs["disable"] = True
        return trange(*args, **kwargs)

    lerobot_eval.trange = quiet


def main() -> int:
    _silence_rollout_progress()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "general_task_benchmark.yaml")
    parser.add_argument("--tasks", nargs="*", default=list(DIAGNOSTIC_TASKS))
    parser.add_argument("--arms", nargs="+", default=list(FIRST_WAVE))
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    apply_default_env()
    import torch
    import yaml

    unknown = [arm for arm in args.arms if arm not in ARMS]
    if unknown:
        raise SystemExit(f"unknown arms {unknown}; known arms are {sorted(ARMS)}")
    config = yaml.safe_load(args.config.read_text())
    manifest_path = results_dir() / "general_task_benchmark" / "steering_manifest.json"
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
    output = args.output or (results_dir() / "cross_task_smoothness")
    output.mkdir(parents=True, exist_ok=True)
    (output / "arms.json").write_text(json.dumps({arm: ARMS[arm] for arm in args.arms}, indent=2) + "\n")
    needs_encoder = any(ARMS[arm]["retrieval"] not in {"none", "oracle"} for arm in args.arms)
    for task in args.tasks:
        if task not in rates:
            raise SystemExit(f"steering manifest has no base rate for {task}")
        dataset = dataset_dir_for(task)
        manifest = load_manifest(dataset / "manifest.json")
        online_ids = list(manifest["roles"]["online_eval"])[: int(args.limit)]
        runtime = load_runtime(task, config["policy"], args.device)
        policy = runtime["policy"]
        if int(policy.config.chunk_size) != 50:
            raise SystemExit(f"expected a 50-step chunk, got {policy.config.chunk_size}")
        if int(policy.model.config.num_steps) != 10:
            raise SystemExit(f"expected 10 flow-matching steps, got {policy.model.config.num_steps}")
        module = None
        if needs_encoder:
            module = _load_encoder(
                results_dir() / "general_task_benchmark" / "compressor_ema_cross_task",
                "last_h",
                args.device,
                checkpoint_path=checkpoint,
            )
        action_stats = action_norm_signature(runtime["normalizer"])
        mean = torch.tensor(action_stats["mean"][:4], dtype=torch.float32)
        std = torch.tensor(action_stats["std"][:4], dtype=torch.float32)
        allowed = sorted({str(value) for value in bank["task_id"] if str(value) != task})
        try:
            for arm_name in args.arms:
                _run_arm(
                    arm_name,
                    task,
                    online_ids,
                    manifest,
                    runtime,
                    bank,
                    module,
                    rates[task],
                mean,
                std,
                allowed,
                output / arm_name / task,
            )
        finally:
            runtime["env"].close()
    return 0


def _run_arm(arm_name, task, online_ids, manifest, runtime, bank, module, rate, mean, std, allowed, directory: Path) -> None:
    import torch

    arm = ARMS[arm_name]
    directory.mkdir(parents=True, exist_ok=True)
    summary_path = directory / "episodes.jsonl"
    done = _done(summary_path)
    policy = runtime["policy"]
    policy.config.n_action_steps = int(arm["replan"])
    action_dim = int(policy.model.config.max_action_dim)
    for index, episode_id in enumerate(online_ids):
        if episode_id in done:
            continue
        record = manifest["episodes"][episode_id]
        seed = int(record["seed"])
        steerer = None
        tap = None
        if arm["retrieval"] == "none":
            tap = _UnsteeredTap(policy)
            tap.install()
        elif arm["retrieval"] == "oracle":
            steerer = LiveOracleSteerer(
                policy,
                runtime["env"],
                bank["action_chunk"],
                list(bank["task_id"]),
                task,
                runtime["normalizer"],
                beta=1.0,
                schedule=gamma_schedule(rate),
                steer_steps=int(arm["prefix"]),
                action_mean=mean,
                action_std=std,
                mask_type=arm["mask"],
                intervention_every=int(arm["every"]),
                record_plans=True,
            )
            steerer.install()
        else:
            if module is None:
                raise RuntimeError("cross-task retrieval requires the EMA compressor")
            retriever = BlendedRetriever(
                bank["z"],
                bank["action_chunk"],
                episode_ids=list(bank["episode_id"]),
                task_ids=list(bank["task_id"]),
                timesteps=[int(value) for value in bank["timestep"].tolist()],
                allowed_tasks=allowed,
                center_mean=module.center_mean,
                top_k=int(arm["top_k"]),
                mode=arm["retrieval"],
                temperature=float(arm["temperature"]),
                prefix_steps=int(arm["prefix"]),
                gripper_mode=arm["gripper"],
                consensus_threshold=float(arm["consensus"]),
                one_per_episode=bool(arm["one_per_episode"]),
                action_mean=mean,
                action_std=std,
            )
            schedule = gamma_schedule(rate)

            def exponent_for(cosine: float, success_rate: float = rate) -> float:
                if arm["exponent"] == "base":
                    return steering_exponent(success_rate)
                return steering_exponent(success_rate, cosine)

            steerer = RetrievedActionSteerer(
                policy,
                module,
                "last_h",
                retriever,
                beta=1.0,
                schedule=schedule,
                schedule_from_cosine=None if arm["exponent"] == "none" else exponent_for,
                steer_steps=int(arm["prefix"]),
                representation=getattr(module, "feature_representation", "vlm_prefix_output"),
                dim_mask=_dimension_mask(arm, action_dim, torch),
                mask_type=arm["mask"],
                intervention_every=int(arm["every"]),
                record_plans=True,
                intent_consensus=bool(arm["intent"]),
                diagnostic_unsteered=index == 0,
                action_mean=mean,
                action_std=std,
            )
            steerer.install()
        trace: list = []
        try:
            episode = _rollout(
                runtime,
                seed,
                seed,
                None,
                expected_fingerprint=str(record["config_fingerprint"]),
                fingerprint_version=int(record.get("fingerprint_version") or manifest.get("fingerprint_version", 2)),
                task=task,
                motion_trace=trace,
            )
        finally:
            plans = list(tap.plan_log if tap is not None else steerer.plan_log)
            if tap is not None:
                tap.uninstall()
            if steerer is not None:
                steerer.uninstall()
        _store_episode(
            directory,
            summary_path,
            arm_name,
            arm,
            task,
            episode_id,
            seed,
            episode,
            trace,
            plans,
            mean.numpy(),
            std.numpy(),
            rate,
        )
        print(
            f"{arm_name} {task} {episode_id} success={episode['success']} steps={episode['n_steps']}",
            flush=True,
        )


def _dimension_mask(arm: dict, action_dim: int, torch):
    if arm["gripper"] == "both":
        return None
    mask = torch.zeros(action_dim)
    mask[:3] = 1
    if arm["gripper"] == "top1_gripper":
        mask[3] = 1
    elif arm["gripper"] != "xyz":
        raise ValueError(f"unknown gripper mode {arm['gripper']}")
    return mask


class _UnsteeredTap:
    """Record unsteered chunks without changing the sampler."""

    def __init__(self, policy) -> None:
        self.policy = policy
        self.plan_log: list[dict] = []
        self._original_sample = None
        self._original_reset = None

    def install(self) -> None:
        import torch

        model = self.policy.model
        self._original_sample = model.sample_actions
        self._original_reset = self.policy.reset

        def sample(*args, **kwargs):
            started = time.perf_counter()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            actions = self._original_sample(*args, **kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.plan_log.append(
                {
                    "replan_index": len(self.plan_log),
                    "actions": actions.detach().float().cpu(),
                    "memory_active": False,
                    "steer_steps": 0,
                    "full_chunk": False,
                    "retrieval_s": 0.0,
                    "planning_s": time.perf_counter() - started,
                    "prior": None,
                    "candidate_prefix": None,
                    "diagnostics": None,
                    "unsteered": None,
                    "mask_type": "none",
                    "mask_weight_sum": 0.0,
                }
            )
            return actions

        def reset():
            self._original_reset()
            self.plan_log.clear()

        model.sample_actions = sample
        self.policy.reset = reset

    def uninstall(self) -> None:
        self.policy.model.sample_actions = self._original_sample
        self.policy.reset = self._original_reset


def _store_episode(
    directory,
    summary_path,
    arm_name,
    arm,
    task,
    episode_id,
    seed,
    episode,
    trace,
    plans,
    mean,
    std,
    rate,
    extra: dict | None = None,
) -> None:
    keep = int(episode["n_steps"])
    if not trace or "control_dt_s" not in trace[0]:
        raise RuntimeError(f"{episode_id} has no simulator timing")
    timing = {
        "control_dt_s": float(trace[0]["control_dt_s"]),
        "sim_timestep_s": float(trace[0]["sim_timestep_s"]),
        "frame_skip": int(trace[0]["frame_skip"]),
    }
    if len(trace) < keep + 1:
        raise RuntimeError(f"{episode_id} recorded {len(trace)} motion snapshots for {keep} actions")
    stacked = stack_snapshots(trace[: keep + 1])
    env_action = np.asarray(episode["action"], dtype=np.float32)[:keep]
    if env_action.shape[0] != keep:
        raise RuntimeError(f"{episode_id} action length {env_action.shape[0]} != {keep}")
    if env_action.shape[-1] < 4:
        raise RuntimeError(f"{episode_id} action dim {env_action.shape[-1]} has no gripper")
    memory_flags = [bool(plan["memory_active"]) for plan in plans]
    replan, action_index, active, steered = execution_coordinates(keep, int(arm["replan"]), int(arm["prefix"]), memory_flags)
    positions, terminal_reset = observed_ee_positions(
        stacked["ee_before"], stacked["ee_after"], stacked["time_before"], stacked["time_after"]
    )
    smoothness = episode_smoothness(
        executed_xyz(env_action),
        env_action[:, 3],
        steered,
        positions,
        n_action_steps=int(arm["replan"]),
        control_dt=float(timing["control_dt_s"]),
    )
    retrieval = summarize_retrieval(plans, int(arm["replan"]))
    normalized = (env_action[:, :4] - mean.reshape(1, 4)) / std.reshape(1, 4)
    time_delta = stacked["time_after"] - stacked["time_before"]
    time_delta = time_delta[time_delta >= -1e-8]
    replans = [_replan_row(plan, rate, arm) for plan in plans]
    payload = {
        "episode_id": episode_id,
        "task": task,
        "arm": arm_name,
        "seed": seed,
        "flow_seed": seed,
        "method": arm["retrieval"],
        "success": bool(episode["success"]),
        "n_steps": keep,
        "wall_seconds": float(episode["wall_seconds"]),
        "sum_reward": float(episode["sum_reward"]),
        "replan": int(arm["replan"]),
        "prefix": int(arm["prefix"]),
        "intervention_every": int(arm["every"]),
        "duty_cycle": float(arm["duty_cycle"]),
        "protocol": "memory-held-out",
        "control_dt_s": float(timing["control_dt_s"]),
        "sim_timestep_s": float(timing["sim_timestep_s"]),
        "frame_skip": int(timing["frame_skip"]),
        "time_delta_median_s": float(np.median(time_delta)) if time_delta.size else None,
        "terminal_reset_excluded": bool(terminal_reset),
        "base_success_rate": float(rate),
        "memory_scale": float(arm.get("memory_scale", 1.0)),
        "candidate_m": arm.get("candidate_m"),
        "rerank_horizon": None if arm.get("rerank_horizon") is None else int(arm["rerank_horizon"]),
        "fixed_exponent": None if arm.get("fixed_exponent") is None else float(arm["fixed_exponent"]),
        "smoothness": smoothness,
        "retrieval": retrieval,
        "replans": replans,
    }
    if extra:
        payload.update(extra)
    trajectory = directory / "trajectories" / f"{episode_id}.npz"
    trajectory.parent.mkdir(parents=True, exist_ok=True)
    _write_trajectory(
        trajectory,
        env_action[:, :4],
        normalized.astype(np.float32),
        stacked,
        replan,
        action_index,
        active,
        steered,
        np.asarray(episode["success_trace"], dtype=bool)[:keep],
        np.asarray(episode["done_trace"], dtype=bool)[:keep],
        plans,
        timing,
    )
    _append(summary_path, payload)


def _replan_row(plan: dict, rate: float, arm: dict) -> dict:
    diagnostics = plan.get("diagnostics") or {}
    exponent = diagnostics.get("gamma_exponent")
    if exponent is None and arm["exponent"] == "base":
        exponent = steering_exponent(rate)
    pairwise = diagnostics.get("pairwise") or {}
    return {
        "replan_index": int(plan["replan_index"]),
        "memory_active": bool(plan["memory_active"]),
        "steer_steps": int(plan["steer_steps"]),
        "retrieval_s": float(plan["retrieval_s"]),
        "planning_s": float(plan["planning_s"]),
        "vlm_s": _jsonify(plan.get("vlm_s")),
        "compressor_s": _jsonify(plan.get("compressor_s")),
        "flow_s": _jsonify(plan.get("flow_s")),
        "selected_source_task": diagnostics.get("selected_source_task"),
        "selected_episode_id": diagnostics.get("selected_episode_id"),
        "selected_timestep": _jsonify(diagnostics.get("selected_timestep")),
        "selected_cosine": _jsonify(diagnostics.get("selected_cosine")),
        "selected_direction": _jsonify(diagnostics.get("selected_direction")),
        "selected_direction_valid": diagnostics.get("selected_direction_valid"),
        "selected_magnitude": _jsonify(diagnostics.get("selected_magnitude")),
        "selected_gripper": _jsonify(diagnostics.get("selected_gripper")),
        "selected_displacement": _jsonify(diagnostics.get("selected_displacement")),
        "mask_weight_sum": plan.get("mask_weight_sum"),
        "indices": diagnostics.get("indices"),
        "source_tasks": diagnostics.get("source_tasks"),
        "episode_ids": diagnostics.get("episode_ids"),
        "timesteps": diagnostics.get("timesteps"),
        "scores": _jsonify(diagnostics.get("scores")),
        "weights": _jsonify(diagnostics.get("weights")),
        "keep": diagnostics.get("keep"),
        "cosines": _jsonify(diagnostics.get("cosines")),
        "rejected_fraction": _jsonify(diagnostics.get("rejected_fraction")),
        "variance_xyz": _jsonify(diagnostics.get("variance_xyz")),
        "variance_gripper": _jsonify(diagnostics.get("variance_gripper")),
        "effective_n": _jsonify(diagnostics.get("effective_n")),
        "top1_cosine": _jsonify(diagnostics.get("top1_cosine")),
        "gamma_exponent": _jsonify(exponent),
        "n_distinct_episodes": diagnostics.get("n_distinct_episodes"),
        "n_distinct_tasks": diagnostics.get("n_distinct_tasks"),
        "mean_temporal_separation": _jsonify(diagnostics.get("mean_temporal_separation")),
        "pairwise_min_direction": _jsonify(pairwise.get("min_direction_cosine")),
        "subwindow_opposing_fraction": _jsonify(diagnostics.get("subwindow_opposing_fraction")),
        "intent_kept": diagnostics.get("intent_kept"),
        "dtw": _jsonify(diagnostics.get("dtw")),
        "fallback_top1": diagnostics.get("fallback_top1"),
        "candidate_m": _jsonify(diagnostics.get("candidate_m")),
        "selected_rank": _jsonify(diagnostics.get("selected_rank")),
        "selected_prefix_rank": _jsonify(diagnostics.get("selected_prefix_rank")),
        "shortlist_size": _jsonify(diagnostics.get("shortlist_size")),
        "shortlist_size_uncapped": _jsonify(diagnostics.get("shortlist_size_uncapped")),
        "n_eligible": _jsonify(diagnostics.get("n_eligible")),
        "shortlist_fraction": _jsonify(diagnostics.get("shortlist_fraction")),
        "cosine_gap": _jsonify(diagnostics.get("cosine_gap")),
        "disagreement": _jsonify(diagnostics.get("disagreement")),
        "similarity_delta": _jsonify(diagnostics.get("similarity_delta")),
        "dtw_top1": _jsonify(diagnostics.get("dtw_top1")),
        "abstain": diagnostics.get("abstain"),
        "memory_scale": _jsonify(diagnostics.get("memory_scale")),
        "signal": diagnostics.get("signal"),
        "expert_complete": diagnostics.get("expert_complete"),
        "selected_source": diagnostics.get("selected_source"),
        "action_mode": diagnostics.get("action_mode"),
        "selector": diagnostics.get("mode"),
        "unique_candidates": _jsonify(diagnostics.get("unique")),
        "candidate_overlap": _jsonify(diagnostics.get("overlap")),
        "horizons": _jsonify(diagnostics.get("horizons")),
        "full_denoise": _jsonify(diagnostics.get("full_denoise")),
        "noise_variance": _jsonify(diagnostics.get("noise_variance")),
        "rerank_scores": _jsonify(diagnostics.get("rerank_scores")),
    }


def _write_trajectory(path, env_action, normalized, stacked, replan, action_index, active, steered, success, done, plans, timing) -> None:
    generated = []
    priors = []
    executed = []
    memory = []
    steer = []
    retrieval_s = []
    planning_s = []
    for plan in plans:
        actions = np.asarray(plan["actions"], dtype=np.float32)
        if actions.ndim == 3:
            actions = actions[0]
        generated.append(actions)
        prior = plan.get("prior")
        if prior is None:
            priors.append(np.zeros_like(actions))
        else:
            prior = np.asarray(prior, dtype=np.float32)
            if prior.ndim == 3:
                prior = prior[0]
            fitted = np.zeros_like(actions)
            width = min(fitted.shape[0], prior.shape[0])
            fitted[:width, : min(fitted.shape[1], prior.shape[1])] = prior[:width, : fitted.shape[1]]
            priors.append(fitted)
        memory.append(bool(plan["memory_active"]))
        steer.append(int(plan["steer_steps"]))
        retrieval_s.append(float(plan["retrieval_s"]))
        planning_s.append(float(plan["planning_s"]))
    n_action = int(replan.max()) + 1 if replan.size else 0
    if generated and n_action != len(generated):
        raise RuntimeError(f"executed steps need {n_action} replans, recorded {len(generated)}")
    counts = np.bincount(replan, minlength=len(generated)).astype(np.int32) if generated else np.zeros(0, np.int32)
    candidate_prefix = _padded_prefixes(plans)
    unsteered = _stacked_optional(plans, "unsteered")
    np.savez_compressed(
        path,
        action_env=env_action.astype(np.float32),
        action_norm=normalized.astype(np.float32),
        ee_before=stacked["ee_before"].astype(np.float32),
        ee_after=stacked["ee_after"].astype(np.float32),
        hand_before=stacked["hand_before"].astype(np.float32),
        gripper_before=stacked["gripper_before"].astype(np.float32),
        gripper_after=stacked["gripper_after"].astype(np.float32),
        object_before=stacked["object_before"].astype(np.float32),
        object_after=stacked["object_after"].astype(np.float32),
        time_before=stacked["time_before"].astype(np.float64),
        time_after=stacked["time_after"].astype(np.float64),
        replan_index=replan,
        action_index=action_index,
        memory_active=active,
        directly_steered=steered,
        success=success.astype(bool),
        done=done.astype(bool),
        generated=np.stack(generated).astype(np.float32) if generated else np.zeros((0, 0, 0), np.float32),
        prior=np.stack(priors).astype(np.float32) if priors else np.zeros((0, 0, 0), np.float32),
        generated_memory_active=np.asarray(memory, dtype=bool),
        generated_steer_steps=np.asarray(steer, dtype=np.int32),
        generated_executed=counts,
        retrieval_s=np.asarray(retrieval_s, dtype=np.float64),
        planning_s=np.asarray(planning_s, dtype=np.float64),
        candidate_prefix=candidate_prefix,
        unsteered=unsteered,
        control_dt_s=np.float64(timing["control_dt_s"]),
    )


def _padded_prefixes(plans: list[dict]) -> np.ndarray:
    arrays = []
    for plan in plans:
        prefix = plan.get("candidate_prefix")
        arrays.append(None if prefix is None else np.asarray(prefix, dtype=np.float32))
    present = [array for array in arrays if array is not None]
    if not present:
        return np.zeros((len(plans), 0, 0, 4), dtype=np.float32)
    neighbors = max(array.shape[0] for array in present)
    width = max(array.shape[1] for array in present)
    packed = np.zeros((len(plans), neighbors, width, 4), dtype=np.float32)
    for index, array in enumerate(arrays):
        if array is None:
            continue
        packed[index, : array.shape[0], : array.shape[1], : array.shape[2]] = array
    return packed


def _stacked_optional(plans: list[dict], key: str) -> np.ndarray:
    rows = []
    for plan in plans:
        value = plan.get(key)
        if value is None:
            rows.append(None)
            continue
        array = np.asarray(value, dtype=np.float32)
        if array.ndim == 3:
            array = array[0]
        rows.append(array)
    present = [row for row in rows if row is not None]
    if not present:
        return np.zeros((len(plans), 0, 0), dtype=np.float32)
    packed = np.zeros((len(plans),) + present[0].shape, dtype=np.float32)
    for index, row in enumerate(rows):
        if row is not None:
            packed[index] = row
    return packed


def _jsonify(value):
    if value is None:
        return None
    if isinstance(value, dict):
        return {str(key): _jsonify(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if not math.isfinite(number):
            return None
        return number
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    raise TypeError(f"cannot store {type(value).__name__} in the episode summary")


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


if __name__ == "__main__":
    raise SystemExit(main())
