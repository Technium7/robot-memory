#!/usr/bin/env python3
"""Unsteered and steered frozen-VLA queries with live five-step expert labels.

Diagnostic tasks are not collected. The memory bank is not modified. A labeled
rollout and an unlabeled rollout of the same seed must match, because the
expert chunk is restored before the policy action is executed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.heldout import DIAGNOSTIC_TASKS  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.policy_runtime import action_norm_signature, load_runtime  # noqa: E402
from robot_memory.rollout_state import (  # noqa: E402
    INTENTION_STEPS,
    LABEL_STEPS,
    QUERIES_PER_TASK,
    VAL_WINDOWS,
    append_jsonl,
    atomic_npz,
    bank_selector_indices,
    capture_intention,
    demo_windows,
    done_ids,
    intention_arrays,
    normalize_match,
    phase_name,
    rollout_plan,
    snapshot_rng,
    source_tasks,
    restore_rng,
)
from robot_memory.tasks import dataset_dir_for, fingerprint_version_for  # noqa: E402
from eval_intent_retrieval import _calibration, _make_steerer, _silence_rollout_progress  # noqa: E402
from eval_kv_steering import _load_encoder, _rollout  # noqa: E402


def _output() -> Path:
    return results_dir() / "rollout_state_retrieval"


def _config(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text())


def _expert(task: str):
    from lerobot.envs.metaworld import TASK_POLICY_MAPPING

    return TASK_POLICY_MAPPING[task]()


def _summary(task: str, plan: dict, episode: dict, payload: dict, mode: str) -> dict:
    confidence = [str(value) for value in payload["confidence"].tolist()]
    return {
        "episode_id": plan["episode_id"],
        "task": task,
        "seed": int(plan["seed"]),
        "split": plan["split"],
        "mode": mode,
        "success": bool(episode["success"]),
        "n_steps": int(episode["n_steps"]),
        "n_replans": int(payload["one_shot"].shape[0]),
        "n_high": int(confidence.count("high")),
        "n_low": int(confidence.count("low")),
        "n_invalid": int(confidence.count("invalid")),
        "n_saturated": int(np.asarray(payload["saturated"]).sum()),
        "mean_magnitude": float(np.nanmean(payload["magnitude"])),
        "mean_progress_m": float(payload["progress_m"][payload["progress_m"] >= 0].mean()) if np.any(payload["progress_m"] >= 0) else None,
        "recover_success": int(payload["recover_success"][0]) if payload["recover_success"].size else -1,
        "flow_time_median": float(np.median(payload["flow_time"])),
        "wall_seconds": float(episode["wall_seconds"]),
    }


def _save_episode(directory: Path, plan: dict, episode: dict, payload: dict, task: str, mode: str) -> None:
    array_path = directory / f"{plan['episode_id']}.npz"
    atomic_npz(array_path, **payload)
    append_jsonl(directory / "episodes.jsonl", _summary(task, plan, episode, payload, mode))


def _roll(runtime, task: str, plan: dict, tap) -> dict:
    tap.records.clear()
    tap.install()
    try:
        return _rollout(
            runtime,
            int(plan["seed"]),
            int(plan["seed"]),
            None,
            expected_fingerprint=str(plan["config_fingerprint"]),
            fingerprint_version=int(plan["fingerprint_version"]),
            task=task,
        )
    finally:
        tap.uninstall()


def _plans(task: str, episodes: int, val_episodes: int = 4) -> list[dict]:
    if task in DIAGNOSTIC_TASKS:
        raise SystemExit(f"{task} is a diagnostic task and is excluded from rollout queries")
    manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
    ids = [str(episode_id) for episode_id in manifest["roles"]["compressor_train"]]
    plan = rollout_plan(ids, episodes=episodes, val_episodes=val_episodes)
    for row in plan:
        record = manifest["episodes"][row["episode_id"]]
        row["seed"] = int(record["seed"])
        row["config_fingerprint"] = str(record["config_fingerprint"])
        row["fingerprint_version"] = int(
            record.get("fingerprint_version") or manifest.get("fingerprint_version") or fingerprint_version_for(task)
        )
        row["n_steps"] = int(record.get("n_steps") or 0)
        row["demo_success"] = bool(record.get("success"))
    return plan


def _module(device: str):
    checkpoint = (
        results_dir()
        / "general_task_benchmark"
        / "compressor_ema_cross_task"
        / "checkpoints"
        / "general_last_h_ema_cross_task.pt"
    )
    return _load_encoder(
        results_dir() / "general_task_benchmark" / "compressor_ema_cross_task",
        "last_h",
        device,
        checkpoint_path=checkpoint,
    )


def _audit(runtime, task: str, plan: dict, module, normalizer) -> dict:
    import torch

    import torch

    from robot_memory.rollout_state import restore_rng, snapshot_rng

    device = next(runtime["policy"].parameters()).device
    torch.manual_seed(123)
    snap = snapshot_rng(device)
    torch.normal(0.0, 1.0, (16,), device=device)
    restore_rng(snap)
    restored = torch.normal(0.0, 1.0, (16,), device=device)
    torch.manual_seed(123)
    fresh = torch.normal(0.0, 1.0, (16,), device=device)
    rng_error = float((restored - fresh).abs().max().item())
    plain_trace: list = []
    plain_again = _rollout(
        runtime,
        int(plan["seed"]),
        int(plan["seed"]),
        None,
        expected_fingerprint=str(plan["config_fingerprint"]),
        fingerprint_version=int(plan["fingerprint_version"]),
        task=task,
        motion_trace=[],
    )
    plain = _rollout(
        runtime,
        int(plan["seed"]),
        int(plan["seed"]),
        None,
        expected_fingerprint=str(plan["config_fingerprint"]),
        fingerprint_version=int(plan["fingerprint_version"]),
        task=task,
        motion_trace=plain_trace,
    )
    from robot_memory.rollout_state import RolloutQueryTap

    passive = RolloutQueryTap(
        runtime["policy"], runtime["env"], _expert(task), normalizer, module, label=False, embed=False
    )
    passive.install()
    try:
        hooked = _rollout(
            runtime,
            int(plan["seed"]),
            int(plan["seed"]),
            None,
            expected_fingerprint=str(plan["config_fingerprint"]),
            fingerprint_version=int(plan["fingerprint_version"]),
            task=task,
            motion_trace=[],
        )
    finally:
        passive.uninstall()
    tap = RolloutQueryTap(runtime["policy"], runtime["env"], _expert(task), normalizer, module)
    labeled_trace: list = []
    tap.install()
    try:
        labeled = _rollout(
            runtime,
            int(plan["seed"]),
            int(plan["seed"]),
            None,
            expected_fingerprint=str(plan["config_fingerprint"]),
            fingerprint_version=int(plan["fingerprint_version"]),
            task=task,
            motion_trace=labeled_trace,
        )
    finally:
        tap.uninstall()
    left = plain["action"].detach().float().cpu()
    again = plain_again["action"].detach().float().cpu()
    repeat_length = min(int(left.shape[0]), int(again.shape[0]))
    repeat_error = float((left[:repeat_length] - again[:repeat_length]).abs().max().item()) if repeat_length else float("inf")
    hooked_action = hooked["action"].detach().float().cpu()
    hook_length = min(int(left.shape[0]), int(hooked_action.shape[0]))
    hook_error = float((left[:hook_length] - hooked_action[:hook_length]).abs().max().item()) if hook_length else float("inf")
    right = labeled["action"].detach().float().cpu()
    length = min(int(left.shape[0]), int(right.shape[0]))
    step_error = (left[:length] - right[:length]).abs().reshape(length, -1).max(dim=1).values if length else None
    action_error = float(step_error.max().item()) if step_error is not None and step_error.numel() else float("inf")
    mismatch = -1 if step_error is None or not bool(step_error.gt(1e-4).any()) else int(step_error.gt(1e-4).nonzero()[0].item())
    report = {
        "task": task,
        "episode_id": plan["episode_id"],
        "plain_success": bool(plain["success"]),
        "labeled_success": bool(labeled["success"]),
        "plain_steps": int(plain["n_steps"]),
        "labeled_steps": int(labeled["n_steps"]),
        "rng_roundtrip_max_abs": rng_error,
        "repeat_max_abs": repeat_error,
        "hook_max_abs": hook_error,
        "action_max_abs": action_error,
        "first_mismatch": mismatch,
        "n_action_steps": int(runtime["policy"].config.n_action_steps),
        "replans": len(tap.records),
        "flow_time_median": float(np.median([row["flow_time"] for row in tap.records])) if tap.records else None,
        "high": sum(row["confidence"] == "high" for row in tap.records),
        "low": sum(row["confidence"] == "low" for row in tap.records),
        "invalid": sum(row["confidence"] == "invalid" for row in tap.records),
        "passed": bool(
            plain["success"] == labeled["success"]
            and int(plain["n_steps"]) == int(labeled["n_steps"])
            and rng_error <= 1e-6
            and any(row["complete"] for row in tap.records)
            and abs(float(np.median([row["flow_time"] for row in tap.records])) - 1.0) < 1e-3
            and (mismatch < 0 or mismatch >= int(runtime["policy"].config.n_action_steps))
        ),
    }
    del torch
    return report


def _bank_queries() -> list[dict]:
    bank = np.load(
        results_dir() / "general_task_benchmark" / "compressor_ema_cross_task" / "banks" / "shared_m50.npz",
        allow_pickle=True,
    )
    tasks = [str(value) for value in bank["task_id"].tolist()]
    episodes = [str(value) for value in bank["episode_id"].tolist()]
    timesteps = [int(value) for value in np.asarray(bank["timestep"]).tolist()]
    queries = bank_selector_indices(tasks, episodes)
    for row in queries:
        row["timestep"] = timesteps[row["row_index"]]
    return queries


def _observation_at(runtime, seed: int, actions: np.ndarray, timestep: int):
    from lerobot.envs.utils import NEW_ROLLOUT_OPTION

    env = runtime["env"]
    runtime["policy"].reset()
    runtime["preprocessor"].reset()
    runtime["postprocessor"].reset()
    observation, _info = env.reset(seed=[int(seed)], options={NEW_ROLLOUT_OPTION: True})
    for index in range(int(timestep)):
        command = np.asarray(actions[index], dtype=np.float32).reshape(1, -1)
        observation, _reward, terminated, truncated, _info = env.step(command)
        ended = bool(np.asarray(terminated).reshape(-1)[0] or np.asarray(truncated).reshape(-1)[0])
        if ended and index < int(timestep) - 1:
            return None
    return observation


def _oneshot(runtime, module, observation, seed: int) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from lerobot.envs.utils import preprocess_observation
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    from robot_memory.compressors import compressor_input
    from robot_memory.kv_cache import pooled_prefix_output

    batch = preprocess_observation(observation)
    try:
        batch["task"] = list(runtime["env"].call("task_description"))
    except (AttributeError, NotImplementedError):
        batch["task"] = [""]
    batch = runtime["env_preprocessor"](batch)
    batch = runtime["preprocessor"](batch)
    policy = runtime["policy"]
    images, img_masks = policy.prepare_images(batch)
    state = policy.prepare_state(batch)
    lang_tokens = batch[OBS_LANGUAGE_TOKENS]
    lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed(int(seed))
    actions, captured = capture_intention(
        policy.model,
        lambda: policy.model.sample_actions(images, img_masks, lang_tokens, lang_masks, state),
    )
    arrays = intention_arrays(captured, actions)
    snap = snapshot_rng(state.device)
    try:
        _cache, _mask, pooled = pooled_prefix_output(policy.model, images, img_masks, lang_tokens, lang_masks, state)
        embedding = module(compressor_input(pooled.unsqueeze(1), "last_h"))
        vector = embedding[0].detach().float().cpu().numpy().astype(np.float32)
    finally:
        restore_rng(snap)
    return arrays["one_shot"], vector


def _future_expert(actions: np.ndarray, timestep: int, normalizer) -> np.ndarray:
    import torch

    from robot_memory.flow_steering import normalize_env_actions

    future = np.zeros((INTENTION_STEPS, 4), dtype=np.float32)
    stop = min(int(actions.shape[0]), int(timestep) + INTENTION_STEPS)
    chunk = np.asarray(actions[int(timestep) : stop], dtype=np.float32)
    if chunk.size == 0:
        future[:] = np.nan
        return future
    normalized = normalize_env_actions(torch.as_tensor(chunk), normalizer).detach().float().cpu().numpy()[:, :4]
    future[: normalized.shape[0]] = normalized
    if normalized.shape[0] < INTENTION_STEPS:
        future[normalized.shape[0] :] = np.nan
    return future


def _collect_oneshots(runtime, module, normalizer, task: str, manifest: dict, queries: list[dict], directory: Path) -> None:
    path = directory / f"{task}.npz"
    if path.exists():
        print(f"reuse expert one-shots {path}", flush=True)
        return
    rows = []
    for query in queries:
        actions_path = dataset_dir_for(task) / "episodes" / query["episode_id"] / "actions.npy"
        record = manifest["episodes"][query["episode_id"]]
        if not actions_path.exists():
            rows.append({**query, "valid": False})
            continue
        actions = np.load(actions_path)
        observation = _observation_at(runtime, int(record["seed"]), actions, int(query["timestep"]))
        if observation is None:
            rows.append({**query, "valid": False})
            continue
        one_shot, embedding = _oneshot(runtime, module, observation, int(record["seed"]))
        expert = _future_expert(actions, int(query["timestep"]), normalizer)
        valid = bool(np.isfinite(one_shot).all() and np.isfinite(expert[:LABEL_STEPS]).all())
        length = int(record.get("n_steps") or actions.shape[0])
        phase = query.get("phase") or phase_name(min(int(query["timestep"]), max(length - 1, 0)), max(length, 1))
        rows.append(
            {
                **query,
                "one_shot": one_shot,
                "expert": expert,
                "z": embedding,
                "valid": valid,
                "phase": phase,
                "demo_success": bool(record.get("success")),
            }
        )
        if len(rows) % 16 == 0:
            print(f"expert one-shot {task} {len(rows)}/{len(queries)}", flush=True)
    valid_rows = [row for row in rows if row.get("valid")]
    if len(valid_rows) < 8:
        raise SystemExit(f"{task} produced only {len(valid_rows)} expert one-shots")
    atomic_npz(
        path,
        row_index=np.asarray([int(row["row_index"]) for row in valid_rows], dtype=np.int64),
        timestep=np.asarray([int(row["timestep"]) for row in valid_rows], dtype=np.int32),
        episode_id=np.asarray([row["episode_id"] for row in valid_rows]),
        split=np.asarray([row["split"] for row in valid_rows]),
        one_shot=np.stack([row["one_shot"] for row in valid_rows]).astype(np.float32),
        expert=np.stack([row["expert"] for row in valid_rows]).astype(np.float32),
        z=np.stack([row["z"] for row in valid_rows]).astype(np.float32),
        phase=np.asarray([row["phase"] for row in valid_rows]),
        demo_success=np.asarray([bool(row["demo_success"]) for row in valid_rows], dtype=np.bool_),
    )
    print(f"wrote {path} valid {len(valid_rows)}/{len(queries)}", flush=True)


def _easy_queries(task: str, plans: list[dict]) -> list[dict]:
    lengths = []
    for plan in plans:
        actions = dataset_dir_for(task) / "episodes" / plan["episode_id"] / "actions.npy"
        if not actions.exists():
            continue
        lengths.append((plan["episode_id"], plan["split"], int(np.load(actions).shape[0])))
    # Seed by task name so reruns pick the same windows without touching the bank RNG.
    windows = demo_windows(
        lengths,
        train_count=QUERIES_PER_TASK,
        val_count=VAL_WINDOWS,
        seed=source_tasks().index(task) + 100,
    )
    return windows


def main() -> int:
    _silence_rollout_progress()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "general_task_benchmark.yaml")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--skip-steered", action="store_true")
    parser.add_argument("--skip-oneshot", action="store_true")
    args = parser.parse_args()
    apply_default_env()
    import torch

    config = _config(args.config)
    tasks = list(args.tasks) if args.tasks else source_tasks()
    unknown = [task for task in tasks if task not in source_tasks()]
    if unknown:
        raise SystemExit(f"tasks are not source tasks: {unknown}")
    output = _output()
    output.mkdir(parents=True, exist_ok=True)
    rates = {
        row["task"]: float(row["p_calibration"])
        for row in json.loads((results_dir() / "general_task_benchmark" / "steering_manifest.json").read_text())["tasks"]
    }
    bank_queries = [] if args.skip_oneshot else _bank_queries()
    queries_by_task: dict[str, list[dict]] = {}
    for row in bank_queries:
        queries_by_task.setdefault(row["task"], []).append(row)
    from robot_memory.broad_protocol import ARMS
    from robot_memory.memory_bank import load_bank

    bank = None
    calibration = None
    if not args.skip_steered and not args.audit:
        bank = load_bank(results_dir() / "general_task_benchmark" / "compressor_ema_cross_task" / "banks" / "shared_m50.npz")
        calibration = _calibration(results_dir() / "cross_task_intent_retrieval" / "offline_coverage" / "summary.json")
    for task in tasks:
        episode_count = 5 if args.audit else int(args.episodes)
        val_count = 1 if args.audit else 4
        plans = _plans(task, episode_count, val_count)
        if args.audit:
            plans = plans[:1]
        runtime = load_runtime(task, config["policy"], args.device)
        try:
            stats = action_norm_signature(runtime["normalizer"])
            match = normalize_match(stats["mean"], stats["std"])
            protocol_path = output / "normalizer.json"
            if not protocol_path.exists():
                protocol_path.write_text(json.dumps({"mean": stats["mean"][:4], "std": stats["std"][:4], **match}, indent=2) + "\n")
            if match["mean_max_abs"] > 1e-5 or match["std_max_abs"] > 1e-5:
                print(f"normalizer differs from the published selector stats {match}", flush=True)
            module = _module(args.device)
            from robot_memory.rollout_state import RolloutQueryTap

            expert = _expert(task)
            if args.audit:
                report = _audit(runtime, task, plans[0], module, runtime["normalizer"])
                print(json.dumps(report), flush=True)
                if not report["passed"]:
                    raise SystemExit(f"simulator restore audit failed for {task}")
                continue
            policy = runtime["policy"]
            policy.config.n_action_steps = 20
            unsteered_dir = output / "unsteered" / task
            finished = done_ids(unsteered_dir / "episodes.jsonl")
            tap = RolloutQueryTap(policy, runtime["env"], expert, runtime["normalizer"], module)
            for plan in plans:
                array_path = unsteered_dir / f"{plan['episode_id']}.npz"
                if plan["episode_id"] in finished and array_path.exists():
                    continue
                episode = _roll(runtime, task, plan, tap)
                payload = tap.stacked()
                _save_episode(unsteered_dir, plan, episode, payload, task, "unsteered")
                print(
                    f"unsteered {task} {plan['episode_id']} success={episode['success']} "
                    f"steps={episode['n_steps']} replans={payload['one_shot'].shape[0]} "
                    f"high={_summary(task, plan, episode, payload, 'unsteered')['n_high']}",
                    flush=True,
                )
            if not args.skip_steered and task in rates:
                steered_dir = output / "steered" / task
                steered_done = done_ids(steered_dir / "episodes.jsonl")
                allowed = sorted({str(value) for value in bank["task_id"] if str(value) != task})
                arm = ARMS["I20"]
                for index, plan in enumerate(plan for plan in plans if plan["split"] == "val"):
                    array_path = steered_dir / f"{plan['episode_id']}.npz"
                    if plan["episode_id"] in steered_done and array_path.exists():
                        continue
                    policy.config.n_action_steps = 20
                    steerer = _make_steerer(
                        arm,
                        runtime,
                        bank,
                        module,
                        task,
                        allowed,
                        rates[task],
                        torch.tensor(stats["mean"][:4], dtype=torch.float32),
                        torch.tensor(stats["std"][:4], dtype=torch.float32),
                        calibration,
                        index,
                    )
                    steerer.install()
                    tap.install()
                    try:
                        episode = _rollout(
                            runtime,
                            int(plan["seed"]),
                            int(plan["seed"]),
                            None,
                            expected_fingerprint=str(plan["config_fingerprint"]),
                            fingerprint_version=int(plan["fingerprint_version"]),
                            task=task,
                        )
                    finally:
                        tap.uninstall()
                        steerer.uninstall()
                    payload = tap.stacked()
                    _save_episode(steered_dir, plan, episode, payload, task, "steered")
                    print(
                        f"steered {task} {plan['episode_id']} success={episode['success']} steps={episode['n_steps']}",
                        flush=True,
                    )
            if not args.skip_oneshot:
                manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
                task_queries = queries_by_task.get(task)
                if task_queries is None:
                    task_queries = _easy_queries(task, plans)
                _collect_oneshots(
                    runtime,
                    module,
                    runtime["normalizer"],
                    task,
                    manifest,
                    task_queries,
                    output / "expert_oneshot",
                )
        finally:
            runtime["env"].close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
