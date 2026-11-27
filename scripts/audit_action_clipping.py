#!/usr/bin/env python3
"""Verify command clipping, migrate the memory bank, and measure the distance change.

The command clip is the Sawyer action box. The mocap workspace limit is recorded
and is not applied to stored actions. Existing banks are left in place.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.action_clip import (  # noqa: E402
    action_representation_metadata,
    clip_environment_commands,
    clipped_normalized_actions,
)
from robot_memory.heldout import DIAGNOSTIC_TASKS, candidate_mask  # noqa: E402
from robot_memory.intent_retrieval import net_command_displacement  # noqa: E402
from robot_memory.oracle_retrieval import dtw_distances, select_query_rows  # noqa: E402
from robot_memory.paths import apply_default_env, data_dir, reports_dir, results_dir  # noqa: E402

FOCUS = ("assembly-v3", "peg-insert-side-v3", "stick-push-v3", "plate-slide-v3")
HORIZONS = (1, 5, 10, 16, 50)


def _norm() -> tuple[torch.Tensor, torch.Tensor, dict]:
    signature = None
    for task in DIAGNOSTIC_TASKS:
        payload = json.loads((data_dir() / "tasks" / task / "features_last_h" / "index.json").read_text())["action_norm"]
        if signature is None:
            signature = payload
        elif payload != signature:
            raise SystemExit(f"{task} action normalization does not match the other diagnostic tasks")
    assert signature is not None
    mean = torch.tensor(signature["mean"][:4], dtype=torch.float32)
    std = torch.tensor(signature["std"][:4], dtype=torch.float32)
    return mean, std, signature


def _inspect() -> dict:
    from lerobot.envs.metaworld import MetaworldEnv
    import metaworld
    import gymnasium

    env = MetaworldEnv(task="stick-push-v3", obs_type="pixels_agent_pos", render_mode="rgb_array")
    try:
        env.reset(seed=0)
        raw = env._env
        probe = np.array([1.5, -4.0, 0.25, 3.0], dtype=np.float32)
        original = probe.copy()
        raw.step(probe)
        return {
            "metaworld_file": metaworld.__file__,
            "gymnasium_version": gymnasium.__version__,
            "action_space_low": [float(value) for value in np.asarray(raw.action_space.low).reshape(-1)],
            "action_space_high": [float(value) for value in np.asarray(raw.action_space.high).reshape(-1)],
            "action_scale": float(raw.action_scale),
            "mocap_low": [float(value) for value in np.asarray(raw.mocap_low).reshape(-1)],
            "mocap_high": [float(value) for value in np.asarray(raw.mocap_high).reshape(-1)],
            "actuator_ctrlrange": np.asarray(raw.model.actuator_ctrlrange).tolist(),
            "step_mutates_input": not np.array_equal(probe, original),
            "xyz_clip_site": "SawyerXYZEnv.set_xyz_action copies np.clip(action, -1, 1) before scaling",
            "workspace_clip_site": "the scaled mocap target is then clipped to mocap_low/high",
            "gripper_clip_site": "the gripper command is written to ctrl; actuators are ctrllimited to [-1, 1]",
            "lerobot_wrapper_clips": False,
        }
    finally:
        env.close()


def _rollout(task: str, seed: int, *, clip: bool) -> dict:
    from lerobot.envs.metaworld import MetaworldEnv

    env = MetaworldEnv(task=task, obs_type="pixels_agent_pos", render_mode="rgb_array")
    try:
        env.reset(seed=int(seed))
        raw = env._env
        expert = env.expert_policy
        commands = []
        executed = []
        ee = []
        obj = []
        rewards = []
        successes = []
        for _step in range(int(raw.max_path_length)):
            observation = np.asarray(raw._get_obs(), dtype=np.float64)
            action = np.asarray(expert.get_action(observation), dtype=np.float32).reshape(-1)[:4].copy()
            command = clip_environment_commands(action) if clip else action
            _obs, reward, _terminated, truncated, info = raw.step(command.copy())
            commands.append(action.copy())
            executed.append(np.asarray(command, dtype=np.float32).copy())
            ee.append(np.asarray(raw.get_endeff_pos(), dtype=np.float64).copy())
            obj.append(np.asarray(raw._get_pos_objects(), dtype=np.float64).copy())
            rewards.append(float(reward))
            successes.append(bool(info.get("success", False)))
            if truncated:
                break
        return {
            "commands": np.stack(commands),
            "executed": np.stack(executed),
            "ee": np.stack(ee),
            "obj": np.stack(obj),
            "rewards": np.asarray(rewards),
            "success": bool(successes[-1]) if successes else False,
            "n_steps": len(rewards),
            "qpos": np.asarray(raw.data.qpos, dtype=np.float64).copy(),
        }
    finally:
        env.close()


def _paired(episodes: list[tuple[str, int]]) -> dict:
    rows = []
    for task, seed in episodes:
        raw = _rollout(task, seed, clip=False)
        clipped = _rollout(task, seed, clip=True)
        length = min(raw["n_steps"], clipped["n_steps"])
        rows.append(
            {
                "task": task,
                "seed": int(seed),
                "raw_steps": raw["n_steps"],
                "clipped_steps": clipped["n_steps"],
                "raw_success": raw["success"],
                "clipped_success": clipped["success"],
                "reward_max_abs": float(np.max(np.abs(raw["rewards"][:length] - clipped["rewards"][:length]))),
                "ee_max_abs": float(np.max(np.abs(raw["ee"][:length] - clipped["ee"][:length]))),
                "object_max_abs": float(np.max(np.abs(raw["obj"][:length] - clipped["obj"][:length]))),
                "command_max_abs": float(np.max(np.abs(raw["commands"][:length] - clipped["commands"][:length]))),
                "qpos_max_abs": float(np.max(np.abs(raw["qpos"] - clipped["qpos"]))) if raw["qpos"].shape == clipped["qpos"].shape else None,
            }
        )
        print(
            f"paired {task} seed {seed} steps {raw['n_steps']}/{clipped['n_steps']} "
            f"ee {rows[-1]['ee_max_abs']:.3e} success {raw['success']}/{clipped['success']}",
            flush=True,
        )
    return {"episodes": rows}


def _migrate(mean: torch.Tensor, std: torch.Tensor, signature: dict) -> Path:
    source = results_dir() / "general_task_benchmark" / "compressor_ema_cross_task" / "banks" / "shared_m50.npz"
    action_bank = results_dir() / "general_task_benchmark" / "banks" / "shared_m50.npz"
    payload = np.load(source, allow_pickle=False)
    actions = np.load(action_bank, allow_pickle=False)
    if not np.array_equal(payload["episode_id"], actions["episode_id"]):
        raise SystemExit("embedding bank episode ids do not match the action bank")
    if not np.array_equal(payload["action_chunk"], actions["action_chunk"]):
        raise SystemExit("embedding bank action chunks do not match the action bank")
    normalized = torch.from_numpy(np.asarray(payload["action_chunk"], dtype=np.float32))
    clipped = clipped_normalized_actions(normalized, mean, std).numpy()
    destination = results_dir() / "clipped_action_memory" / "banks" / "shared_m50.npz"
    destination.parent.mkdir(parents=True, exist_ok=True)
    arrays = {key: payload[key] for key in payload.files}
    arrays["action_chunk_raw"] = np.asarray(payload["action_chunk"], dtype=np.float32)
    arrays["action_chunk_clipped"] = clipped.astype(np.float32)
    np.savez(destination, **arrays)
    metadata = action_representation_metadata(source="migrated_shared_m50")
    metadata["normalization_signature"] = signature
    metadata["source_bank"] = str(source)
    metadata["rows"] = int(clipped.shape[0])
    metadata["action_shape"] = list(clipped.shape)
    destination.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"wrote {destination}", flush=True)
    return destination


def _spearman(left: torch.Tensor, right: torch.Tensor) -> float:
    left_rank = torch.argsort(torch.argsort(left)).float()
    right_rank = torch.argsort(torch.argsort(right)).float()
    left_rank = left_rank - left_rank.mean()
    right_rank = right_rank - right_rank.mean()
    denom = left_rank.norm() * right_rank.norm()
    if float(denom) == 0.0:
        return 1.0
    return float((left_rank * right_rank).sum().item() / float(denom))


def _direction_report(raw_commands: torch.Tensor, clipped_commands: torch.Tensor) -> dict:
    report = {}
    for horizon in HORIZONS:
        if raw_commands.shape[1] < horizon:
            continue
        raw_disp = raw_commands[:, :horizon, :3].sum(dim=1)
        clipped_disp = clipped_commands[:, :horizon, :3].sum(dim=1)
        raw_norm = raw_disp.norm(dim=-1)
        clipped_norm = clipped_disp.norm(dim=-1)
        moving = (raw_norm >= 1e-3) & (clipped_norm >= 1e-3)
        cosine = torch.zeros_like(raw_norm)
        cosine[moving] = (raw_disp[moving] * clipped_disp[moving]).sum(dim=-1) / (raw_norm[moving] * clipped_norm[moving]).clamp_min(1e-8)
        cosine = cosine.clamp(-1, 1)
        angle = torch.rad2deg(torch.acos(cosine[moving]))
        report[str(horizon)] = {
            "rows": int(raw_commands.shape[0]),
            "both_moving": int(moving.sum().item()),
            "raw_stationary": int((raw_norm < 1e-3).sum().item()),
            "clip_makes_stationary": int(((raw_norm >= 1e-3) & (clipped_norm < 1e-3)).sum().item()),
            "direction_cosine_median": None if angle.numel() == 0 else float(cosine[moving].median().item()),
            "angle_degrees_p50": None if angle.numel() == 0 else float(angle.median().item()),
            "angle_degrees_p90": None if angle.numel() == 0 else float(torch.quantile(angle, 0.9).item()),
            "angle_degrees_mean": None if angle.numel() == 0 else float(angle.mean().item()),
        }
    return report


def _quantify(path: Path, mean: torch.Tensor, std: torch.Tensor, device: str) -> dict:
    payload = np.load(path, allow_pickle=False)
    raw_norm = torch.from_numpy(np.asarray(payload["action_chunk_raw"], dtype=np.float32))
    clipped_norm = torch.from_numpy(np.asarray(payload["action_chunk_clipped"], dtype=np.float32))
    task_ids = [str(value) for value in payload["task_id"].tolist()]
    episode_ids = [str(value) for value in payload["episode_id"].tolist()]
    timesteps = [int(value) for value in payload["timestep"].tolist()]
    raw_env = raw_norm[:, :, :4] * std + mean
    clipped_env = clipped_norm[:, :, :4] * std + mean
    correction = raw_env - clipped_env
    xyz_outside = raw_env[..., :3].abs() > 1
    gripper_outside = raw_env[..., 3].abs() > 1
    step_any = xyz_outside.any(dim=-1) | gripper_outside
    prefix_any = step_any[:, :5].any(dim=-1)
    by_task = {}
    for task in sorted(set(task_ids)):
        mask = torch.tensor([row == task for row in task_ids])
        by_task[task] = {
            "xyz_entry_fraction": float(xyz_outside[mask].float().mean().item()),
            "prefix_fraction": float(prefix_any[mask].float().mean().item()),
        }
    phase = {}
    width = int(raw_env.shape[1])
    for name, start, stop in (("early", 0, width // 3), ("middle", width // 3, 2 * width // 3), ("late", 2 * width // 3, width)):
        phase[name] = float(step_any[:, start:stop].float().mean().item())
    direction = _direction_report(raw_env, clipped_env)
    dev = torch.device(device)
    raw_bank = raw_norm[:, :5, :4].to(dev)
    clipped_bank = clipped_norm[:, :5, :4].to(dev)
    distance_rows = []
    for task in DIAGNOSTIC_TASKS:
        queries = select_query_rows(task_ids, episode_ids, timesteps, task, 2)
        allowed = torch.tensor(candidate_mask(task_ids, task, same_task=False), dtype=torch.bool, device=dev)
        for number, query_index in enumerate(queries, start=1):
            raw_distance = _dtw_vector(raw_bank[query_index], raw_bank).masked_fill(~allowed, float("inf"))
            clipped_distance = _dtw_vector(clipped_bank[query_index], clipped_bank).masked_fill(~allowed, float("inf"))
            raw_order = torch.topk(raw_distance, k=50, largest=False).indices
            clipped_order = torch.topk(clipped_distance, k=50, largest=False).indices
            raw_top10 = set(torch.topk(raw_distance, k=10, largest=False).indices.tolist())
            clipped_top10 = set(torch.topk(clipped_distance, k=10, largest=False).indices.tolist())
            raw_top50 = set(raw_order.tolist())
            clipped_top50 = set(clipped_order.tolist())
            finite = torch.isfinite(raw_distance) & torch.isfinite(clipped_distance)
            distance_rows.append(
                {
                    "task": task,
                    "raw_nn": float(raw_distance.min().item()),
                    "clipped_nn": float(clipped_distance.min().item()),
                    "same_nn": int(raw_distance.argmin().item()) == int(clipped_distance.argmin().item()),
                    "spearman": _spearman(raw_distance[finite].cpu(), clipped_distance[finite].cpu()),
                    "top10_overlap": len(raw_top10 & clipped_top10) / 10,
                    "top50_overlap": len(raw_top50 & clipped_top50) / 50,
                }
            )
            if number % 25 == 0:
                print(f"distance {task} {number}/{len(queries)}", flush=True)
    summary = {
        "rows": int(raw_env.shape[0]),
        "time": int(raw_env.shape[1]),
        "xyz_entry_fraction": float(xyz_outside.float().mean().item()),
        "gripper_entry_fraction": float(gripper_outside.float().mean().item()),
        "step_any_fraction": float(step_any.float().mean().item()),
        "five_step_prefix_fraction": float(prefix_any.float().mean().item()),
        "correction_abs_mean": float(correction.abs().mean().item()),
        "correction_abs_max": float(correction.abs().max().item()),
        "raw_abs_p99": float(raw_env[..., :3].abs().quantile(0.99).item()),
        "clipped_abs_max": float(clipped_env.abs().max().item()),
        "phase_step_fraction": phase,
        "focus_tasks": {task: by_task[task] for task in FOCUS if task in by_task},
        "direction": direction,
        "distance": _distance_summary(distance_rows),
    }
    (path.parent / "quantify.json").write_text(json.dumps({"summary": summary, "queries": distance_rows}) + "\n")
    return summary


def _dtw_vector(query: torch.Tensor, bank: torch.Tensor, block: int = 4096) -> torch.Tensor:
    pieces = []
    batched = query.unsqueeze(0)
    for start in range(0, bank.shape[0], block):
        pieces.append(dtw_distances(batched, bank[start : start + block]).reshape(-1))
    return torch.cat(pieces, dim=0)


def _distance_summary(rows: list[dict]) -> dict:
    def mean(key: str, task: str | None = None) -> float:
        chosen = [float(row[key]) for row in rows if task is None or row["task"] == task]
        return sum(chosen) / len(chosen)

    summary = {
        "queries": len(rows),
        "raw_nn": mean("raw_nn"),
        "clipped_nn": mean("clipped_nn"),
        "same_nn": mean("same_nn"),
        "spearman": mean("spearman"),
        "top10_overlap": mean("top10_overlap"),
        "top50_overlap": mean("top50_overlap"),
        "tasks": {},
    }
    for task in FOCUS:
        summary["tasks"][task] = {
            "raw_nn": mean("raw_nn", task),
            "clipped_nn": mean("clipped_nn", task),
            "same_nn": mean("same_nn", task),
            "top50_overlap": mean("top50_overlap", task),
        }
    return summary


def _write_reports(inspection: dict, paired: dict, summary: dict) -> None:
    report = reports_dir() / "clipped_action_memory"
    report.mkdir(parents=True, exist_ok=True)
    equivalent = all(
        row["raw_success"] == row["clipped_success"]
        and row["ee_max_abs"] < 1e-5
        and row["object_max_abs"] < 1e-5
        and row["reward_max_abs"] < 1e-5
        for row in paired["episodes"]
    )
    (report / "environment_clipping_audit.md").write_text(
        "\n".join(
            [
                "# Environment clipping audit",
                "",
                f"Meta-World is `{inspection['metaworld_file']}` and Gymnasium is {inspection['gymnasium_version']}. The Sawyer action box is {inspection['action_space_low']} to {inspection['action_space_high']}. `action_scale` is {inspection['action_scale']}. Mocap workspace limits are {inspection['mocap_low']} to {inspection['mocap_high']}.",
                "",
                "XYZ displacement commands are clipped inside `set_xyz_action` before they are scaled. The resulting mocap target is clipped again to the workspace. Gripper actuators are control-limited to [-1, 1]. The LeRobot wrapper does not clip. Passing an out-of-range command into `step` "
                + ("modifies that array." if inspection["step_mutates_input"] else "does not modify that array."),
                "",
                "Stored commands therefore use `np.clip` on the four action-space dimensions. They do not use the workspace-limited mocap position.",
                "",
            ]
        )
    )
    lines = [
        "# Expert rollout equivalence",
        "",
        "Each pair resets the same seed and runs the scripted expert. One rollout steps the raw command. The other steps the explicitly clipped command. Rendering is not compared.",
        "",
        "| Task | Seed | Steps | Success | Max EE abs | Max object abs | Max reward abs |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    for row in paired["episodes"]:
        lines.append(
            f"| {row['task']} | {row['seed']} | {row['raw_steps']}/{row['clipped_steps']} | {row['raw_success']}/{row['clipped_success']} | {row['ee_max_abs']:.3e} | {row['object_max_abs']:.3e} | {row['reward_max_abs']:.3e} |"
        )
    lines.extend(
        [
            "",
            "Explicit clipping reproduces the raw rollout on these episodes."
            if equivalent
            else "Explicit clipping changes at least one trajectory. The bank migration should not be treated as identical to re-collection.",
            "",
        ]
    )
    (report / "expert_rollout_equivalence.md").write_text("\n".join(lines))
    direction = summary["direction"].get("5", {})
    distance = summary["distance"]
    (report / "action_saturation_analysis.md").write_text(
        "\n".join(
            [
                "# Action saturation",
                "",
                f"The migrated bank has {summary['rows']} windows of length {summary['time']}. XYZ entries outside [-1, 1] are {summary['xyz_entry_fraction']:.4f} of stored commands. Gripper entries outside [-1, 1] are {summary['gripper_entry_fraction']:.4f}. Steps with any clipped command dimension are {summary['step_any_fraction']:.4f}. Five-step prefixes containing a clipped command are {summary['five_step_prefix_fraction']:.4f}.",
                "",
                f"The absolute clipping correction has mean {summary['correction_abs_mean']:.4f} and max {summary['correction_abs_max']:.4f}. The raw XYZ 99th percentile is {summary['raw_abs_p99']:.3f}. After clipping, the largest absolute command is {summary['clipped_abs_max']:.3f}.",
                "",
                f"Step saturation by window phase: early {summary['phase_step_fraction']['early']:.3f}, middle {summary['phase_step_fraction']['middle']:.3f}, late {summary['phase_step_fraction']['late']:.3f}.",
                "",
                f"On five-step prefixes with both sides moving, the median direction cosine is {direction.get('direction_cosine_median')} and the median angle change is {direction.get('angle_degrees_p50')} degrees. Clipping makes {direction.get('clip_makes_stationary')} moving prefixes stationary.",
                "",
                f"Five-step normalized DTW nearest-neighbor distance changes from {distance['raw_nn']:.3f} to {distance['clipped_nn']:.3f} on {distance['queries']} cross-task queries. The same nearest neighbor is kept on {distance['same_nn']:.3f} of queries. Mean Spearman correlation of the distance vectors is {distance['spearman']:.3f}. Top-10 overlap is {distance['top10_overlap']:.3f} and top-50 overlap is {distance['top50_overlap']:.3f}.",
                "",
                "| Task | Raw NN DTW | Clipped NN DTW | Same NN | Top-50 overlap |",
                "|---|---:|---:|---:|---:|",
            ]
            + [
                f"| {task} | {values['raw_nn']:.3f} | {values['clipped_nn']:.3f} | {values['same_nn']:.3f} | {values['top50_overlap']:.3f} |"
                for task, values in distance["tasks"].items()
            ]
            + ["", "Normalization statistics were not refit. The original bank file is unchanged.", ""]
        )
    )
    print(f"wrote {report}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stage", choices=("all", "inspect", "paired", "migrate", "quantify"), default="all")
    args = parser.parse_args()
    apply_default_env()
    out = results_dir() / "clipped_action_memory"
    out.mkdir(parents=True, exist_ok=True)
    inspection_path = out / "inspection.json"
    paired_path = out / "paired.json"
    if args.stage in {"all", "inspect"} or not inspection_path.exists():
        inspection = _inspect()
        inspection_path.write_text(json.dumps(inspection, indent=2) + "\n")
    else:
        inspection = json.loads(inspection_path.read_text())
    if args.stage in {"all", "paired"} or not paired_path.exists():
        from robot_memory.manifest import load_manifest
        from robot_memory.tasks import dataset_dir_for

        wanted = {
            "stick-push-v3": "stick-push-v3-000580",
            "assembly-v3": "assembly-v3-000580",
            "plate-slide-v3": "plate-slide-v3-000580",
            "peg-insert-side-v3": "peg-insert-side-v3-000330",
        }
        episodes = []
        for task, episode_id in wanted.items():
            manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
            episodes.append((task, int(manifest["episodes"][episode_id]["seed"])))
        paired = _paired(episodes)
        paired_path.write_text(json.dumps(paired, indent=2) + "\n")
    else:
        paired = json.loads(paired_path.read_text())
    mean, std, signature = _norm()
    bank = out / "banks" / "shared_m50.npz"
    if args.stage in {"all", "migrate"} or not bank.exists():
        bank = _migrate(mean, std, signature)
    if args.stage in {"all", "quantify"}:
        summary = _quantify(bank, mean, std, args.device)
        _write_reports(inspection, paired, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
