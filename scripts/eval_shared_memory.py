#!/usr/bin/env python3
"""Evaluate 21 tasks against one shared bank with the new steering exponent.

The bank is the same 50-episode prefix from each of the 35 evaluation tasks.
Retrieval is not filtered to the task being solved. The published alpha curve
is not changed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.adaptive_steering import steering_exponent  # noqa: E402
from robot_memory.general_benchmark import append_unique_jsonl, read_jsonl  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.memory_bank import load_bank  # noqa: E402
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS  # noqa: E402
from robot_memory.tasks import dataset_dir_for, fingerprint_version_for  # noqa: E402
from eval_kv_steering import _bank_retriever, _load_encoder, _rollout  # noqa: E402
from eval_low_success_memory import _action_stats, _mean, _subset_bank  # noqa: E402
from eval_memory_size_bands import select_bands  # noqa: E402

EPISODES_PER_TASK = 50


def _target_tasks(summary: dict) -> list[tuple[str, dict]]:
    ordered = sorted(summary["tasks"], key=lambda row: (float(row["p_calibration"]), str(row["task"])))
    low = [row for row in ordered if float(row["p_calibration"]) < 0.1]
    bands = select_bands(summary)
    grouped = [("low", row) for row in low]
    grouped.extend(("medium", row) for row in bands["medium"])
    grouped.extend(("high", row) for row in bands["high"])
    names = [row["task"] for _group, row in grouped]
    if len(names) != len(set(names)):
        raise SystemExit(f"target tasks overlap: {names}")
    return grouped


def _shared_bank(benchmark: Path) -> dict:
    import torch

    parts_z = []
    parts_action = []
    episode_ids: list[str] = []
    timesteps = []
    task_ids: list[str] = []
    per_task = []
    for task in EVAL_TASKS:
        selected = json.loads((benchmark / "banks" / task / "selected_episodes.json").read_text())
        if len(selected) < EPISODES_PER_TASK:
            raise SystemExit(f"{task} has only {len(selected)} stored episodes")
        bank = load_bank(benchmark / "banks" / task / "m300.npz")
        subset = _subset_bank(bank, selected[:EPISODES_PER_TASK])
        unique = list(dict.fromkeys(subset["episode_id"]))
        if len(unique) != EPISODES_PER_TASK:
            raise SystemExit(f"{task} prefix has {len(unique)} episodes")
        parts_z.append(subset["z"])
        parts_action.append(subset["action_chunk"])
        episode_ids.extend(subset["episode_id"])
        timesteps.extend(int(value) for value in np.asarray(subset["timestep"]).tolist())
        task_ids.extend([task] * len(subset["episode_id"]))
        per_task.append({"task": task, "episodes": len(unique), "windows": len(subset["episode_id"])})
    unique_episodes = list(dict.fromkeys(episode_ids))
    if len(unique_episodes) != EPISODES_PER_TASK * len(EVAL_TASKS):
        raise SystemExit(
            f"shared bank has {len(unique_episodes)} episodes, expected {EPISODES_PER_TASK * len(EVAL_TASKS)}"
        )
    return {
        "z": torch.cat(parts_z, dim=0),
        "action_chunk": torch.cat(parts_action, dim=0),
        "timestep": np.asarray(timesteps, dtype=np.int32),
        "episode_id": episode_ids,
        "task_id": task_ids,
        "per_task": per_task,
    }


def _same_task_fraction(log: list[dict], task: str) -> float:
    same = []
    for row in log:
        sources = row.get("source_tasks") or []
        if not sources:
            raise RuntimeError("shared retrieval did not record a source task")
        same.append(str(sources[0]) == task)
    return float(sum(same) / len(same))


def _write_summary(root: Path, grouped: list[tuple[str, dict]], episodes_by_task: dict[str, list[dict]], bank: dict) -> None:
    rows = []
    for group, task_row in grouped:
        task = task_row["task"]
        episodes = episodes_by_task[task]
        successes = sum(bool(row["success"]) for row in episodes)
        rows.append(
            {
                "task": task,
                "group": group,
                "p_calibration": float(task_row["p_calibration"]),
                "published_alpha": float(task_row["alpha"]),
                "n_episodes": len(episodes),
                "n_success": successes,
                "success_rate": successes / len(episodes),
                "mean_cosine": _mean([float(row["mean_cosine"]) for row in episodes]),
                "mean_exponent": _mean([float(row["mean_exponent"]) for row in episodes]),
                "fraction_same_task": _mean([float(row["fraction_same_task"]) for row in episodes]),
            }
        )
    payload = {
        "scenes": "online_eval",
        "memory": "50 episodes from each of the 35 evaluation tasks, shared",
        "source_tasks": 35,
        "episodes_per_source_task": EPISODES_PER_TASK,
        "n_source_episodes": EPISODES_PER_TASK * len(EVAL_TASKS),
        "n_windows": len(bank["episode_id"]),
        "schedule": "steering_exponent(p_calibration, retrieval_cosine)",
        "task_filter": False,
        "per_source_task": bank["per_task"],
        "rows": rows,
    }
    (root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")


def _plot(root: Path) -> None:
    summary = json.loads((root / "summary.json").read_text())
    benchmark = results_dir() / "general_task_benchmark"
    own = {}
    for row in json.loads((benchmark / "low_success_memory" / "summary.json").read_text())["rows"]:
        if int(row["memory_episodes"]) == 50:
            own[row["task"]] = row
    for row in json.loads((benchmark / "memory_size_bands" / "summary.json").read_text())["rows"]:
        if int(row["memory_episodes"]) == 50:
            own[row["task"]] = row
    figure, axes = plt.subplots(3, 1, figsize=(8.6, 8.4), sharey=True)
    titles = {"low": "Low calibration success", "medium": "Medium calibration success", "high": "Highest calibration success"}
    for axis, group in zip(axes, ("low", "medium", "high"), strict=True):
        rows = [row for row in summary["rows"] if row["group"] == group]
        labels = [row["task"].removesuffix("-v3") for row in rows]
        positions = np.arange(len(rows))
        width = 0.36
        axis.bar(positions - width / 2, [float(own[row["task"]]["success_rate"]) for row in rows], width, label="own 50", color="0.35")
        axis.bar(positions + width / 2, [float(row["success_rate"]) for row in rows], width, label="shared 50 x 35", color="tab:blue")
        axis.set_xticks(positions, labels, rotation=25, ha="right")
        axis.set_ylim(0.0, 1.0)
        axis.set_ylabel("Success rate")
        axis.set_title(titles[group])
        axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    path = reports_dir() / "general_task_benchmark" / "shared_memory_m50.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    print(path, flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--policy", default="lerobot/smolvla_metaworld")
    args = parser.parse_args()
    apply_default_env()
    from robot_memory.policy_runtime import load_runtime
    from robot_memory.retrieved_steering import RetrievedActionSteerer

    benchmark = results_dir() / "general_task_benchmark"
    published = json.loads((benchmark / "summary.json").read_text())
    grouped = _target_tasks(published)
    root = benchmark / "shared_memory_m50"
    root.mkdir(parents=True, exist_ok=True)
    bank = _shared_bank(benchmark)
    print(
        f"shared bank: {len(set(bank['episode_id']))} episodes, {len(bank['episode_id'])} windows, "
        f"{len(set(bank['task_id']))} tasks",
        flush=True,
    )
    checkpoint = benchmark / "compressor" / "checkpoints" / "general_last_h.pt"
    module = _load_encoder(benchmark / "compressor", "last_h", args.device, checkpoint_path=checkpoint)
    finished: dict[str, list[dict]] = {}
    for group, task_row in grouped:
        task = str(task_row["task"])
        rate = float(task_row["p_calibration"])
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        online_ids = list(manifest["roles"]["online_eval"])
        if len(online_ids) != 100 or len(set(online_ids)) != 100:
            raise SystemExit(f"{task} online_eval has {len(set(online_ids))} unique episodes")
        version = fingerprint_version_for(task)
        action_mean, action_std = _action_stats(dataset_dir_for(task))
        runtime = load_runtime(task, args.policy, args.device)

        def exponent_for(cosine: float, success_rate: float = rate) -> float:
            return steering_exponent(success_rate, cosine)

        log_path = root / f"{task}.jsonl"
        try:
            logged_rows = read_jsonl(log_path)
            done = {str(row["episode_id"]) for row in logged_rows}
            if len(done) != len(logged_rows):
                raise SystemExit(f"{log_path} repeats an episode")
            for episode_id in online_ids:
                if episode_id in done:
                    continue
                record = manifest["episodes"][episode_id]
                seed = int(record["seed"])
                retriever = _bank_retriever(
                    bank,
                    retrieval_k=1,
                    retrieval_mode="top1",
                    retrieval_temperature=1.0,
                    allowed_tasks=None,
                    center=False,
                    center_mean=getattr(module, "center_mean", None),
                )
                steerer = RetrievedActionSteerer(
                    runtime["policy"],
                    module,
                    "last_h",
                    retriever,
                    beta=1.0,
                    schedule="pow:0.15000000",
                    transform=getattr(module, "transform_net", None),
                    action_mean=action_mean,
                    action_std=action_std,
                    representation=getattr(module, "feature_representation", "vlm_prefix_output"),
                    schedule_from_cosine=exponent_for,
                )
                steerer.install()
                try:
                    episode = _rollout(
                        runtime,
                        seed,
                        seed,
                        None,
                        expected_fingerprint=str(record["config_fingerprint"]),
                        fingerprint_version=version,
                        task=task,
                    )
                finally:
                    steerer.uninstall()
                cosines = [float(row["retrieval_cosine"]) for row in steerer.retrieval_log]
                exponents = [float(row["gamma_exponent"]) for row in steerer.retrieval_log]
                if not cosines:
                    raise SystemExit(f"{task} {episode_id} recorded no retrievals")
                episode["episode_id"] = episode_id
                episode["noise_seed"] = seed
                episode["config_fingerprint"] = str(record["config_fingerprint"])
                episode["p_calibration"] = rate
                episode["group"] = group
                episode["mean_cosine"] = _mean(cosines)
                episode["mean_exponent"] = _mean(exponents)
                episode["fraction_same_task"] = _same_task_fraction(steerer.retrieval_log, task)
                episode["n_steered_chunks"] = steerer.n_chunks
                append_unique_jsonl(log_path, episode, "episode_id")
                print(
                    f"{group} {task} {episode_id}: success={episode['success']} "
                    f"cosine={episode['mean_cosine']:.3f} same={episode['fraction_same_task']:.2f} "
                    f"exponent={episode['mean_exponent']:.3f}",
                    flush=True,
                )
            logged = read_jsonl(log_path)
            by_id = {str(row["episode_id"]): row for row in logged}
            missing_ids = [episode_id for episode_id in online_ids if episode_id not in by_id]
            if missing_ids:
                raise SystemExit(f"{task} is still missing {len(missing_ids)} episodes")
            finished[task] = [by_id[episode_id] for episode_id in online_ids]
            successes = sum(bool(row["success"]) for row in finished[task])
            print(f"{group} {task}: {successes}/100", flush=True)
        finally:
            from lerobot.envs import close_envs

            close_envs(runtime["envs"])
    _write_summary(root, grouped, finished, bank)
    _plot(root)
    print("SHARED_MEMORY_M50_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
