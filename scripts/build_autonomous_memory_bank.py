#!/usr/bin/env python3
"""Build the unsteered autonomous bank and the expert comparison plan.

The bank uses the 554 successful audited rollouts. Diagnostic tasks are not
added. Expert labels, one-shot intentions, and steered rollouts are not read.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.autonomous_memory import (  # noqa: E402
    EXPECTED_SUCCESS_EPISODES,
    autonomous_windows,
    build_comparison_plan,
    memory_quality,
    save_memory_arrays,
    stack_memory,
    write_expert_vs_autonomous_report,
)
from robot_memory.heldout import DIAGNOSTIC_TASKS  # noqa: E402
from robot_memory.intent_retrieval import select_episode_slice  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.task_roster import EASY_TASKS, EVAL_TASKS  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402


def _successes(root: Path) -> list[dict]:
    rows = []
    for summary in sorted((root / "unsteered").glob("*/episodes.jsonl")):
        for line in summary.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("success"):
                rows.append(row)
    return rows


def _expert_ids(bank_path: Path) -> dict[str, list[str]]:
    data = np.load(bank_path, allow_pickle=False)
    ordered: dict[str, list[str]] = defaultdict(list)
    seen: dict[str, set[str]] = defaultdict(set)
    for task, episode_id in zip(data["task_id"].tolist(), data["episode_id"].tolist(), strict=True):
        task = str(task)
        episode_id = str(episode_id)
        if episode_id in seen[task]:
            continue
        seen[task].add(episode_id)
        ordered[task].append(episode_id)
    return ordered


def _quality_for(commands: np.ndarray, embeddings: np.ndarray, lengths: list[int], per_episode: list[int]) -> dict:
    return memory_quality(commands, embeddings, lengths, per_episode)


def _group_quality(episode_ids, task_ids, commands, embeddings, lengths_by_episode: dict[str, int]) -> dict[str, dict]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, task in enumerate(task_ids):
        grouped[str(task)].append(index)
    windows: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for episode_id, task in zip(episode_ids, task_ids, strict=True):
        windows[str(task)][str(episode_id)] += 1
    quality = {}
    for task, indices in grouped.items():
        per_episode = []
        lengths = []
        for episode_id, count in windows[task].items():
            per_episode.append(count)
            if episode_id in lengths_by_episode:
                lengths.append(int(lengths_by_episode[episode_id]))
        if len(lengths) != len(per_episode):
            lengths = []
        quality[task] = _quality_for(
            commands[indices],
            embeddings[indices],
            lengths,
            per_episode,
        )
    return quality


def main() -> int:
    apply_default_env()
    rollout_root = results_dir() / "rollout_state_retrieval"
    successes = _successes(rollout_root)
    if len(successes) != EXPECTED_SUCCESS_EPISODES:
        raise SystemExit(f"expected {EXPECTED_SUCCESS_EPISODES} successes, found {len(successes)}")
    by_task_ids: dict[str, list[str]] = defaultdict(list)
    manifests = {}
    records = []
    for row in successes:
        task = str(row["task"])
        if task in DIAGNOSTIC_TASKS:
            raise SystemExit(f"diagnostic task {task} is in the audited successes")
        if task not in manifests:
            manifests[task] = load_manifest(dataset_dir_for(task) / "manifest.json")
        online = {str(episode_id) for episode_id in manifests[task]["roles"]["online_eval"]}
        if str(row["episode_id"]) in online:
            raise SystemExit(f"{row['episode_id']} is an evaluation episode")
        payload = np.load(rollout_root / "unsteered" / task / f"{row['episode_id']}.npz", allow_pickle=False)
        windows = autonomous_windows(payload["executed"], payload["z"].astype(np.float32), int(row["n_steps"]))
        records.append(
            {
                "episode_id": str(row["episode_id"]),
                "task": task,
                "seed": int(row["seed"]),
                "split": str(row.get("split", "")),
                "n_steps": int(row["n_steps"]),
                "n_replans": int(row["n_replans"]),
                "windows": windows,
            }
        )
        by_task_ids[task].append(str(row["episode_id"]))
        print(f"windows {task} {row['episode_id']} {len(windows)}", flush=True)
    records.sort(key=lambda record: (record["task"], record["episode_id"]))
    arrays, provenance = stack_memory(records)
    bank_dir = results_dir() / "autonomous_continual_learning" / "banks"
    bank_path = bank_dir / "unsteered_success.npz"
    save_memory_arrays(
        bank_path,
        arrays,
        {
            "source": "unsteered successful VLA episodes",
            "prefix_steps": 5,
            "replan": 20,
            "excluded": "replans with fewer than five commands before termination",
            "not_used": ["expert labels", "one_shot", "steered rollouts"],
            "episodes": provenance,
            "n_success_episodes": len(provenance),
        },
    )
    lengths = {row["episode_id"]: int(row["n_steps"]) for row in provenance}
    autonomous_quality = _group_quality(
        arrays["episode_id"].tolist(),
        arrays["task_id"].tolist(),
        arrays["action_chunk"][:, :5, :4],
        arrays["z"].astype(np.float32),
        lengths,
    )
    expert_path = results_dir() / "general_task_benchmark" / "compressor_ema_cross_task" / "banks" / "shared_m50.npz"
    expert = np.load(expert_path, allow_pickle=False)
    expert_ids = _expert_ids(expert_path)
    expert_lengths = {}
    for task, episode_ids in expert_ids.items():
        manifest = manifests.get(task)
        if manifest is None and (dataset_dir_for(task) / "manifest.json").exists():
            manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        if manifest is None:
            continue
        for episode_id in episode_ids:
            record = manifest["episodes"].get(episode_id, {})
            if record.get("n_steps"):
                expert_lengths[episode_id] = int(record["n_steps"])
    expert_quality = _group_quality(
        [str(value) for value in expert["episode_id"].tolist()],
        [str(value) for value in expert["task_id"].tolist()],
        expert["action_chunk"][:, :5, :4],
        expert["z"].astype(np.float32),
        expert_lengths,
    )
    evaluation_ids = {}
    baselines = {}
    online_root = results_dir() / "general_task_benchmark" / "online"
    for task in EVAL_TASKS:
        manifest = manifests.get(task)
        if manifest is None:
            manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        chosen = select_episode_slice(list(manifest["roles"]["online_eval"]), 0, 30)
        evaluation_ids[task] = chosen
        published = {}
        for line in (online_root / task / "base.jsonl").read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                published[str(row["episode_id"])] = row
        missing = [episode_id for episode_id in chosen if episode_id not in published]
        if missing:
            raise SystemExit(f"{task} published baseline is missing {missing[:3]}")
        baselines[task] = [
            {
                "episode_id": episode_id,
                "success": bool(published[episode_id]["success"]),
                "n_steps": int(published[episode_id]["n_steps"]),
            }
            for episode_id in chosen
        ]
    for task, episode_ids in by_task_ids.items():
        by_task_ids[task] = sorted(set(episode_ids))
    plan = build_comparison_plan(
        eval_tasks=EVAL_TASKS,
        easy_tasks=EASY_TASKS,
        autonomous_ids=by_task_ids,
        expert_ids=expert_ids,
        evaluation_ids=evaluation_ids,
        baselines=baselines,
    )
    plan_path = bank_dir / "plan.json"
    quality_path = bank_dir / "quality.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    quality_path.write_text(json.dumps({"autonomous": autonomous_quality, "expert": expert_quality}, indent=2) + "\n")
    report = reports_dir() / "autonomous_continual_learning" / "expert_vs_autonomous_memory.md"
    write_expert_vs_autonomous_report(
        plan_path,
        quality_path,
        results_dir() / "autonomous_continual_learning" / "expert_vs_autonomous",
        report,
        results_dir() / "autonomous_continual_learning" / "diagnostic_unsteered" / "summary.json",
    )
    print(
        f"bank {bank_path} episodes {len(provenance)} windows {len(arrays['episode_id'])} "
        f"comparisons {len(plan['comparisons'])} unavailable {len(plan['unavailable'])}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
