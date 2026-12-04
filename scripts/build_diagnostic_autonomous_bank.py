#!/usr/bin/env python3
"""Memory bank from the unsteered diagnostic successes.

These episodes stay out of the source-task comparison. Evaluation ids are
``online_eval[0:30]`` and are checked against the bank.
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
    autonomous_windows,
    build_comparison_plan,
    memory_quality,
    save_memory_arrays,
    stack_memory,
)
from robot_memory.heldout import DIAGNOSTIC_TASKS  # noqa: E402
from robot_memory.intent_retrieval import select_episode_slice  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402


def _expert_ids() -> dict[str, list[str]]:
    path = results_dir() / "general_task_benchmark" / "compressor_ema_cross_task" / "banks" / "shared_m50.npz"
    data = np.load(path, allow_pickle=False)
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


def main() -> int:
    apply_default_env()
    root = results_dir() / "autonomous_continual_learning" / "diagnostic_unsteered"
    records = []
    by_task: dict[str, list[str]] = defaultdict(list)
    for task in DIAGNOSTIC_TASKS:
        summary = root / task / "episodes.jsonl"
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        online = {str(episode_id) for episode_id in manifest["roles"]["online_eval"]}
        for line in summary.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get("success"):
                continue
            episode_id = str(row["episode_id"])
            if episode_id in online:
                raise SystemExit(f"{episode_id} overlaps online_eval")
            payload = np.load(root / task / f"{episode_id}.npz", allow_pickle=False)
            windows = autonomous_windows(payload["executed"], payload["z"].astype(np.float32), int(row["n_steps"]))
            records.append(
                {
                    "episode_id": episode_id,
                    "task": task,
                    "seed": int(row["seed"]),
                    "split": "diagnostic_acquisition",
                    "n_steps": int(row["n_steps"]),
                    "n_replans": int(row["n_replans"]),
                    "windows": windows,
                }
            )
            by_task[task].append(episode_id)
    records.sort(key=lambda record: (record["task"], record["episode_id"]))
    arrays, provenance = stack_memory(records)
    bank_dir = results_dir() / "autonomous_continual_learning" / "banks"
    save_memory_arrays(
        bank_dir / "diagnostic_success.npz",
        arrays,
        {
            "source": "unsteered diagnostic successes",
            "prefix_steps": 5,
            "replan": 20,
            "episodes": provenance,
            "n_success_episodes": len(provenance),
            "not_in_source_comparison": True,
        },
    )
    evaluation = {}
    baselines = {}
    online_root = results_dir() / "general_task_benchmark" / "online"
    for task in DIAGNOSTIC_TASKS:
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        chosen = select_episode_slice(list(manifest["roles"]["online_eval"]), 0, 30)
        evaluation[task] = chosen
        published = {}
        for line in (online_root / task / "base.jsonl").read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                published[str(row["episode_id"])] = row
        baselines[task] = [
            {"episode_id": episode_id, "success": bool(published[episode_id]["success"]), "n_steps": int(published[episode_id]["n_steps"])}
            for episode_id in chosen
        ]
    plan = build_comparison_plan(
        eval_tasks=DIAGNOSTIC_TASKS,
        easy_tasks=(),
        diagnostic_tasks=(),
        autonomous_ids={task: sorted(set(ids)) for task, ids in by_task.items()},
        expert_ids=_expert_ids(),
        evaluation_ids=evaluation,
        baselines=baselines,
    )
    plan["protocol"]["cohort"] = "diagnostic"
    plan["protocol"]["closed_loop"] = False
    (bank_dir / "diagnostic_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    lengths = {row["episode_id"]: int(row["n_steps"]) for row in provenance}
    from collections import defaultdict as _dd

    def _group(episode_ids, task_ids, commands, embeddings, lengths_by_episode):
        grouped = _dd(list)
        counts = _dd(lambda: _dd(int))
        for index, (task, episode_id) in enumerate(zip(task_ids, episode_ids, strict=True)):
            grouped[str(task)].append(index)
            counts[str(task)][str(episode_id)] += 1
        quality = {}
        for task, indices in grouped.items():
            if task not in DIAGNOSTIC_TASKS:
                continue
            per_episode = list(counts[task].values())
            episode_lengths = [lengths_by_episode[episode_id] for episode_id in counts[task] if episode_id in lengths_by_episode]
            quality[task] = memory_quality(
                commands[indices],
                embeddings[indices],
                episode_lengths if len(episode_lengths) == len(per_episode) else [],
                per_episode,
            )
        return quality

    autonomous_quality = _group(
        arrays["episode_id"].tolist(),
        arrays["task_id"].tolist(),
        arrays["action_chunk"][:, :5, :4],
        arrays["z"].astype(np.float32),
        lengths,
    )
    expert_path = results_dir() / "general_task_benchmark" / "compressor_ema_cross_task" / "banks" / "shared_m50.npz"
    expert = np.load(expert_path, allow_pickle=False)
    expert_quality = _group(
        [str(value) for value in expert["episode_id"].tolist()],
        [str(value) for value in expert["task_id"].tolist()],
        expert["action_chunk"][:, :5, :4],
        expert["z"].astype(np.float32),
        {},
    )
    (bank_dir / "diagnostic_quality.json").write_text(
        json.dumps({"autonomous": autonomous_quality, "expert": {task: expert_quality[task] for task in DIAGNOSTIC_TASKS}}, indent=2) + "\n"
    )
    print(
        f"diagnostic bank episodes {len(provenance)} windows {len(arrays['episode_id'])} "
        f"comparisons {len(plan['comparisons'])}",
        flush=True,
    )
    for record in plan["comparisons"]:
        print(f"{record['task']} successes {record['n_autonomous_episodes']} subsets {record['n_subsets']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
