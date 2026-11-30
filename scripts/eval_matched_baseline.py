#!/usr/bin/env python3
"""Unsteered replan-20 baseline on the memory comparison's evaluation episodes.

The historical ``general_task_benchmark/online/*/base.jsonl`` rows were collected
without overriding ``n_action_steps``, so they use the SmolVLA default of 50.
This runner uses the same rollout, seeds, fingerprints, and replan 20 as the
expert and autonomous K3 evaluations. An empty K3 bank is that unsteered arm.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.continual import retrieval_arm  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.policy_runtime import load_runtime  # noqa: E402
from robot_memory.rollout_state import append_jsonl  # noqa: E402
from robot_memory.tasks import dataset_dir_for, fingerprint_version_for  # noqa: E402
from eval_cross_task_smoothness import _UnsteeredTap, _silence_rollout_progress  # noqa: E402
from eval_kv_steering import _rollout  # noqa: E402


def _done(path: Path) -> dict[str, dict]:
    found = {}
    if not path.exists():
        return found
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        found[str(row["episode_id"])] = row
    return found


def _roll(runtime, task: str, record: dict, manifest: dict, *, tap) -> dict:
    policy = runtime["policy"]
    policy.config.n_action_steps = 20
    if tap is not None:
        tap.install()
    try:
        return _rollout(
            runtime,
            int(record["seed"]),
            int(record["seed"]),
            None,
            expected_fingerprint=str(record["config_fingerprint"]),
            fingerprint_version=int(
                record.get("fingerprint_version") or manifest.get("fingerprint_version") or fingerprint_version_for(task)
            ),
            task=task,
        )
    finally:
        if tap is not None:
            tap.uninstall()


def _b20(task: str) -> dict[str, dict]:
    path = results_dir() / "broad_cross_task_evaluation" / "stage_a1" / "B20" / task / "episodes.jsonl"
    return _done(path)


def main() -> int:
    _silence_rollout_progress()
    import argparse
    import yaml

    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--verify-empty-bank", action="store_true")
    parser.add_argument("--compare-b20", action="store_true")
    parser.add_argument("--write-report", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    apply_default_env()
    empty = retrieval_arm("K3", 0)
    if empty["kind"] != "base" or int(empty["replan"]) != 20 or float(empty["memory_scale"]) != 0.0 or int(empty["prefix"]) != 0:
        raise SystemExit(f"an empty K3 bank is not the unsteered replan-20 arm: {empty}")
    plan = json.loads((results_dir() / "autonomous_continual_learning" / "banks" / "plan.json").read_text())
    wanted = list(args.tasks) if args.tasks else [
        row["task"] for row in list(plan["comparisons"]) + list(plan["unavailable"]) if row.get("evaluation_episodes")
    ]
    by_task = {row["task"]: row for row in plan["comparisons"]}
    by_task.update({row["task"]: row for row in plan["unavailable"]})
    config = yaml.safe_load((ROOT / "configs" / "general_task_benchmark.yaml").read_text())
    output = results_dir() / "autonomous_continual_learning" / "matched_baseline"
    output.mkdir(parents=True, exist_ok=True)
    mismatches = []
    for task in wanted:
        record = by_task.get(task)
        if record is None or not record.get("evaluation_episodes"):
            raise SystemExit(f"{task} has no evaluation episode list in the comparison plan")
        episode_ids = list(record["evaluation_episodes"])[: int(args.limit)]
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        directory = output / task
        directory.mkdir(parents=True, exist_ok=True)
        summary = directory / "episodes.jsonl"
        done = _done(summary)
        runtime = load_runtime(task, config["policy"], args.device)
        try:
            policy = runtime["policy"]
            default_steps = int(policy.config.n_action_steps)
            if int(policy.config.chunk_size) != 50 or int(policy.model.config.num_steps) != 10:
                raise SystemExit(f"{task} expected chunk 50 and 10 flow steps")
            print(f"{task} default n_action_steps={default_steps}; evaluation uses 20", flush=True)
            if args.verify_empty_bank and episode_ids:
                first = manifest["episodes"][episode_ids[0]]
                bare = _roll(runtime, task, first, manifest, tap=None)
                tapped = _roll(runtime, task, first, manifest, tap=_UnsteeredTap(policy))
                if bool(bare["success"]) != bool(tapped["success"]):
                    raise SystemExit(
                        f"empty-bank tap changed the success of {episode_ids[0]}: "
                        f"bare {bare['success']} tap {tapped['success']}"
                    )
                print(
                    f"empty-bank {task} {episode_ids[0]} success={bool(bare['success'])} "
                    f"steps bare={int(bare['n_steps'])} tap={int(tapped['n_steps'])}",
                    flush=True,
                )
            published = _b20(task) if args.compare_b20 else {}
            for episode_id in episode_ids:
                episode_record = manifest["episodes"][episode_id]
                if episode_id not in done:
                    episode = _roll(runtime, task, episode_record, manifest, tap=None)
                    row = {
                        "episode_id": episode_id,
                        "task": task,
                        "success": bool(episode["success"]),
                        "n_steps": int(episode["n_steps"]),
                        "wall_seconds": float(episode["wall_seconds"]),
                        "seed": int(episode_record["seed"]),
                        "flow_seed": int(episode_record["seed"]),
                        "replan": 20,
                        "method": "unsteered",
                        "config_fingerprint": str(episode_record["config_fingerprint"]),
                    }
                    append_jsonl(summary, row)
                    done[episode_id] = row
                    print(
                        f"baseline {task} {episode_id} success={row['success']} steps={row['n_steps']}",
                        flush=True,
                    )
                if published:
                    reference = published.get(episode_id)
                    current = done[episode_id]
                    if reference is None:
                        mismatches.append(f"{episode_id} missing from B20")
                    elif bool(reference["success"]) != bool(current["success"]):
                        mismatches.append(
                            f"{episode_id} rerun success={current['success']} B20 success={reference['success']}"
                        )
        finally:
            runtime["env"].close()
    if args.compare_b20:
        print(f"B20 success disagreements {len(mismatches)}", flush=True)
        for row in mismatches:
            print(row, flush=True)
    if args.write_report:
        from robot_memory.autonomous_memory import write_expert_vs_autonomous_report
        from robot_memory.paths import reports_dir

        root = results_dir() / "autonomous_continual_learning"
        write_expert_vs_autonomous_report(
            root / "banks" / "plan.json",
            root / "banks" / "quality.json",
            root / "expert_vs_autonomous",
            reports_dir() / "autonomous_continual_learning" / "expert_vs_autonomous_memory.md",
            root / "diagnostic_unsteered" / "summary.json",
            matched_baseline=output,
            adopt_matched_baseline=True,
        )
    print("MATCHED_BASELINE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
