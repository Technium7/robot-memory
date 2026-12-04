#!/usr/bin/env python3
"""Unsteered rollouts for the eight diagnostic tasks.

Each task stops at 20 successes or 100 attempts. Seeds that appear in
``online_eval`` are not used. Expert demonstrations are not substituted, and
nothing is written into an evaluation split or the comparison bank.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.autonomous_memory import diagnostic_candidates  # noqa: E402
from robot_memory.heldout import DIAGNOSTIC_TASKS  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.policy_runtime import load_runtime  # noqa: E402
from robot_memory.rollout_state import append_jsonl, atomic_npz, done_ids  # noqa: E402
from robot_memory.tasks import dataset_dir_for, fingerprint_version_for  # noqa: E402
from eval_intent_retrieval import _silence_rollout_progress  # noqa: E402
from eval_kv_steering import _rollout  # noqa: E402
from collect_rollout_queries import _module  # noqa: E402

MAX_ATTEMPTS = 100
MAX_SUCCESSES = 20


def _output() -> Path:
    return results_dir() / "autonomous_continual_learning" / "diagnostic_unsteered"


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _attempts_to(rows: list[dict], target: int) -> int | None:
    seen = 0
    for index, row in enumerate(rows, start=1):
        if row.get("success"):
            seen += 1
            if seen == target:
                return index
    return None


def _task_summary(task: str, rows: list[dict], stopped: str) -> dict:
    successes = sum(bool(row.get("success")) for row in rows)
    return {
        "task": task,
        "attempts": len(rows),
        "successes": successes,
        "failures": len(rows) - successes,
        "attempts_to_1": _attempts_to(rows, 1),
        "attempts_to_5": _attempts_to(rows, 5),
        "attempts_to_20": _attempts_to(rows, MAX_SUCCESSES),
        "wall_seconds": float(sum(float(row.get("wall_seconds") or 0.0) for row in rows)),
        "stopped_because": stopped,
    }


def _write_summary(root: Path, tasks: list[str]) -> None:
    rows = []
    for task in tasks:
        recorded = _rows(root / task / "episodes.jsonl")
        if not recorded:
            continue
        successes = sum(bool(row.get("success")) for row in recorded)
        if successes >= MAX_SUCCESSES:
            stopped = "20 successes"
        elif len(recorded) >= MAX_ATTEMPTS:
            stopped = "100 attempts"
        else:
            stopped = "in progress"
        rows.append(_task_summary(task, recorded, stopped))
    payload = {"max_attempts": MAX_ATTEMPTS, "max_successes": MAX_SUCCESSES, "tasks": rows}
    (root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")


def _config() -> dict:
    import yaml

    return yaml.safe_load((ROOT / "configs" / "general_task_benchmark.yaml").read_text())


def main() -> int:
    _silence_rollout_progress()
    apply_default_env()
    output = _output()
    output.mkdir(parents=True, exist_ok=True)
    config = _config()
    for task in DIAGNOSTIC_TASKS:
        directory = output / task
        directory.mkdir(parents=True, exist_ok=True)
        summary_path = directory / "episodes.jsonl"
        recorded = _rows(summary_path)
        successes = sum(bool(row.get("success")) for row in recorded)
        if successes >= MAX_SUCCESSES or len(recorded) >= MAX_ATTEMPTS:
            print(f"complete {task} successes={successes} attempts={len(recorded)}", flush=True)
            _write_summary(output, list(DIAGNOSTIC_TASKS))
            continue
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        candidates = diagnostic_candidates(manifest, MAX_ATTEMPTS)
        online = {str(episode_id) for episode_id in manifest["roles"]["online_eval"]}
        if set(candidates) & online:
            raise SystemExit(f"{task} candidate overlaps online_eval")
        finished = done_ids(summary_path)
        runtime = load_runtime(task, config["policy"], "cuda")
        try:
            policy = runtime["policy"]
            if int(policy.config.chunk_size) != 50 or int(policy.model.config.num_steps) != 10:
                raise SystemExit(f"{task} expected chunk 50 and 10 flow steps")
            policy.config.n_action_steps = 20
            module = _module("cuda")
            from robot_memory.rollout_state import RolloutQueryTap

            tap = RolloutQueryTap(policy, runtime["env"], None, runtime["normalizer"], module, label=False, embed=True)
            for episode_id in candidates:
                recorded = _rows(summary_path)
                successes = sum(bool(row.get("success")) for row in recorded)
                if successes >= MAX_SUCCESSES or len(recorded) >= MAX_ATTEMPTS:
                    break
                if episode_id in finished and (directory / f"{episode_id}.npz").exists():
                    continue
                if episode_id in finished:
                    continue
                record = manifest["episodes"][episode_id]
                tap.records.clear()
                tap.install()
                try:
                    episode = _rollout(
                        runtime,
                        int(record["seed"]),
                        int(record["seed"]),
                        None,
                        expected_fingerprint=str(record["config_fingerprint"]),
                        fingerprint_version=int(
                            record.get("fingerprint_version")
                            or manifest.get("fingerprint_version")
                            or fingerprint_version_for(task)
                        ),
                        task=task,
                    )
                finally:
                    tap.uninstall()
                payload = tap.stacked()
                row = {
                    "episode_id": episode_id,
                    "task": task,
                    "seed": int(record["seed"]),
                    "split": "diagnostic_acquisition",
                    "mode": "unsteered",
                    "success": bool(episode["success"]),
                    "n_steps": int(episode["n_steps"]),
                    "n_replans": int(payload["executed"].shape[0]),
                    "wall_seconds": float(episode["wall_seconds"]),
                    "role": "not online_eval",
                }
                if row["success"]:
                    atomic_npz(directory / f"{episode_id}.npz", **payload)
                append_jsonl(summary_path, row)
                finished.add(episode_id)
                _write_summary(output, list(DIAGNOSTIC_TASKS))
                print(
                    f"diagnostic {task} {episode_id} success={row['success']} steps={row['n_steps']}",
                    flush=True,
                )
        finally:
            runtime["env"].close()
        _write_summary(output, list(DIAGNOSTIC_TASKS))
    print("DIAGNOSTIC_COLLECTION_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
