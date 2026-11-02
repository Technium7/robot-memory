#!/usr/bin/env python3
"""Compare a local replication against the committed push-wall-v3 results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "baseline/push_wall_v3/seed_1000/episodes_10"
ORACLE = "oracle_steering/push_wall_v3/baseline_seed_1000"


def _rollouts(root: Path) -> dict[tuple, dict]:
    """Key every oracle rollout by stage, condition, scene, and noise."""
    oracle = root / ORACLE
    found = {}
    summary = json.loads((oracle / "summary.json").read_text())
    for rollout in summary["rollouts"]:
        found[("main", rollout["condition"], rollout["seed"], rollout["seed"])] = rollout
    for report in summary["failure_search"]:
        for rollout in report["steered"]:
            found[("search", rollout["condition"], rollout["seed"], rollout["torch_seed"])] = rollout
        for attempt in report["attempts"]:
            found[("attempt", "unsteered", report["env_seed"], attempt["torch_seed"])] = attempt
    compare = json.loads((oracle / "schedule_compare/summary.json").read_text())
    for episode in compare["episodes"]:
        for rollout in episode["rollouts"]:
            found[("schedule", rollout["condition"], rollout["seed"], rollout["torch_seed"])] = rollout
    cross = json.loads((oracle / "schedule_compare/episode4_demo_on_episode2/summary.json").read_text())
    for rollout in cross["rollouts"]:
        found[("cross", rollout["condition"], rollout["seed"], rollout["torch_seed"])] = rollout
    return found


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, default=ROOT / "results")
    parser.add_argument("--local", type=Path, default=ROOT / "results" / "kiran_wsl")
    args = parser.parse_args()

    failed = False

    def check(name: str, passed: bool, detail: str = "") -> None:
        nonlocal failed
        failed = failed or not passed
        print(f"{'PASS' if passed else 'FAIL'}  {name}{'  ' + detail if detail else ''}")

    reference = json.loads((args.reference / BASELINE / "eval_info.json").read_text())
    local = json.loads((args.local / BASELINE / "eval_info.json").read_text())
    expected = reference["per_task"][0]["metrics"]["successes"]
    measured = local["per_task"][0]["metrics"]["successes"]
    check("baseline episode outcomes", expected == measured, f"{sum(measured)}/{len(measured)} vs {sum(expected)}/{len(expected)}")
    probe = "scene_probe.json"
    check(
        "scene probe identical",
        (args.reference / BASELINE / probe).read_bytes() == (args.local / BASELINE / probe).read_bytes(),
    )
    for name in ("episode_2_seed_1002", "episode_4_seed_1004"):
        path = f"{ORACLE}/expert/{name}/actions.npy"
        check(f"expert actions identical, {name}", np.array_equal(np.load(args.reference / path), np.load(args.local / path)))

    expected_rollouts = _rollouts(args.reference)
    measured_rollouts = _rollouts(args.local)
    shared = sorted(set(expected_rollouts) & set(measured_rollouts), key=str)
    check("same oracle rollouts ran", set(expected_rollouts) == set(measured_rollouts), f"{len(shared)} shared")
    different = [key for key in shared if expected_rollouts[key]["success"] != measured_rollouts[key]["success"]]
    print(f"INFO  oracle outcomes matching: {len(shared) - len(different)}/{len(shared)}")
    for key in different:
        print(
            f"DIFF  {key}: reference success={expected_rollouts[key]['success']} "
            f"steps={expected_rollouts[key]['n_steps']}, "
            f"local success={measured_rollouts[key]['success']} steps={measured_rollouts[key]['n_steps']}"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
