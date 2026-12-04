#!/usr/bin/env python3
"""Summarize the memory-weight 1.0 clipped-action oracle factorial."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.heldout import DIAGNOSTIC_TASKS  # noqa: E402
from robot_memory.paths import reports_dir, results_dir  # noqa: E402
from robot_memory.transfer_stats import mcnemar_pvalue, paired_counts, task_bootstrap_macro  # noqa: E402

ARMS = ("ORR", "OCR", "ORC", "OCC", "OL2C")
LABELS = {
    "ORR": "Raw DTW, raw prior",
    "OCR": "Clipped DTW, raw prior",
    "ORC": "Raw DTW, clipped prior",
    "OCC": "Clipped DTW, clipped prior",
    "OL2C": "Clipped L2, clipped prior",
}


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _load(root: Path, arm: str) -> dict[str, list[dict]]:
    loaded = {}
    for task in DIAGNOSTIC_TASKS:
        rows = _rows(root / arm / task / "episodes.jsonl")
        if rows:
            loaded[task] = rows
    return loaded


def _complete(tasks: dict[str, list[dict]]) -> bool:
    return all(task in tasks and len(tasks[task]) == 30 for task in DIAGNOSTIC_TASKS)


def _pair(reference: dict[str, list[dict]], other: dict[str, list[dict]]):
    base = []
    steered = []
    for task in DIAGNOSTIC_TASKS:
        by_id = {row["episode_id"]: row for row in other[task]}
        left = []
        right = []
        for row in reference[task]:
            match = by_id[row["episode_id"]]
            left.append(bool(row["success"]))
            right.append(bool(match["success"]))
        base.append(left)
        steered.append(right)
    return base, steered


def _mean_distance(tasks: dict[str, list[dict]]) -> float:
    values = [
        float(replan["dtw"])
        for episodes in tasks.values()
        for episode in episodes
        for replan in episode.get("replans", [])
        if replan.get("dtw") is not None
    ]
    return sum(values) / len(values)


def main() -> int:
    root = results_dir() / "clipped_action_memory" / "oracle_weight1"
    reference_root = results_dir() / "cross_task_smoothness"
    baseline = _load(reference_root, "B20")
    if not _complete(baseline):
        raise SystemExit(f"baseline B20 is incomplete under {reference_root}")
    loaded = {arm: _load(root, arm) for arm in ARMS}
    pending = [arm for arm, tasks in loaded.items() if not _complete(tasks)]
    if pending:
        counts = {arm: sum(len(rows) for rows in tasks.values()) for arm, tasks in loaded.items()}
        print(f"waiting for {pending}: {counts}")
        return 2
    lines = [
        "# Oracle distance and steering-prior ablation",
        "",
        "Development episodes `[0:30]`, memory weight 1.0, replan 20, steering prefix 5, horizon 50, and 10 flow steps. The global oracle selects an existing memory. The live expert action is never executed. O-RR uses the original raw normalized commands for both the distance and the steering prior.",
        "",
        "Paired counts use the published unsteered B20 baseline on the same seeds.",
        "",
        "| ID | Distance | Prior | Success | 95% CI | Rescued | Lost | McNemar p | Mean steps | Mean distance |",
        "|---|---|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    per_task = ["", "## Per-task success", "", "| Task | B20 | " + " | ".join(ARMS) + " |", "|---|---:|" + "---:|" * len(ARMS)]
    base_counts = {task: sum(bool(row["success"]) for row in baseline[task]) for task in DIAGNOSTIC_TASKS}
    arm_counts = {}
    for arm in ARMS:
        base, steered = _pair(baseline, loaded[arm])
        flat_base = [value for rows in base for value in rows]
        flat_other = [value for rows in steered for value in rows]
        counts = paired_counts(flat_base, flat_other)
        interval = task_bootstrap_macro(steered, draws=2000, seed=0)
        macro = sum(sum(rows) / len(rows) for rows in steered) / len(steered)
        steps = [
            float(match["n_steps"])
            for task in DIAGNOSTIC_TASKS
            for row in baseline[task]
            for match in [next(item for item in loaded[arm][task] if item["episode_id"] == row["episode_id"])]
        ]
        arm_counts[arm] = {task: sum(bool(row["success"]) for row in loaded[arm][task]) for task in DIAGNOSTIC_TASKS}
        lines.append(
            f"| {arm} | {LABELS[arm].split(', ')[0]} | {LABELS[arm].split(', ')[1]} | {macro:.1%} | "
            f"{interval['ci_low']:.1%}–{interval['ci_high']:.1%} | {counts['rescued']} | {counts['lost']} | "
            f"{mcnemar_pvalue(counts['rescued'], counts['lost']):.3g} | {sum(steps) / len(steps):.0f} | {_mean_distance(loaded[arm]):.3f} |"
        )
    for task in DIAGNOSTIC_TASKS:
        cells = " | ".join(f"{arm_counts[arm][task]}/30" for arm in ARMS)
        per_task.append(f"| {task} | {base_counts[task]}/30 | {cells} |")
    lines.extend(per_task)
    lines.extend(
        [
            "",
            "O-CR changes only the retrieval metric. O-RC changes only the steering prior. O-CC uses clipped commands for both. O-L2C replaces DTW with time-aligned squared L2 on the clipped normalized command. Mean distance is the episode-pooled retrieval distance in that arm's own units, so L2 is not comparable to DTW.",
            "",
        ]
    )
    destination = reports_dir() / "clipped_action_memory" / "oracle_distance_ablation.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n")
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
