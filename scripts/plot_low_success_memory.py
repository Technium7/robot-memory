#!/usr/bin/env python3
"""Success, retrieval cosine, and steering exponent against stored episodes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import reports_dir, results_dir  # noqa: E402


def main() -> int:
    summary_path = results_dir() / "general_task_benchmark" / "low_success_memory" / "summary.json"
    summary = json.loads(summary_path.read_text())
    tasks = []
    for row in summary["rows"]:
        if row["task"] not in tasks:
            tasks.append(row["task"])
    sizes = list(summary["sizes"])
    by_key = {(row["task"], int(row["memory_episodes"])): row for row in summary["rows"]}
    missing = [(task, size) for task in tasks for size in sizes if (task, size) not in by_key]
    if missing:
        raise SystemExit(f"summary is missing {missing[:4]}")
    figure, axes = plt.subplots(3, 1, figsize=(7.2, 8.6), sharex=True)
    metrics = (
        ("success_rate", "Success rate"),
        ("mean_cosine", "Cosine similarity"),
        ("mean_exponent", "Steering exponent"),
    )
    for task in tasks:
        label = task.removesuffix("-v3")
        xs = sizes
        for axis, (key, _title) in zip(axes, metrics, strict=True):
            ys = [float(by_key[(task, size)][key]) for size in xs]
            axis.plot(xs, ys, marker="o", linewidth=1.3, label=label)
    for axis, (_key, title) in zip(axes, metrics, strict=True):
        axis.set_ylabel(title)
        axis.set_xticks(sizes)
    axes[0].legend(frameon=False, ncol=2, fontsize=8)
    axes[0].set_ylim(0.0, 1.0)
    axes[2].set_ylim(0.0, 0.5)
    axes[-1].set_xlabel("Stored episodes")
    figure.suptitle("Low base-success tasks, new steering exponent")
    figure.tight_layout()
    path = reports_dir() / "general_task_benchmark" / "low_success_memory.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
