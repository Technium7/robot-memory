#!/usr/bin/env python3
"""Plots for the medium and high calibration-success memory-size sweeps."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import reports_dir, results_dir  # noqa: E402

TITLES = {
    "medium": "Medium calibration-success tasks, new steering exponent",
    "high": "Highest calibration-success tasks, new steering exponent",
}


def _rows_by_group(summary: dict) -> dict[str, list[str]]:
    groups = {}
    for name, rows in summary["groups"].items():
        groups[name] = [row["task"] for row in rows]
    return groups


def _require_complete(summary: dict, tasks: list[str]) -> dict[tuple[str, int], dict]:
    sizes = [int(size) for size in summary["sizes"]]
    by_key = {(row["task"], int(row["memory_episodes"])): row for row in summary["rows"]}
    missing = [(task, size) for task in tasks for size in sizes if (task, size) not in by_key]
    if missing:
        raise SystemExit(f"summary is missing {missing[:4]}")
    return by_key


def _curve(summary: dict, tasks: list[str], by_key: dict, title: str, path: Path) -> None:
    sizes = [int(size) for size in summary["sizes"]]
    figure, axes = plt.subplots(3, 1, figsize=(7.2, 8.6), sharex=True)
    metrics = (
        ("success_rate", "Success rate"),
        ("mean_cosine", "Cosine similarity"),
        ("mean_exponent", "Steering exponent"),
    )
    exponents = []
    for task in tasks:
        label = task.removesuffix("-v3")
        for axis, (key, _ylabel) in zip(axes, metrics, strict=True):
            ys = [float(by_key[(task, size)][key]) for size in sizes]
            axis.plot(sizes, ys, marker="o", linewidth=1.3, label=label)
            if key == "mean_exponent":
                exponents.extend(ys)
    for axis, (_key, ylabel) in zip(axes, metrics, strict=True):
        axis.set_ylabel(ylabel)
        axis.set_xticks(sizes)
    axes[0].legend(frameon=False, ncol=2, fontsize=8)
    axes[0].set_ylim(0.0, 1.0)
    high = max(exponents) if exponents else 0.5
    axes[2].set_ylim(0.0, max(0.6, min(2.6, high * 1.25)))
    axes[-1].set_xlabel("Stored episodes")
    figure.suptitle(title)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    print(path)


def _comparison(summary: dict, groups: dict[str, list[str]], by_key: dict, path: Path) -> None:
    published = {
        row["task"]: row
        for row in json.loads((results_dir() / "general_task_benchmark" / "summary.json").read_text())["tasks"]
    }
    figure, axes = plt.subplots(2, 1, figsize=(8.4, 7.2), sharey=True)
    for axis, (group, title) in zip(axes, (("medium", "Medium calibration success"), ("high", "Highest calibration success")), strict=True):
        tasks = groups[group]
        labels = [task.removesuffix("-v3") for task in tasks]
        old = [float(published[task]["steered_success_rate"]) for task in tasks]
        new = [float(by_key[(task, 300)]["success_rate"]) for task in tasks]
        positions = np.arange(len(tasks))
        width = 0.36
        axis.bar(positions - width / 2, old, width, label="published exponent", color="0.35")
        axis.bar(positions + width / 2, new, width, label="new exponent", color="tab:blue")
        axis.set_xticks(positions, labels, rotation=25, ha="right")
        axis.set_ylabel("Success rate")
        axis.set_ylim(0.0, 1.0)
        axis.set_title(title + ", 300 stored episodes")
        axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    print(path)


def write_plots(summary_path: Path) -> None:
    summary = json.loads(summary_path.read_text())
    groups = _rows_by_group(summary)
    tasks = [task for names in groups.values() for task in names]
    by_key = _require_complete(summary, tasks)
    reports = reports_dir() / "general_task_benchmark"
    _curve(summary, groups["medium"], by_key, TITLES["medium"], reports / "memory_size_medium.png")
    _curve(summary, groups["high"], by_key, TITLES["high"], reports / "memory_size_high.png")
    _comparison(summary, groups, by_key, reports / "memory_size_comparison.png")


def main() -> int:
    write_plots(results_dir() / "general_task_benchmark" / "memory_size_bands" / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
