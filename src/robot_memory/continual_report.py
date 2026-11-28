"""Text report for the few-shot memory screen.

Figures are written only after at least one evaluation episode exists.
The diagnostic tail and the task relationships are copied from the protocol
that was locked before the screen.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from robot_memory.continual import (
    ADDITIONAL_FEW_SHOT_TASKS,
    STRUCTURAL_FAMILIES,
    SCREEN_EPISODES,
    experiences_to_threshold,
    learning_curve_area,
    memory_storage_bytes,
    prior_contribution,
    related_sources,
    rescued_and_lost,
    source_fractions,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_few_shot_rows(root: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(root.glob("*/*/*/*/*/episodes.jsonl")):
        rows.extend(_read_jsonl(path))
    return rows


def _rate(rows: list[dict[str, Any]]) -> float | None:
    if not rows:
        return None
    return sum(bool(row["success"]) for row in rows) / len(rows)


def _paired(baseline: dict[str, bool], steered: dict[str, bool]) -> dict[str, int] | None:
    shared = [episode_id for episode_id in baseline if episode_id in steered]
    if not shared:
        return None
    return rescued_and_lost([baseline[episode_id] for episode_id in shared], [steered[episode_id] for episode_id in shared])


def _sources(rows: list[dict[str, Any]], task: str) -> dict[str, float | int | None]:
    selected = []
    retrieval = []
    planning = []
    for row in rows:
        for replan in row.get("replans") or []:
            source = replan.get("selected_source_task")
            if source:
                selected.append(str(source))
            if replan.get("retrieval_s") is not None:
                retrieval.append(float(replan["retrieval_s"]))
            if replan.get("planning_s") is not None:
                planning.append(float(replan["planning_s"]))
    fractions = source_fractions(selected, task)
    fractions["retrieval_median_s"] = None if not retrieval else float(sorted(retrieval)[len(retrieval) // 2])
    fractions["planning_median_s"] = None if not planning else float(sorted(planning)[len(planning) // 2])
    return fractions


def summarize_few_shot(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Group completed episodes by method, condition, task, size, and seed."""
    grouped: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            str(row.get("retrieval_method", row.get("arm"))),
            str(row.get("condition", "")),
            str(row["task"]),
            int(row.get("memory_size", 0)),
            int(row.get("acquisition_seed", 0)),
        )
        grouped[key].append(row)
    curves = []
    for key, episodes in sorted(grouped.items()):
        method, condition, task, size, seed = key
        lengths = [float(episode["n_steps"]) for episode in episodes]
        windows = [int(episode.get("n_memory_windows", 0)) for episode in episodes]
        curves.append(
            {
                "method": method,
                "condition": condition,
                "task": task,
                "size": size,
                "seed": seed,
                "n": len(episodes),
                "success": _rate(episodes),
                "mean_length": sum(lengths) / len(lengths),
                "n_windows": max(windows) if windows else 0,
                "storage_bytes": memory_storage_bytes(max(windows) if windows else 0),
                "sources": _sources(episodes, task),
                "flags": {str(episode["episode_id"]): bool(episode["success"]) for episode in episodes},
            }
        )
    return {"n_episodes": len(rows), "cells": curves}


def _cells(summary: dict[str, Any], **filters) -> list[dict[str, Any]]:
    chosen = []
    for cell in summary["cells"]:
        if all(cell.get(key) == value for key, value in filters.items()):
            chosen.append(cell)
    return chosen


def render_few_shot_report(summary: dict[str, Any], protocol: dict[str, Any] | None = None) -> str:
    """Markdown report. An empty screen states that no episodes were run."""
    families = ", ".join("{" + ", ".join(f"`{task}`" for task in family) + "}" for family in STRUCTURAL_FAMILIES)
    lines = [
        "# Few-shot memory scaling",
        "",
        "The VLA and the cross-task EMA compressor stay frozen. Target-task memories are nested prefixes of one seeded order drawn from the published successful-episode bank. Size 0 on the target-only curve is the unsteered policy. Size 0 on the shared curve is the cross-task bank with the target removed.",
        "",
        f"Diagnostic tasks stay on `online_eval[0:30]`. `online_eval[30:100]` is unused. Additional tasks, locked before this screen, are {', '.join(f'`{task}`' for task in ADDITIONAL_FEW_SHOT_TASKS)}.",
        "",
        "Predefined structural families, not transfer-selected: "
        + families
        + ". Among the additional tasks, these have no predefined related source: "
        + ", ".join(f"`{task}`" for task in ADDITIONAL_FEW_SHOT_TASKS if not related_sources(task))
        + ".",
        "",
        "Retrieval methods share replan 20. Bounded intention uses a visual shortlist of at most 50, five-step direction reranking, prefix 5, and memory weight 0.5. Short-prefix top-1 uses the same prefix and weight with cosine top-1. Original EMA is the historical full-chunk top-1 reference at weight 1 with the cosine-scaled exponent. A bank smaller than the shortlist uses every window. An empty bank is the unsteered policy.",
        "",
    ]
    if protocol:
        lines.append(
            f"Recorded protocol: {protocol.get('jobs', 0)} jobs, tasks {', '.join(protocol.get('tasks', [])) or 'none'}, "
            f"limit {protocol.get('limit', 'unknown')}."
        )
        lines.append("")
    if int(summary["n_episodes"]) == 0:
        lines.extend(
            [
                "No few-shot episodes have been recorded yet. The runner is `scripts/eval_few_shot_memory.py`. It resumes from `episodes.jsonl` and does not rewrite the published bank or checkpoint.",
                "",
            ]
        )
        return "\n".join(lines)
    lines.append(f"Completed evaluation episodes: {summary['n_episodes']}.")
    if summary["cells"] and all(int(cell["n"]) < SCREEN_EPISODES for cell in summary["cells"]):
        lines.append(
            "Every cell is still short of the 30-episode screen, so the rates below are not a result."
        )
    lines.append("")
    lines.append("| Method | Condition | Task | N | Seed | Episodes | Success | Mean length | Current-task retrieval | Prior retrieval |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for cell in summary["cells"]:
        current = cell["sources"]["current"]
        previous = cell["sources"]["previous"]
        lines.append(
            "| {method} | {condition} | `{task}` | {size} | {seed} | {n} | {success:.1%} | {mean_length:.1f} | {current} | {previous} |".format(
                current="—" if current is None else f"{current:.1%}",
                previous="—" if previous is None else f"{previous:.1%}",
                **cell,
            )
        )
    lines.extend(["", "## Target memory against the unsteered policy", ""])
    lines.extend(_comparison_lines(summary, "T", "B"))
    lines.extend(["", "## Previous-task memories", ""])
    lines.append("Prior contribution is shared-bank success minus target-only success at the same N, seed, and method. A negative value is retrieval interference.")
    lines.append("")
    lines.extend(_prior_lines(summary))
    return "\n".join(lines) + "\n"


def _baseline_cell(summary: dict[str, Any], task: str) -> dict[str, Any] | None:
    cells = _cells(summary, condition="B", task=task, size=0)
    return cells[0] if cells else None


def _comparison_lines(summary: dict[str, Any], condition: str, baseline_condition: str) -> list[str]:
    del baseline_condition
    lines = [
        "| Method | Task | N | Seed | Success | Baseline | Gain | Rescued | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    written = 0
    notes: list[str] = []
    tasks = sorted({cell["task"] for cell in summary["cells"] if cell["condition"] == condition})
    for task in tasks:
        baseline = _baseline_cell(summary, task)
        if baseline is None or baseline["success"] is None:
            continue
        for cell in _cells(summary, condition=condition, task=task):
            if cell["success"] is None:
                continue
            paired = _paired(baseline["flags"], cell["flags"])
            rescued = "—" if paired is None else str(paired["rescued"])
            lost = "—" if paired is None else str(paired["lost"])
            lines.append(
                f"| {cell['method']} | `{task}` | {cell['size']} | {cell['seed']} | {cell['success']:.1%} | "
                f"{baseline['success']:.1%} | {cell['success'] - baseline['success']:+.1%} | {rescued} | {lost} |"
            )
            written += 1
        for method in sorted({cell["method"] for cell in _cells(summary, condition=condition, task=task)}):
            for seed in sorted({cell["seed"] for cell in _cells(summary, condition=condition, task=task, method=method)}):
                points = sorted(
                    _cells(summary, condition=condition, task=task, method=method, seed=seed),
                    key=lambda cell: cell["size"],
                )
                curve = [{"size": 0, "success": baseline["success"]}, *points]
                if len(curve) < 2 or any(curve[index]["size"] >= curve[index + 1]["size"] for index in range(len(curve) - 1)):
                    continue
                area = learning_curve_area([point["size"] for point in curve], [float(point["success"]) for point in curve])
                threshold = experiences_to_threshold(
                    [int(point["size"]) for point in curve],
                    [float(point["success"]) for point in curve],
                    0.5,
                )
                notes.append(
                    f"Area under `{task}` {method} seed {seed}: {area:.3f}. "
                    f"First N at 50% success: {threshold['first_n']}. Sustained: {threshold['sustained']}."
                )
    if written == 0:
        return ["No paired target-memory rows yet."]
    return [*lines, "", *notes]


def _prior_lines(summary: dict[str, Any]) -> list[str]:
    lines = ["| Method | Task | N | Seed | Shared | Target only | Prior contribution |", "|---|---|---:|---:|---:|---:|---:|"]
    written = 0
    for shared in summary["cells"]:
        if shared["condition"] != "TC" or shared["success"] is None:
            continue
        target = _cells(
            summary,
            method=shared["method"],
            condition="T",
            task=shared["task"],
            size=shared["size"],
            seed=shared["seed"],
        )
        if not target or target[0]["success"] is None:
            continue
        delta = prior_contribution(float(shared["success"]), float(target[0]["success"]))
        lines.append(
            f"| {shared['method']} | `{shared['task']}` | {shared['size']} | {shared['seed']} | "
            f"{shared['success']:.1%} | {target[0]['success']:.1%} | {delta:+.1%} |"
        )
        written += 1
    if written == 0:
        return ["No paired shared-versus-target rows yet."]
    return lines


def write_few_shot_report(result_root: Path, report_path: Path) -> None:
    protocol_path = result_root / "protocol.json"
    protocol = json.loads(protocol_path.read_text()) if protocol_path.exists() else None
    summary = summarize_few_shot(load_few_shot_rows(result_root))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_few_shot_report(summary, protocol))
    if summary["n_episodes"]:
        _write_curve(summary, report_path.parent / "figures" / "few_shot_success.png")


def _write_curve(summary: dict[str, Any], path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7, 4))
    drawn = False
    tasks = sorted({cell["task"] for cell in summary["cells"] if cell["condition"] == "T"})
    for task in tasks:
        for method in sorted({cell["method"] for cell in _cells(summary, condition="T", task=task)}):
            points = _cells(summary, condition="T", task=task, method=method)
            by_size: dict[int, list[float]] = defaultdict(list)
            for point in points:
                if point["success"] is not None:
                    by_size[int(point["size"])].append(float(point["success"]))
            if not by_size:
                continue
            sizes = sorted(by_size)
            means = [sum(by_size[size]) / len(by_size[size]) for size in sizes]
            axis.plot(sizes, means, marker="o", label=f"{task} {method}")
            drawn = True
    if not drawn:
        plt.close(figure)
        return
    axis.set_xlabel("Successful target episodes")
    axis.set_ylabel("Success")
    axis.set_ylim(0, 1)
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
