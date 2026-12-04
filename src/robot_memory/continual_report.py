"""Text report for the few-shot memory screen.

Figures are written only after at least one evaluation episode exists.
The diagnostic tail and the task relationships are copied from the protocol
that was locked before the screen.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from robot_memory.continual import (
    ADDITIONAL_FEW_SHOT_TASKS,
    ADAPTIVE_SHORTLIST_METHODS,
    FIXED_SHORTLIST_METHODS,
    SCREEN_EPISODES,
    SIMILARITY_SHORTLIST_METHODS,
    STRUCTURAL_FAMILIES,
    diagnostic_tasks,
    experiences_to_threshold,
    learning_curve_area,
    memory_storage_bytes,
    prior_contribution,
    related_sources,
    rescued_and_lost,
    retrieval_switching,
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


_FIXED_METHODS = ("K1", "K3", "K5", "K10", "K20", "K50")
_SCREEN_SIZES = (1, 5, 20)
_FOCUS_TASKS = ("pick-place-wall-v3", "hand-insert-v3")


def _with_published_k50(
    rows: list[dict[str, Any]], conditions: Sequence[str] = ("T",)
) -> list[dict[str, Any]]:
    """Label published top-50 rows as K50 without copying them on disk."""
    accepted = {str(condition) for condition in conditions}
    explicit = {
        (
            str(row["task"]),
            str(row.get("condition")),
            int(row.get("memory_size", 0)),
            int(row.get("acquisition_seed", 0)),
            str(row["episode_id"]),
        )
        for row in rows
        if row.get("retrieval_method") == "K50" and str(row.get("condition")) in accepted
    }
    aliased = []
    for row in rows:
        if row.get("retrieval_method") != "bounded_intention" or str(row.get("condition")) not in accepted:
            aliased.append(row)
            continue
        key = (
            str(row["task"]),
            str(row.get("condition")),
            int(row.get("memory_size", 0)),
            int(row.get("acquisition_seed", 0)),
            str(row["episode_id"]),
        )
        if key in explicit:
            continue
        copied = dict(row)
        copied["retrieval_method"] = "K50"
        copied["published_k50"] = True
        aliased.append(copied)
    return aliased


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _fmt(value: float | None, digits: str = ".1%") -> str:
    if value is None:
        return "—"
    return format(value, digits)


def _replan_number(replan: dict[str, Any], row: dict[str, Any], key: str) -> float | None:
    if key == "shortlist_size":
        value = replan.get("shortlist_size")
        if value is None:
            value = replan.get("candidate_m")
        return None if value is None else float(value)
    if key == "n_eligible":
        value = replan.get("n_eligible")
        if value is None:
            value = row.get("n_memory_windows")
        return None if value is None else float(value)
    if key == "cosine_gap":
        if replan.get("cosine_gap") is not None:
            return float(replan["cosine_gap"])
        top = replan.get("top1_cosine")
        selected = replan.get("selected_cosine")
        if top is None or selected is None:
            return None
        return float(top) - float(selected)
    if key == "selected_prefix_rank":
        value = replan.get("selected_prefix_rank")
        if value is None:
            value = replan.get("selected_rank")
        return None if value is None else float(value)
    value = replan.get(key)
    return None if value is None else float(value)


def _retrieval_summary(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    collected: dict[str, list[float]] = defaultdict(list)
    switches = []
    for row in rows:
        replans = row.get("replans") or []
        identities = []
        eligible = []
        shortlisted = []
        for replan in replans:
            if replan.get("selected_episode_id"):
                identities.append(str(replan["selected_episode_id"]))
            for key in (
                "shortlist_size",
                "shortlist_size_uncapped",
                "n_eligible",
                "selected_prefix_rank",
                "selected_cosine",
                "selected_direction",
                "cosine_gap",
                "disagreement",
                "retrieval_s",
                "planning_s",
            ):
                value = _replan_number(replan, row, key)
                if value is not None:
                    collected[key].append(value)
            size = _replan_number(replan, row, "shortlist_size")
            pool = _replan_number(replan, row, "n_eligible")
            if size is not None and pool:
                eligible.append(size / pool)
            uncapped = _replan_number(replan, row, "shortlist_size_uncapped")
            if uncapped is not None:
                shortlisted.append(uncapped)
        if len(identities) >= 2:
            switches.append(retrieval_switching(identities))
    summary = {key: _mean(values) for key, values in collected.items()}
    summary["shortlist_fraction"] = _mean(eligible)
    summary["switching"] = _mean(switches)
    summary["uncapped_shortlist"] = _mean(shortlisted)
    return summary


def _complete_cells(
    cells: list[dict[str, Any]],
    method: str,
    size: int,
    tasks: Sequence[str],
    condition: str = "T",
) -> list[dict[str, Any]]:
    chosen = []
    for task in tasks:
        matches = [
            cell
            for cell in cells
            if cell["method"] == method
            and cell["condition"] == condition
            and cell["size"] == size
            and cell["seed"] == 0
            and cell["task"] == task
        ]
        if len(matches) == 1 and int(matches[0]["n"]) >= SCREEN_EPISODES and matches[0]["success"] is not None:
            chosen.append(matches[0])
    return chosen


def _macro_line(cells: list[dict[str, Any]], method: str, tasks: Sequence[str]) -> tuple[str, str]:
    rates = []
    progress = []
    for size in _SCREEN_SIZES:
        complete = _complete_cells(cells, method, size, tasks)
        if len(complete) == len(tasks):
            rates.append(_fmt(sum(float(cell["success"]) for cell in complete) / len(complete)))
        else:
            episodes = sum(
                int(cell["n"])
                for cell in cells
                if cell["method"] == method
                and cell["condition"] == "T"
                and cell["size"] == size
                and cell["seed"] == 0
                and cell["task"] in set(tasks)
            )
            rates.append("—")
            progress.append(f"N={size}: {episodes}/{len(tasks) * SCREEN_EPISODES}")
    note = "" if not progress else f"{method}: " + "; ".join(progress)
    return f"| {method} | {rates[0]} | {rates[1]} | {rates[2]} |", note


def render_small_bank_report(rows: list[dict[str, Any]]) -> str:
    """Target-only shortlist comparison. Partial cells are not reported as results."""
    tasks = list(diagnostic_tasks())
    aliased = _with_published_k50(rows)
    summary = summarize_few_shot(aliased)
    cells = summary["cells"]
    lines = [
        "# Small-bank retrieval",
        "",
        "The fixed top-50 shortlist was built for a large cross-task bank. On a target-only bank of one or a few episodes it can contain most of the eligible windows, so five-step direction reranking can override the learned prefix. This screen tests that account on the eight diagnostic tasks.",
        "",
        "Target-only memory, acquisition seed 0, `online_eval[0:30]`. The same 30 development episodes are used for every shortlist. `online_eval[30:60]` is the earlier cross-task validation split. `online_eval[60:100]` stays unused. K50 is the published bounded-intention target-only run and is not repeated. K1 uses cosine top-1 with the same prefix of 5 and memory weight 0.5 as the reranked shortlists.",
        "",
        "The historical EMA reference is separate: cosine top-1, full-chunk steering, memory weight 1, and the cosine-scaled exponent. Replan stays 20. It changes retrieval and steering together.",
        "",
        "A cell is a result only when all eight tasks have 30 episodes. A dash is an unfinished cell, not a success rate.",
        "",
        "## Fixed shortlists",
        "",
        "| Method | N=1 | N=5 | N=20 |",
        "|---|---:|---:|---:|",
    ]
    unfinished = []
    for method in _FIXED_METHODS:
        row, note = _macro_line(cells, method, tasks)
        lines.append(row)
        if note:
            unfinished.append(note)
    if unfinished:
        lines.extend(["", "Unfinished fixed-shortlist cells: " + ". ".join(unfinished) + "."])
    lines.extend(["", "## Pick-place-wall and hand-insert", ""])
    lines.append("| Method | Task | N | Episodes | Success | Shortlist | Fraction of bank | Prefix rank | Cosine gap | Direction |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    focus_rows = 0
    for method in _FIXED_METHODS:
        for task in _FOCUS_TASKS:
            for size in _SCREEN_SIZES:
                matches = [
                    cell
                    for cell in cells
                    if cell["method"] == method
                    and cell["task"] == task
                    and cell["size"] == size
                    and cell["seed"] == 0
                    and cell["condition"] == "T"
                ]
                if not matches:
                    continue
                cell = matches[0]
                raw = [
                    row
                    for row in aliased
                    if row.get("retrieval_method") == method
                    and row.get("condition") == "T"
                    and row["task"] == task
                    and int(row.get("memory_size", 0)) == size
                    and int(row.get("acquisition_seed", 0)) == 0
                ]
                stats = _retrieval_summary(raw)
                success = "—" if int(cell["n"]) < SCREEN_EPISODES or cell["success"] is None else f"{cell['success']:.1%}"
                lines.append(
                    f"| {method} | `{task}` | {size} | {cell['n']} | {success} | "
                    f"{_fmt(stats.get('shortlist_size'), '.1f')} | {_fmt(stats.get('shortlist_fraction'))} | "
                    f"{_fmt(stats.get('selected_prefix_rank'), '.2f')} | {_fmt(stats.get('cosine_gap'), '.3f')} | "
                    f"{_fmt(stats.get('selected_direction'), '.3f')} |"
                )
                focus_rows += 1
    if focus_rows == 0:
        lines.append("| — | — | — | 0 | — | — | — | — | — | — |")
    lines.extend(
        [
            "",
            "Prefix rank is the selected memory's place in the cosine order. Rank 1 is the best prefix match. Cosine gap is the best prefix cosine minus the selected cosine. A large gap at a high shortlist fraction means direction reranking overrode the prefix.",
            "",
            "## Retrieval diagnostics",
            "",
            "Means are over replans in completed cells only.",
            "",
            "| Method | N | Eligible windows | Shortlist | Fraction | Prefix rank | Selected cosine | Cosine gap | Direction | Disagreement | Switching | Retrieval ms | Planning ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    diagnostic_rows = 0
    for method in _FIXED_METHODS:
        for size in _SCREEN_SIZES:
            complete = _complete_cells(cells, method, size, tasks)
            if len(complete) != len(tasks):
                continue
            raw = [
                row
                for row in aliased
                if row.get("retrieval_method") == method
                and row.get("condition") == "T"
                and int(row.get("memory_size", 0)) == size
                and int(row.get("acquisition_seed", 0)) == 0
                and row["task"] in tasks
            ]
            stats = _retrieval_summary(raw)
            lines.append(
                f"| {method} | {size} | {_fmt(stats.get('n_eligible'), '.1f')} | {_fmt(stats.get('shortlist_size'), '.1f')} | "
                f"{_fmt(stats.get('shortlist_fraction'))} | {_fmt(stats.get('selected_prefix_rank'), '.2f')} | "
                f"{_fmt(stats.get('selected_cosine'), '.3f')} | {_fmt(stats.get('cosine_gap'), '.3f')} | "
                f"{_fmt(stats.get('selected_direction'), '.3f')} | {_fmt(stats.get('disagreement'), '.3f')} | "
                f"{_fmt(stats.get('switching'))} | {_fmt(None if stats.get('retrieval_s') is None else stats['retrieval_s'] * 1000, '.2f')} | "
                f"{_fmt(None if stats.get('planning_s') is None else stats['planning_s'] * 1000, '.1f')} |"
            )
            diagnostic_rows += 1
    if diagnostic_rows == 0:
        lines.append("| — | — | — | — | — | — | — | — | — | — | — | — | — |")
        lines.append("")
        lines.append("No fixed shortlist has finished all eight tasks.")
    lines.extend(["", "## Historical full-chunk EMA", ""])
    lines.append("This row is not a controlled shortlist comparison. Steering width and weight change with the retriever.")
    lines.append("")
    lines.append("| Method | N=1 | N=5 | N=20 |")
    lines.append("|---|---:|---:|---:|")
    history, history_note = _macro_line(cells, "original_ema", tasks)
    lines.append(history)
    if history_note:
        lines.extend(["", history_note + "."])
    lines.extend(
        [
            "",
            "Stage B, the prior-budget matrix, and sequential acquisition have not been started. The retrieval configuration for those runs stays unfrozen until this screen finishes.",
            "",
        ]
    )
    return "\n".join(lines)


def render_adaptive_shortlist_report(rows: list[dict[str, Any]]) -> str:
    """Adaptive and similarity-constrained shortlists. Logged sizes come before any reading of the thresholds."""
    tasks = list(diagnostic_tasks())
    summary = summarize_few_shot(rows)
    cells = summary["cells"]
    lines = [
        "# Adaptive and similarity-constrained shortlists",
        "",
        "Adaptive size is `min(50, max(1, ceil(rho * N_w)))`. The similarity shortlist keeps windows within `delta` of the best prefix cosine, always keeps that best window, and caps the list at 50. Both then use the same five-step direction reranking, prefix 5, and memory weight 0.5.",
        "",
        "Prefix cosines are tightly concentrated, so the logged shortlist size is the measurement that says whether a threshold actually filtered the bank. A dash means the cell is unfinished.",
        "",
        "## Adaptive fraction",
        "",
        "| Method | rho | N=1 | N=5 | N=20 |",
        "|---|---:|---:|---:|---:|",
    ]
    for method, rho in ADAPTIVE_SHORTLIST_METHODS.items():
        row, _note = _macro_line(cells, method, tasks)
        rates = row.split("|")
        lines.append(f"| {method} | {rho:g} | {rates[2].strip()} | {rates[3].strip()} | {rates[4].strip()} |")
    lines.extend(["", "## Similarity band", "", "| Method | delta | N=1 | N=5 | N=20 |", "|---|---:|---:|---:|---:|"])
    for method, delta in SIMILARITY_SHORTLIST_METHODS.items():
        row, _note = _macro_line(cells, method, tasks)
        rates = row.split("|")
        lines.append(f"| {method} | {delta:g} | {rates[2].strip()} | {rates[3].strip()} | {rates[4].strip()} |")
    lines.extend(
        [
            "",
            "## Logged shortlist sizes",
            "",
            "Uncapped size is the number of windows inside the similarity band before the cap of 50. Adaptive methods have no separate cap count; their shortlist is the formula.",
            "",
            "| Method | N | Eligible | Shortlist | Uncapped | Fraction |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    logged = 0
    for method in (*ADAPTIVE_SHORTLIST_METHODS, *SIMILARITY_SHORTLIST_METHODS):
        for size in _SCREEN_SIZES:
            complete = _complete_cells(cells, method, size, tasks)
            if len(complete) != len(tasks):
                continue
            raw = [
                row
                for row in rows
                if row.get("retrieval_method") == method
                and row.get("condition") == "T"
                and int(row.get("memory_size", 0)) == size
                and int(row.get("acquisition_seed", 0)) == 0
                and row["task"] in set(tasks)
            ]
            stats = _retrieval_summary(raw)
            lines.append(
                f"| {method} | {size} | {_fmt(stats.get('n_eligible'), '.1f')} | {_fmt(stats.get('shortlist_size'), '.1f')} | "
                f"{_fmt(stats.get('uncapped_shortlist'), '.1f')} | {_fmt(stats.get('shortlist_fraction'))} |"
            )
            logged += 1
    if logged == 0:
        lines.append("| — | — | — | — | — | — |")
        lines.append("")
        lines.append("No adaptive or similarity-constrained cell has finished all eight tasks.")
    lines.append("")
    return "\n".join(lines)


_SHARED_METHODS = ("K3", "KA_0p1", "KS_0p05", "K50")
_SHARED_SIZES = (1, 5, 20, 50)


def _macro_rate(
    cells: list[dict[str, Any]], method: str, condition: str, size: int, tasks: Sequence[str]
) -> float | None:
    complete = _complete_cells(cells, method, size, tasks, condition)
    if len(complete) != len(tasks):
        return None
    return sum(float(cell["success"]) for cell in complete) / len(complete)


def _baseline_rate(cells: list[dict[str, Any]], tasks: Sequence[str]) -> float | None:
    chosen = [
        cell
        for cell in cells
        if cell["method"] == "unsteered" and cell["condition"] == "B" and cell["size"] == 0 and cell["seed"] == 0 and cell["task"] in set(tasks)
    ]
    if len(chosen) != len(tasks) or any(int(cell["n"]) < SCREEN_EPISODES or cell["success"] is None for cell in chosen):
        return None
    return sum(float(cell["success"]) for cell in chosen) / len(chosen)


def render_optimized_shared_report(rows: list[dict[str, Any]]) -> str:
    """Seed-0 shared memory against the matched target-only shortlist.

    A dash is an unfinished cell. K50 is the published bounded-intention run.
    """
    tasks = list(diagnostic_tasks())
    aliased = _with_published_k50(rows, ("T", "TC"))
    cells = summarize_few_shot(aliased)["cells"]
    baseline = _baseline_rate(cells, tasks)
    lines = [
        "# Optimized shared memory",
        "",
        "Seed 0, eight diagnostic tasks, `online_eval[0:30]`. Target-only and shared conditions use the same nested target episodes. The shared bank adds the published successful episodes from the other 34 tasks. K3, adaptive 10%, and the 0.05 similarity band are the development-screen selections. K50 is the published top-50 reference and is not repeated.",
        "",
        "Steering stays prefix 5, memory weight 0.5, replan 20, and one selected memory. Adaptive 10% is capped at 50, so on the full prior bank its shortlist can match K50 even though it is much smaller on a one-episode target bank.",
        "",
        f"Unsteered macro success: {_fmt(baseline)}.",
        "",
        "## Target-only",
        "",
        "| Method | N=1 | N=5 | N=20 | N=50 |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in _SHARED_METHODS:
        rates = [_fmt(_macro_rate(cells, method, "T", size, tasks)) for size in _SHARED_SIZES]
        lines.append(f"| {method} | {' | '.join(rates)} |")
    lines.extend(
        [
            "",
            "## Shared memory",
            "",
            "| Method | N=1 | N=5 | N=20 | N=50 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for method in _SHARED_METHODS:
        rates = [_fmt(_macro_rate(cells, method, "TC", size, tasks)) for size in _SHARED_SIZES]
        lines.append(f"| {method} | {' | '.join(rates)} |")
    lines.extend(
        [
            "",
            "## Previous-task contribution",
            "",
            "Each entry is shared success minus the matched target-only success. Positive means the other-task memories help.",
            "",
            "| Method | N=1 | N=5 | N=20 | N=50 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for method in _SHARED_METHODS:
        gains = []
        for size in _SHARED_SIZES:
            shared = _macro_rate(cells, method, "TC", size, tasks)
            target = _macro_rate(cells, method, "T", size, tasks)
            gains.append("—" if shared is None or target is None else _fmt(shared - target, "+.1%"))
        lines.append(f"| {method} | {' | '.join(gains)} |")
    lines.extend(
        [
            "",
            "## Target-memory gain over the unsteered policy",
            "",
            "| Method | N=1 | N=5 | N=20 | N=50 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for method in _SHARED_METHODS:
        gains = []
        for size in _SHARED_SIZES:
            target = _macro_rate(cells, method, "T", size, tasks)
            gains.append("—" if target is None or baseline is None else _fmt(target - baseline, "+.1%"))
        lines.append(f"| {method} | {' | '.join(gains)} |")
    lines.extend(
        [
            "",
            "The gain from adding target episodes to a prior-only bank is not in this screen. That comparison needs the same retrieval rule on the prior-only bank.",
            "",
            "Stage B multi-seed, additional tasks, prior-budget scaling, and sequential acquisition have not been started.",
            "",
        ]
    )
    return "\n".join(lines)


def write_optimized_shared_report(result_root: Path, report_path: Path) -> None:
    rows = load_few_shot_rows(result_root)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_optimized_shared_report(rows))
    _write_shared_figure(rows, report_path.parent / "figures" / "optimized_shared_memory.png")


def _write_shared_figure(rows: list[dict[str, Any]], path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    tasks = list(diagnostic_tasks())
    cells = summarize_few_shot(_with_published_k50(rows, ("T", "TC")))["cells"]
    figure, axis = plt.subplots(figsize=(7, 4))
    drawn = False
    for method, style in (("K3", "-"), ("KA_0p1", "--"), ("KS_0p05", ":"), ("K50", "-.")):
        for condition, marker in (("T", "o"), ("TC", "s")):
            xs = []
            ys = []
            for size in _SHARED_SIZES:
                rate = _macro_rate(cells, method, condition, size, tasks)
                if rate is None:
                    continue
                xs.append(size)
                ys.append(rate)
            if len(xs) == len(_SHARED_SIZES):
                axis.plot(xs, ys, linestyle=style, marker=marker, label=f"{method} {condition}")
                drawn = True
    if not drawn:
        plt.close(figure)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    axis.set_xlabel("Successful target episodes")
    axis.set_ylabel("Macro success")
    axis.set_ylim(0, 1)
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def write_small_bank_report(result_root: Path, report_path: Path) -> None:
    rows = load_few_shot_rows(result_root)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_small_bank_report(rows))
    _write_shortlist_figure(rows, report_path.parent / "figures" / "small_bank_shortlist.png")


def write_adaptive_shortlist_report(result_root: Path, report_path: Path) -> None:
    rows = load_few_shot_rows(result_root)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_adaptive_shortlist_report(rows))


def _write_shortlist_figure(rows: list[dict[str, Any]], path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    tasks = list(diagnostic_tasks())
    cells = summarize_few_shot(_with_published_k50(rows))["cells"]
    figure, axis = plt.subplots(figsize=(7, 4))
    drawn = False
    for size in _SCREEN_SIZES:
        xs = []
        ys = []
        for method in _FIXED_METHODS:
            complete = _complete_cells(cells, method, size, tasks)
            if len(complete) != len(tasks):
                continue
            xs.append(FIXED_SHORTLIST_METHODS[method])
            ys.append(sum(float(cell["success"]) for cell in complete) / len(complete))
        if xs:
            axis.plot(xs, ys, marker="o", label=f"N={size}")
            drawn = True
    if not drawn:
        plt.close(figure)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    axis.set_xlabel("Shortlist size")
    axis.set_ylabel("Macro success")
    axis.set_ylim(0, 1)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
