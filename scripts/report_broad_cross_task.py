#!/usr/bin/env python3
"""Write the stage-A1 report from whatever paired episodes are already on disk."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.broad_protocol import STAGE_A1_ARMS, task_family  # noqa: E402
from robot_memory.broad_report import (  # noqa: E402
    SMOOTH_KEYS,
    comparison_summary,
    fmt_ms,
    fmt_num,
    fmt_pct,
    latency_summary,
    retrieval_summary,
    smoothness_macro,
    source_counts,
    stratum_ids,
)
from robot_memory.heldout import DIAGNOSTIC_TASKS  # noqa: E402
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS, tier_of  # noqa: E402


def _load(root: Path, arm: str) -> dict[str, list[dict]]:
    tasks = {}
    arm_dir = root / arm
    if not arm_dir.exists():
        return tasks
    for task_dir in sorted(path for path in arm_dir.iterdir() if path.is_dir()):
        summary = task_dir / "episodes.jsonl"
        if not summary.exists():
            continue
        rows = [json.loads(line) for line in summary.read_text().splitlines() if line.strip()]
        if rows:
            tasks[task_dir.name] = rows
    return tasks


def _coverage(tasks: dict[str, list[dict]], expected: int) -> tuple[int, int]:
    complete = sum(1 for task in EVAL_TASKS if len(tasks.get(task, [])) >= expected)
    episodes = sum(len(rows) for rows in tasks.values())
    return complete, episodes


def _write_figures(path: Path, summary: dict, matrix: dict[str, Counter]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.mkdir(parents=True, exist_ok=True)
    rows = sorted(summary["per_task"], key=lambda row: (["medium", "hard", "very_hard"].index(row["tier"]), -(row["other"] - row["base"]) / row["n"]))
    labels = [row["task"].removesuffix("-v3") for row in rows]
    gains = [(row["other"] - row["base"]) / row["n"] for row in rows]
    colors = {"medium": "#1f77b4", "hard": "#ff7f0e", "very_hard": "#d62728"}
    figure, axis = plt.subplots(figsize=(12, 5))
    axis.bar(range(len(gains)), gains, color=[colors[row["tier"]] for row in rows])
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    axis.set_ylabel("I20 − B20 success")
    axis.set_title("Per-task bounded-intention gain")
    figure.tight_layout()
    figure.savefig(path / "per_task_gain.png", dpi=140)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6, 4))
    tier_names = [tier for tier in ("medium", "hard", "very_hard") if tier in summary["tiers"]]
    x = range(len(tier_names))
    axis.bar([value - 0.15 for value in x], [summary["tiers"][tier]["base"] for tier in tier_names], width=0.3, label="B20")
    axis.bar([value + 0.15 for value in x], [summary["tiers"][tier]["other"] for tier in tier_names], width=0.3, label="I20")
    axis.set_xticks(list(x), tier_names)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Macro success")
    axis.legend()
    axis.set_title("Success by difficulty")
    figure.tight_layout()
    figure.savefig(path / "success_by_difficulty.png", dpi=140)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 4))
    axis.bar(range(len(rows)), [row["rescued"] for row in rows], label="Rescued")
    axis.bar(range(len(rows)), [-row["lost"] for row in rows], label="Lost")
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    axis.set_ylabel("Episodes")
    axis.legend()
    axis.set_title("Rescued and lost baseline episodes")
    figure.tight_layout()
    figure.savefig(path / "rescued_lost.png", dpi=140)
    plt.close(figure)

    if matrix:
        queries = [task for task in EVAL_TASKS if task in matrix]
        sources = sorted({source for counts in matrix.values() for source in counts})
        if queries and sources:
            import numpy as np

            grid = np.zeros((len(queries), len(sources)), dtype=np.float64)
            for i, query in enumerate(queries):
                total = sum(matrix[query].values()) or 1
                for j, source in enumerate(sources):
                    grid[i, j] = matrix[query][source] / total
            figure, axis = plt.subplots(figsize=(12, 10))
            image = axis.imshow(grid, aspect="auto", interpolation="nearest")
            axis.set_xticks(range(len(sources)), [task.removesuffix("-v3") for task in sources], rotation=90, fontsize=6)
            axis.set_yticks(range(len(queries)), [task.removesuffix("-v3") for task in queries], fontsize=6)
            axis.set_xlabel("Source task")
            axis.set_ylabel("Query task")
            axis.set_title("Fraction of selected memories")
            figure.colorbar(image, ax=axis, fraction=0.03)
            figure.tight_layout()
            figure.savefig(path / "source_task_heatmap.png", dpi=140)
            plt.close(figure)


def _matrix(tasks: dict[str, list[dict]]) -> dict[str, Counter]:
    from robot_memory.broad_report import _selected

    matrix = {}
    for task, episodes in tasks.items():
        counts: Counter = Counter()
        for episode in episodes:
            for replan in episode.get("replans") or []:
                source = _selected(replan, "selected_source_task", "source_tasks")
                if source is not None:
                    counts[str(source)] += 1
        if counts:
            matrix[task] = counts
    return matrix


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=None)
    parser.add_argument("--expected", type=int, default=30)
    args = parser.parse_args()
    apply_default_env()
    root = args.results or (results_dir() / "broad_cross_task_evaluation" / "stage_a1")
    protocol = json.loads((root / "protocol.json").read_text()) if (root / "protocol.json").exists() else {}
    loaded = {arm: _load(root, arm) for arm in STAGE_A1_ARMS}
    report_root = reports_dir() / "broad_cross_task_evaluation"
    figure_dir = report_root / "figures"
    report_root.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Replan-20 benchmark",
        "",
        "Memory-held-out evaluation on the frozen 35-task roster. The VLA and the EMA compressor stay frozen. Each query drops its own task from the shared 50-episode bank before retrieval. The steering exponent is the calibration rate clipped to [0.05, 4], taken from `steering_manifest.json`, not from these episodes.",
        "",
        "B20 is the unsteered policy at replan 20. T20 is visual top-1 at memory weight 0.5. I20 is five-step direction reranking inside the visual top 50, raw action prior, steering prefix 5, memory weight 0.5. The main comparison is I20 against B20 at the same replan interval.",
        "",
        "The eight diagnostic tasks use `online_eval[0:30]`, the development episodes already used to choose this method. Where `--reuse-published` copied the earlier B20 and raw-direction runs, those rows are that published execution, not a new one. The other tasks use the first 30 `online_eval` episodes from the general-task manifests. Those episodes had not been run with this cross-task method. `online_eval[60:100]` on the diagnostic tasks is still unused.",
        "",
        "The compressor was trained on all 50 Meta-World tasks, including the 15 easy tasks that are not in this bank. This is memory-held-out generalization of the retrieval stack, not strict task-held-out generalization.",
        "",
    ]
    if protocol.get("reused_published"):
        lines.append(f"Published episode logs reused for {len(protocol['reused_published'])} task-arms.")
        lines.append("")
    lines.extend(["## Coverage", "", "| Arm | Tasks with the full slice | Episodes |", "|---|---:|---:|"])
    for arm in STAGE_A1_ARMS:
        complete, episodes = _coverage(loaded[arm], int(args.expected))
        lines.append(f"| {arm} | {complete}/35 | {episodes} |")
    base = loaded["B20"]
    intention = loaded["I20"]
    top1 = loaded["T20"]
    if not base or not intention:
        lines.extend(["", "I20 and B20 do not yet have a paired episode. The tables below wait for that pair.", ""])
        destination = report_root / "benchmark_replan20.md"
        destination.write_text("\n".join(lines) + "\n")
        print(destination)
        return 0
    summary = comparison_summary(base, intention)
    lines.extend(
        [
            "",
            "## I20 against B20",
            "",
            f"Paired tasks: {summary['n_tasks']}. Paired episodes: {summary['n_episodes']}. "
            f"B20 macro success is {fmt_pct(summary['base_macro'])} "
            f"(episode-bootstrap interval {fmt_pct(summary['base_ci'][0])}–{fmt_pct(summary['base_ci'][1])}). "
            f"I20 macro success is {fmt_pct(summary['other_macro'])} "
            f"(episode-bootstrap interval {fmt_pct(summary['other_ci'][0])}–{fmt_pct(summary['other_ci'][1])}).",
            "",
            f"The macro gain is {fmt_pct(summary['episode_difference']['difference'])}. "
            f"Resampling episodes inside each recorded task gives "
            f"{fmt_pct(summary['episode_difference']['ci_low'])}–{fmt_pct(summary['episode_difference']['ci_high'])}. "
            f"Resampling tasks gives "
            f"{fmt_pct(summary['task_difference']['ci_low'])}–{fmt_pct(summary['task_difference']['ci_high'])}. "
            "The first interval is uncertainty from the episodes that were run. The second is uncertainty about which tasks this gain would appear on.",
            "",
            f"Pooled discordant pairs: {summary['counts']['rescued']} rescued, {summary['counts']['lost']} lost, "
            f"McNemar p = {summary['mcnemar']:.3g}. Mean I20 episode length is {summary['mean_steps']:.0f} steps. "
            f"Tasks with a higher, equal, and lower success count: "
            f"{summary['outcomes']['improved']}, {summary['outcomes']['unchanged']}, {summary['outcomes']['degraded']}.",
            "",
            "| Tier | Tasks | B20 | I20 | Gain |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for tier in ("medium", "hard", "very_hard"):
        row = summary["tiers"].get(tier)
        if row is None:
            continue
        lines.append(
            f"| {tier} | {row['n_tasks']} | {fmt_pct(row['base'])} | {fmt_pct(row['other'])} | {fmt_pct(row['difference'])} |"
        )
    lines.extend(["", "| Task | Tier | Role | B20 | T20 | I20 | Rescued | Lost |", "|---|---|---|---:|---:|---:|---:|---:|"])
    top_by_task = {}
    if top1:
        try:
            top_summary = comparison_summary(base, top1)
            top_by_task = {row["task"]: row for row in top_summary["per_task"]}
        except ValueError:
            top_by_task = {}
    roles = protocol.get("slice_role") or {}
    for row in sorted(summary["per_task"], key=lambda item: (["medium", "hard", "very_hard"].index(item["tier"]), item["task"])):
        top_cell = "—"
        if row["task"] in top_by_task:
            top_cell = f"{top_by_task[row['task']]['other']}/{top_by_task[row['task']]['n']}"
        role = roles.get(row["task"], "development" if row["task"] in DIAGNOSTIC_TASKS else "screening")
        lines.append(
            f"| {row['task']} | {row['tier']} | {role} | {row['base']}/{row['n']} | {top_cell} | "
            f"{row['other']}/{row['n']} | {row['rescued']} | {row['lost']} |"
        )
    lines.extend(["", "## Retrieval", ""])
    for arm_name in ("T20", "I20"):
        info = retrieval_summary(loaded[arm_name]) if loaded[arm_name] else None
        if not info or info["selections"] == 0:
            lines.append(f"{arm_name} has no selected-memory records yet.")
            continue
        lines.append(
            f"{arm_name}: {info['selections']} selections, same-task leaks {info['same_task_leaks']}, "
            f"mean cosine {fmt_num(info['cosine'])}, direction agreement {fmt_num(info['direction'])}, "
            f"direction-valid rate {fmt_pct(info['direction_valid_rate'])}, "
            f"mean shortlist rank {fmt_num(info['rank'], 2)}, "
            f"candidate magnitude {fmt_num(info['magnitude'])}, gripper command {fmt_num(info['gripper'])}, "
            f"retrieval switching {fmt_pct(info['switching'])}. "
            f"Relations: {info['relations']}."
        )
    lines.extend(
        [
            "",
            "Same-family and opposite-pair counts are name groupings, including the push/pull, assembly/disassemble, slide/slide-back, and stick push/pull pairs. They describe where the selected memories came from. They do not identify why an episode succeeded.",
            "",
            "## Latency and motion",
            "",
            "Times are milliseconds. Median and 90th percentile pool replans. Direction reranking happens inside the first of the ten flow evaluations, so it is inside flow time rather than an extra denoising pass. Peak GPU memory is the median of per-episode peaks on newly executed episodes.",
            "",
            "| Arm | Plan median | Plan p90 | VLM median | Compressor median | Retrieval median | Flow median | Peak MiB |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm_name in STAGE_A1_ARMS:
        if not loaded[arm_name]:
            continue
        latency = latency_summary(loaded[arm_name])
        peak = latency["peak_gpu_bytes_median"]
        peak_mib = None if peak is None else peak / (1024**2)
        lines.append(
            f"| {arm_name} | {fmt_ms(latency['planning_s_median'])} | {fmt_ms(latency['planning_s_p90'])} | "
            f"{fmt_ms(latency['vlm_s_median'])} | {fmt_ms(latency['compressor_s_median'])} | "
            f"{fmt_ms(latency['retrieval_s_median'])} | {fmt_ms(latency['flow_s_median'])} | {fmt_num(peak_mib, 0)} |"
        )
    lines.extend(["", "Motion values are means of per-task means.", "", "| Arm | " + " | ".join(label for _key, label in SMOOTH_KEYS) + " |", "|---|" + "---:|" * len(SMOOTH_KEYS)])
    for arm_name in STAGE_A1_ARMS:
        if not loaded[arm_name]:
            continue
        motion = smoothness_macro(loaded[arm_name])
        lines.append("| " + arm_name + " | " + " | ".join(fmt_num(motion[key]) for key, _label in SMOOTH_KEYS) + " |")
    if summary["n_tasks"] >= 2 and loaded["I20"]:
        matrix = _matrix(loaded["I20"])
        strata = stratum_ids(base, intention)
        _write_figures(figure_dir, summary, matrix)
        matrix_path = root / "source_task_counts.json"
        clean = {}
        for name, ids in strata.items():
            clean[name] = {}
            for task, id_set in ids.items():
                clean[name][task] = dict(source_counts({task: loaded["I20"].get(task, [])}, {task: id_set}))
        payload = {
            "overall": {task: dict(counts) for task, counts in matrix.items()},
            "strata": clean,
            "families": {task: task_family(task) for task in EVAL_TASKS},
            "tiers": {task: tier_of(task) for task in EVAL_TASKS},
        }
        matrix_path.write_text(json.dumps(payload) + "\n")
        lines.extend(["", f"Source-task counts are in `{matrix_path}`. Figures are in `{figure_dir}`.", ""])
    lines.extend(
        [
            "## What this run does not claim",
            "",
            "A partial task set is not the 35-task result. Development episodes on the eight diagnostic tasks are not a fresh confirmation. Replan 10 is a separate comparison and is not mixed into these gains. Oracle arms are not part of this realistic run.",
            "",
        ]
    )
    destination = report_root / "benchmark_replan20.md"
    destination.write_text("\n".join(lines) + "\n")
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
