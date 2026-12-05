#!/usr/bin/env python3
"""Summarize PCA-8 reduced-step logs. No GPU and no rollouts."""

from __future__ import annotations

import csv
import json
import math
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED_BASE = 0.581
PUBLISHED_PCA8 = 0.690
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 6758


def quantile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    rank = fraction * (len(ordered) - 1)
    index = int(rank)
    nxt = min(index + 1, len(ordered) - 1)
    return ordered[index] + (rank - index) * (ordered[nxt] - ordered[index])


def paired_estimate(values_by_task: list[list[float]], draws: int, rng: random.Random) -> dict:
    """Task-macro of within-task means, with tasks fixed and episodes resampled."""
    estimate = statistics.mean(statistics.mean(values) for values in values_by_task)
    bootstrap = []
    for _ in range(draws):
        task_means = []
        for values in values_by_task:
            sample = [values[rng.randrange(len(values))] for _ in values]
            task_means.append(statistics.mean(sample))
        bootstrap.append(statistics.mean(task_means))
    return {
        "difference": estimate,
        "ci95": [quantile(bootstrap, 0.025), quantile(bootstrap, 0.975)],
    }


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def steady_latencies(rows: list[dict]) -> list[float]:
    values = []
    for row in rows:
        for plan in row.get("flow_plans") or []:
            if plan.get("warmup"):
                continue
            seconds = plan.get("inference_seconds")
            if seconds is not None:
                values.append(1000.0 * float(seconds))
    return values


def load_condition(root: Path, tasks: list[str], steps: int, arm: str) -> dict[str, dict[str, dict]]:
    loaded = {}
    for task in tasks:
        path = root / f"flow{steps}" / arm / f"{task}.jsonl"
        loaded[task] = {row["episode_id"]: row for row in read_jsonl(path)}
    return loaded


def _macro(by_task: dict[str, dict[str, dict]], tasks: list[str], ids: dict[str, list[str]]) -> float | None:
    rates = []
    for task in tasks:
        rows = [by_task[task][episode_id] for episode_id in ids[task] if episode_id in by_task[task]]
        if len(rows) != len(ids[task]):
            return None
        rates.append(sum(bool(row["success"]) for row in rows) / len(rows))
    return statistics.mean(rates)


def _paired_ids(plan: dict, conditions: dict) -> dict[str, list[str]]:
    ids = {}
    for task in plan["tasks"]:
        common = None
        for steps in plan["budgets"]:
            for arm in plan["arms"]:
                have = set(conditions[(steps, arm)][task])
                common = have if common is None else common & have
        ordered = [row["episode_id"] for row in plan["episodes"][task] if row["episode_id"] in common]
        ids[task] = ordered
    return ids


def summarize(root: Path) -> dict:
    plan = json.loads((root / "plan.json").read_text())
    conditions = {}
    for steps in plan["budgets"]:
        for arm in plan["arms"]:
            conditions[(steps, arm)] = load_condition(root, plan["tasks"], int(steps), arm)
    ids = _paired_ids(plan, conditions)
    cell_complete = all(len(ids[task]) == plan["episodes_per_task"] for task in plan["tasks"]) and all(
        len(conditions[(steps, arm)][task]) >= plan["episodes_per_task"]
        for steps in plan["budgets"]
        for arm in plan["arms"]
        for task in plan["tasks"]
    )
    rng = random.Random(BOOTSTRAP_SEED)
    cells = []
    for steps in plan["budgets"]:
        for arm in plan["arms"]:
            latencies = []
            successes = 0
            episodes = 0
            per_task = []
            for task in plan["tasks"]:
                rows = [conditions[(steps, arm)][task][episode_id] for episode_id in ids[task]]
                per_task.append(
                    {
                        "task": task,
                        "episodes": len(rows),
                        "successes": sum(bool(row["success"]) for row in rows),
                        "success": None if not rows else sum(bool(row["success"]) for row in rows) / len(rows),
                    }
                )
                successes += per_task[-1]["successes"]
                episodes += len(rows)
                latencies.extend(steady_latencies(rows))
            fallbacks = replans = 0
            for task in plan["tasks"]:
                for row in (conditions[(steps, arm)][task][episode_id] for episode_id in ids[task]):
                    for flow in row.get("flow_plans") or []:
                        replans += 1
                        fallbacks += int(bool(flow.get("fallback")))
            cells.append(
                {
                    "arm": arm,
                    "flow_steps": int(steps),
                    "tasks": len(plan["tasks"]),
                    "paired_episodes": episodes,
                    "successes": successes,
                    "macro_success": None if episodes == 0 else statistics.mean(
                        row["success"] for row in per_task if row["success"] is not None
                    ),
                    "latency_ms_p50": quantile(latencies, 0.5) if latencies else None,
                    "latency_ms_p95": quantile(latencies, 0.95) if latencies else None,
                    "latency_samples": len(latencies),
                    "fallback_replans": fallbacks,
                    "replans": replans,
                    "per_task": per_task,
                }
            )
    by_key = {(row["flow_steps"], row["arm"]): row for row in cells}

    def contrast(steps: int, kind: str) -> dict | None:
        if not cell_complete:
            return None
        values = []
        memory_only = base_only = 0
        task_counts = []
        for task in plan["tasks"]:
            task_values = []
            task_memory_only = task_base_only = 0
            for episode_id in ids[task]:
                memory = bool(conditions[(steps, "pca8")][task][episode_id]["success"])
                base = bool(conditions[(steps, "base")][task][episode_id]["success"])
                memory10 = bool(conditions[(10, "pca8")][task][episode_id]["success"])
                base10 = bool(conditions[(10, "base")][task][episode_id]["success"])
                if kind == "memory_minus_base":
                    task_values.append(float(memory) - float(base))
                    task_memory_only += int(memory and not base)
                    task_base_only += int(base and not memory)
                elif kind == "memory_vs_memory10":
                    task_values.append(float(memory) - float(memory10))
                elif kind == "base_vs_base10":
                    task_values.append(float(base) - float(base10))
                elif kind == "memory_vs_base10":
                    task_values.append(float(memory) - float(base10))
                elif kind == "interaction":
                    task_values.append((float(memory) - float(memory10)) - (float(base) - float(base10)))
            memory_only += task_memory_only
            base_only += task_base_only
            task_counts.append(
                {
                    "task": task,
                    "n": len(task_values),
                    "memory_only": task_memory_only,
                    "base_only": task_base_only,
                    "mean": statistics.mean(task_values),
                }
            )
            values.append(task_values)
        estimate = paired_estimate(values, BOOTSTRAP_DRAWS, rng)
        estimate["memory_only"] = memory_only
        estimate["base_only"] = base_only
        estimate["tasks"] = task_counts
        return estimate

    comparisons = []
    for steps in plan["budgets"]:
        comparisons.append({"flow_steps": int(steps), "contrast": "memory_minus_base", **(contrast(int(steps), "memory_minus_base") or {})})
        if int(steps) != 10:
            comparisons.append({"flow_steps": int(steps), "contrast": "memory_vs_memory10", **(contrast(int(steps), "memory_vs_memory10") or {})})
            comparisons.append({"flow_steps": int(steps), "contrast": "base_vs_base10", **(contrast(int(steps), "base_vs_base10") or {})})
            comparisons.append({"flow_steps": int(steps), "contrast": "memory_vs_base10", **(contrast(int(steps), "memory_vs_base10") or {})})
            comparisons.append({"flow_steps": int(steps), "contrast": "interaction", **(contrast(int(steps), "interaction") or {})})
    published = None
    if cell_complete and 10 in plan["budgets"] and plan["stage"] == "sweep":
        published = _published_check(plan, conditions)
    ten = by_key.get((10, "base"), {})
    mem = by_key.get((10, "pca8"), {})
    for steps in plan["budgets"]:
        for arm in plan["arms"]:
            cell = by_key[(int(steps), arm)]
            ref = by_key.get((10, arm), {}).get("latency_ms_p50")
            cell["p50_speedup_vs_same_arm_10"] = None if not ref or not cell["latency_ms_p50"] else ref / cell["latency_ms_p50"]
    return {
        "protocol": plan["protocol"],
        "stage": plan["stage"],
        "starting_commit": plan["starting_commit"],
        "complete": bool(cell_complete and plan["stage"] == "sweep" and plan["planned_episodes"] == 8000),
        "partial": not cell_complete,
        "paired_episodes_per_task": {task: len(rows) for task, rows in ids.items()},
        "cells": cells,
        "comparisons": comparisons,
        "published_ten_step": published,
        "ten_step_macros": {"base": ten.get("macro_success"), "pca8": mem.get("macro_success")},
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "claim_step_tolerance": _tolerance_claim(comparisons) if cell_complete else None,
    }


def _tolerance_claim(comparisons: list[dict]) -> str:
    """No acceptable loss was prespecified, so matching ten-step success is not noninferiority."""
    interactions = [row for row in comparisons if row.get("contrast") == "interaction" and row.get("ci95")]
    supported = [
        row["flow_steps"]
        for row in interactions
        if row["ci95"][0] > 0
    ]
    if not interactions:
        return "Insufficient paired rows to assess tolerance to step reduction."
    if supported:
        return (
            "The paired interaction (memory change minus base change, versus ten steps) "
            f"is above zero at budgets {supported}. No acceptable loss was prespecified, "
            "so this is not a noninferiority claim."
        )
    return (
        "The paired interaction intervals do not sit above zero, so this sweep does not "
        "support a claim that memory improves tolerance to step reduction. No acceptable "
        "loss was prespecified, so a point estimate near the ten-step rate is not noninferiority."
    )


def _published_check(plan: dict, conditions: dict) -> dict:
    from robot_memory.paths import results_dir

    rows = []
    for task in plan["tasks"]:
        base_path = results_dir() / "general_task_benchmark" / "sync20_mask25" / task / "base_a20.jsonl"
        mem_path = (
            results_dir()
            / "general_task_benchmark"
            / "holdout10_representation_ablation"
            / "eval"
            / "pca8"
            / "n50"
            / f"{task}.jsonl"
        )
        published_base = {row["episode_id"]: bool(row["success"]) for row in read_jsonl(base_path)}
        published_mem = {row["episode_id"]: bool(row["success"]) for row in read_jsonl(mem_path)}
        fresh_base = conditions[(10, "base")][task]
        fresh_mem = conditions[(10, "pca8")][task]
        ids = [row["episode_id"] for row in plan["episodes"][task]]
        base_mismatch = sum(
            1 for episode_id in ids if published_base.get(episode_id) != bool(fresh_base[episode_id]["success"])
        )
        mem_mismatch = sum(
            1 for episode_id in ids if published_mem.get(episode_id) != bool(fresh_mem[episode_id]["success"])
        )
        rows.append({"task": task, "base_mismatches": base_mismatch, "pca8_mismatches": mem_mismatch, "n": len(ids)})
    return {"reference_base": PUBLISHED_BASE, "reference_pca8": PUBLISHED_PCA8, "tasks": rows}


def write_tables(root: Path, summary: dict) -> None:
    table = root / "summary.csv"
    with table.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "arm",
                "flow_steps",
                "tasks",
                "paired_episodes",
                "successes",
                "macro_success",
                "latency_ms_p50",
                "latency_ms_p95",
                "latency_samples",
                "p50_speedup_vs_same_arm_10",
            ],
        )
        writer.writeheader()
        for row in summary["cells"]:
            writer.writerow({key: row.get(key) for key in writer.fieldnames})
    per_task = root / "per_task.csv"
    with per_task.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["arm", "flow_steps", "task", "episodes", "successes", "success"],
        )
        writer.writeheader()
        for cell in summary["cells"]:
            for row in cell["per_task"]:
                writer.writerow(
                    {
                        "arm": cell["arm"],
                        "flow_steps": cell["flow_steps"],
                        "task": row["task"],
                        "episodes": row["episodes"],
                        "successes": row["successes"],
                        "success": row["success"],
                    }
                )


def write_figure(summary: dict, dest_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dest_dir.mkdir(parents=True, exist_ok=True)
    steps = sorted({row["flow_steps"] for row in summary["cells"]})
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
    for arm, label, marker in (("base", "Base", "o"), ("pca8", "PCA-8 E50 intention", "s")):
        rows = [next(item for item in summary["cells"] if item["arm"] == arm and item["flow_steps"] == step) for step in steps]
        success = [None if row["macro_success"] is None else 100 * row["macro_success"] for row in rows]
        if any(value is None for value in success):
            continue
        axes[0].plot(steps, success, marker=marker, label=label)
        xs, ys = [], []
        for row, rate in zip(rows, success):
            if row["latency_ms_p50"] is not None:
                xs.append(row["latency_ms_p50"])
                ys.append(rate)
        axes[1].plot(xs, ys, marker=marker, label=label)
    axes[0].set_xlabel("Flow evaluations")
    axes[0].set_ylabel("Task-macro success (%)")
    axes[0].set_xticks(steps)
    axes[0].invert_xaxis()
    axes[1].set_xlabel("Steady-state planning latency p50 (ms)")
    axes[1].set_ylabel("Task-macro success (%)")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    fig.suptitle("PCA-8 E50 intention versus unsteered SmolVLA")
    fig.tight_layout()
    fig.savefig(dest_dir / "fig6_reduced_step_pca8.pdf", bbox_inches="tight")
    fig.savefig(dest_dir / "fig6_reduced_step_pca8.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _fmt(value, scale: float = 1.0, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{scale * float(value):.{digits}f}"


def write_markdown(root: Path, summary: dict) -> None:
    lines = [
        "# PCA-8 E50 reduced-step sweep",
        "",
        "Frozen SmolVLA. Memory arm is nested seed-0 target-task E50 with PCA-8 intention "
        "top-3, not the learned Last-H compressor and not the shared M50 bank. "
        f"Starting commit `{summary['starting_commit']}`. "
        "The Last-H pilot in `results/diffusion_steps/pilot/` is unchanged.",
        "",
        summary["claim_step_tolerance"] or "Sweep is not complete.",
        "",
        "| Flow evaluations | Base success | Memory success | Base p50 / p95 (ms) | Memory p50 / p95 (ms) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for steps in sorted({row["flow_steps"] for row in summary["cells"]}):
        base = next(row for row in summary["cells"] if row["flow_steps"] == steps and row["arm"] == "base")
        memory = next(row for row in summary["cells"] if row["flow_steps"] == steps and row["arm"] == "pca8")
        lines.append(
            f"| {steps} | {_fmt(base['macro_success'], 100)}% | {_fmt(memory['macro_success'], 100)}% | "
            f"{_fmt(base['latency_ms_p50'])} / {_fmt(base['latency_ms_p95'])} | "
            f"{_fmt(memory['latency_ms_p50'])} / {_fmt(memory['latency_ms_p95'])} |"
        )
    lines += ["", "| Contrast | Estimate (pp) | 95% CI (pp) |", "|---|---:|---:|"]
    for row in summary["comparisons"]:
        if "difference" not in row:
            continue
        lines.append(
            f"| {row['contrast']} @ {row['flow_steps']} | {_fmt(row['difference'], 100)} | "
            f"{_fmt(row['ci95'][0], 100)} to {_fmt(row['ci95'][1], 100)} |"
        )
    if summary.get("published_ten_step"):
        lines += ["", "## Fresh ten-step controls versus published rows", ""]
        published = summary["published_ten_step"]
        lines.append(
            f"Published holdout macros are base {published['reference_base']:.1%} and PCA-8 E50 {published['reference_pca8']:.1%}. "
            "Mismatches count episodes whose success bit differs from that published jsonl."
        )
        lines.append("")
        lines.append("| Task | Base mismatches | PCA-8 mismatches |")
        lines.append("|---|---:|---:|")
        for row in published["tasks"]:
            lines.append(f"| `{row['task']}` | {row['base_mismatches']} | {row['pca8_mismatches']} |")
    (root / "report.md").write_text("\n".join(lines) + "\n")


def _cell(summary: dict, steps: int, arm: str) -> dict:
    return next(row for row in summary["cells"] if row["flow_steps"] == steps and row["arm"] == arm)


def _contrast_row(summary: dict, steps: int, name: str) -> dict:
    return next(row for row in summary["comparisons"] if row["flow_steps"] == steps and row["contrast"] == name)


def write_latex(root: Path, summary: dict) -> None:
    """One paragraph and one caption. No noninferiority claim."""
    sentences = []
    for steps in (10, 8, 6, 4):
        base = _cell(summary, steps, "base")
        memory = _cell(summary, steps, "pca8")
        sentences.append(
            f"At {steps} flow evaluations, unsteered success is {_fmt(base['macro_success'], 100)}\\% "
            f"with planning p50/p95 {_fmt(base['latency_ms_p50'])}/{_fmt(base['latency_ms_p95'])}~ms, "
            f"and PCA-8 E50 intention is {_fmt(memory['macro_success'], 100)}\\% "
            f"at {_fmt(memory['latency_ms_p50'])}/{_fmt(memory['latency_ms_p95'])}~ms."
        )
    four = _contrast_row(summary, 4, "memory_vs_base10")
    paired = _contrast_row(summary, 4, "memory_minus_base")
    interaction = _contrast_row(summary, 4, "interaction")
    unfavorable = [row["task"] for row in paired.get("tasks", []) if row["mean"] < 0]
    if unfavorable:
        task_sentence = (
            "At four steps the paired memory-minus-base difference is negative on "
            + ", ".join(f"\\texttt{{{task}}}" for task in unfavorable)
            + "."
        )
    else:
        task_sentence = "At four steps every holdout task has a non-negative paired memory-minus-base difference."
    by_task: dict[str, list[int]] = {}
    for row in summary["comparisons"]:
        if row.get("contrast") != "memory_minus_base":
            continue
        for task_row in row.get("tasks") or []:
            if task_row["mean"] < 0:
                by_task.setdefault(task_row["task"], []).append(int(row["flow_steps"]))
    if by_task:
        details = "; ".join(
            f"\\texttt{{{task}}} at {', '.join(str(step) for step in sorted(steps, reverse=True))} steps"
            for task, steps in by_task.items()
        )
        task_sentence += f" Across budgets, memory is below unsteered on {details}."
    ten_base = _cell(summary, 10, "base")["macro_success"]
    ten_memory = _cell(summary, 10, "pca8")["macro_success"]
    paragraph = " ".join(
        [
            "Frozen SmolVLA was rolled out for 1{,}000 episodes on each of ten holdout tasks, "
            "with and without the published PCA-8 E50 intention controller, at 10, 8, 6, and 4 Euler steps "
            "(8{,}000 rollouts on one GPU).",
            *sentences,
            (
                f"The fresh ten-step macros are base {100 * ten_base:.1f}\\% and PCA-8 {100 * ten_memory:.1f}\\%, "
                "compared with the published 58.1\\% and 69.0\\%; paired tests below use the fresh rows."
            ),
            (
                f"Four-step PCA-8 minus the fresh ten-step base is {_fmt(four['difference'], 100)} percentage points "
                f"(95\\% CI {_fmt(four['ci95'][0], 100)} to {_fmt(four['ci95'][1], 100)})."
            ),
            (
                f"At four steps, PCA-8 minus unsteered is {_fmt(paired['difference'], 100)} points "
                f"(95\\% CI {_fmt(paired['ci95'][0], 100)} to {_fmt(paired['ci95'][1], 100)}; "
                f"memory-only successes {paired['memory_only']}, base-only {paired['base_only']})."
            ),
            (
                f"The interaction $(\\mathrm{{memory}}_4-\\mathrm{{memory}}_{{10}})"
                f"-(\\mathrm{{base}}_4-\\mathrm{{base}}_{{10}})$ is {_fmt(interaction['difference'], 100)} points "
                f"(95\\% CI {_fmt(interaction['ci95'][0], 100)} to {_fmt(interaction['ci95'][1], 100)})."
            ),
            summary["claim_step_tolerance"],
            task_sentence,
            "The learned Last-H top-1 shared-M50 pilot is a separate experiment and is unchanged.",
        ]
    )
    caption = (
        "PCA-8 E50 intention versus unsteered SmolVLA as the flow budget falls from 10 to 4 evaluations. "
        "Left: task-macro success on ten holdout tasks, 100 episodes each. "
        "Right: the same rates against steady-state planning latency (median), measured from observation "
        "preprocessing through the filled action queue and excluding each condition's first three replans. "
        "This figure is not the learned Last-H pilot."
    )
    (root / "latex_paragraph.tex").write_text(paragraph + "\n")
    (root / "latex_caption.tex").write_text(caption + "\n")
    summary["latex_paragraph"] = paragraph
    summary["latex_caption"] = caption


def write_report(root: Path) -> dict:
    summary = summarize(root)
    if summary.get("complete"):
        write_latex(root, summary)
    (root / "analysis.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_tables(root, summary)
    if summary.get("complete"):
        write_figure(summary, ROOT / "reports" / "paper" / "figures")
    write_markdown(root, summary)
    print(f"wrote {root / 'analysis.json'} complete={summary['complete']}", flush=True)
    return summary


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "diffusion_steps" / "pca8_e50_holdout10" / "sweep")
    args = parser.parse_args()
    write_report(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
