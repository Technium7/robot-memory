"""Per-task and tier summaries for the general-task steering benchmark."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from robot_memory.multitask import paired_outcomes
from robot_memory.survey import paired_comparison, wilson_interval
from robot_memory.task_roster import EVAL_TASKS, tier_of


def _bool_map(episodes: list[dict[str, Any]]) -> dict[str, bool]:
    return {str(episode["episode_id"]): bool(episode["success"]) for episode in episodes}


def _scene_ids(episodes: list[dict[str, Any]]) -> list[str]:
    return [str(episode.get("seed")) for episode in episodes]


def cluster_bootstrap_difference(
    base: list[dict[str, Any]],
    steered: list[dict[str, Any]],
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    """95% interval for the paired success difference, resampling whole scenes.

    Episodes that share a scene seed stay together, so repeated noise seeds
    are not treated as independent trials.
    """
    base_map = {str(episode["episode_id"]): episode for episode in base}
    steered_map = {str(episode["episode_id"]): episode for episode in steered}
    if set(base_map) != set(steered_map):
        raise ValueError("paired interval requires the same episode ids")
    groups: dict[str, list[str]] = defaultdict(list)
    for episode_id, episode in base_map.items():
        groups[str(episode.get("seed"))].append(episode_id)
    scenes = sorted(groups)
    if not scenes:
        raise ValueError("no scenes to resample")
    generator = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        chosen = generator.choice(len(scenes), size=len(scenes), replace=True)
        diffs = []
        for index in chosen:
            for episode_id in groups[scenes[int(index)]]:
                before = 1.0 if base_map[episode_id]["success"] else 0.0
                after = 1.0 if steered_map[episode_id]["success"] else 0.0
                diffs.append(after - before)
        draws.append(float(np.mean(diffs)))
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)


def summarize_task_result(task: str, base: dict[str, Any], steered: dict[str, Any], retrieval: dict[str, Any] | None, steering: dict[str, Any]) -> dict[str, Any]:
    base_eps = list(base["episodes"])
    steered_eps = list(steered["episodes"])
    outcomes = paired_outcomes(base_eps, steered_eps)
    base_n = int(base["n_episodes"])
    steered_n = int(steered["n_episodes"])
    base_low, base_high = wilson_interval(int(base["n_success"]), base_n)
    steered_low, steered_high = wilson_interval(int(steered["n_success"]), steered_n)
    sign = paired_comparison(_bool_map(base_eps), _bool_map(steered_eps))
    diff_low, diff_high = cluster_bootstrap_difference(base_eps, steered_eps)
    improvement = float(steered["success_rate"]) - float(base["success_rate"])
    return {
        "task": task,
        "tier": tier_of(task),
        "p_calibration": steering.get("p_calibration"),
        "n_calibration_episodes": steering.get("n_calibration_episodes"),
        "alpha": steering.get("alpha"),
        "memory_episodes": steering.get("memory_episodes"),
        "memory_windows": steered.get("n_entries"),
        "base_successes": int(base["n_success"]),
        "base_episodes": base_n,
        "base_success_rate": float(base["success_rate"]),
        "base_ci95": [base_low, base_high],
        "steered_successes": int(steered["n_success"]),
        "steered_episodes": steered_n,
        "steered_success_rate": float(steered["success_rate"]),
        "steered_ci95": [steered_low, steered_high],
        "improvement": improvement,
        "improvement_ci95": [diff_low, diff_high],
        "rescued": outcomes["rescued"],
        "lost": outcomes["regressed"],
        "paired_p_value": sign["p_value"],
        "base_mean_steps": float(np.mean([episode["n_steps"] for episode in base_eps])),
        "steered_mean_steps": float(np.mean([episode["n_steps"] for episode in steered_eps])),
        "retrieval_dtw": None if retrieval is None else retrieval.get("retrieval_dtw"),
        "recall_at_1": None if retrieval is None else retrieval.get("recall_at_1"),
        "consistent_harm": improvement < 0 and diff_high < 0,
    }


def macro_by_tier(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Unweighted mean of per-task rates. Pooled counts are recorded separately."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["tier"]].append(row)
    summary = {}
    for tier, items in grouped.items():
        base = [float(item["base_success_rate"]) for item in items]
        steered = [float(item["steered_success_rate"]) for item in items]
        improvement = [float(item["improvement"]) for item in items]
        summary[tier] = {
            "n_tasks": float(len(items)),
            "macro_base": float(np.mean(base)),
            "macro_steered": float(np.mean(steered)),
            "macro_improvement": float(np.mean(improvement)),
            "pooled_base": float(sum(item["base_successes"] for item in items) / sum(item["base_episodes"] for item in items)),
            "pooled_steered": float(
                sum(item["steered_successes"] for item in items) / sum(item["steered_episodes"] for item in items)
            ),
        }
    return summary


def write_plots(rows: list[dict[str, Any]], directory: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    colors = {"medium": "#1f77b4", "hard": "#ff7f0e", "very_hard": "#d62728"}
    paths = []

    def save(figure, name: str) -> None:
        path = directory / name
        figure.tight_layout()
        figure.savefig(path, dpi=140)
        plt.close(figure)
        paths.append(path)

    figure, axis = plt.subplots(figsize=(7.2, 4.8))
    for tier in ("medium", "hard", "very_hard"):
        subset = [row for row in rows if row["tier"] == tier]
        axis.scatter(
            [row["base_success_rate"] for row in subset],
            [row["improvement"] for row in subset],
            label=tier.replace("_", " "),
            color=colors[tier],
            s=36,
        )
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xlabel("Baseline success rate")
    axis.set_ylabel("Steered minus base success rate")
    axis.set_title("Steering improvement against the unsteered baseline")
    axis.legend(frameon=False)
    save(figure, "improvement_vs_baseline.png")

    figure, axis = plt.subplots(figsize=(7.2, 4.8))
    for tier in ("medium", "hard", "very_hard"):
        subset = [row for row in rows if row["tier"] == tier]
        axis.scatter(
            [row["p_calibration"] for row in subset],
            [row["alpha"] for row in subset],
            label=tier.replace("_", " "),
            color=colors[tier],
            s=36,
        )
    grid = np.linspace(0.0, 1.0, 200)
    from robot_memory.adaptive_steering import alpha_from_success

    axis.plot(grid, [alpha_from_success(float(value)) for value in grid], color="black", linewidth=1.0, label="alpha(p)")
    axis.set_xlabel("Calibration success rate")
    axis.set_ylabel("Steering exponent")
    axis.set_title("Adaptive exponent against calibration success")
    axis.legend(frameon=False)
    save(figure, "exponent_vs_baseline.png")

    ordered = sorted(rows, key=lambda row: (float(row["base_success_rate"]), row["task"]))
    figure, axis = plt.subplots(figsize=(10.5, 4.8))
    axis.bar(
        range(len(ordered)),
        [row["improvement"] for row in ordered],
        color=[colors[row["tier"]] for row in ordered],
    )
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xticks(range(len(ordered)), [row["task"].removesuffix("-v3") for row in ordered], rotation=90, fontsize=7)
    axis.set_ylabel("Success-rate improvement")
    axis.set_title("Per-task improvement, sorted by baseline success")
    save(figure, "improvement_by_task.png")

    figure, axis = plt.subplots(figsize=(7.2, 4.8))
    scored = [row for row in rows if row.get("retrieval_dtw") is not None]
    for tier in ("medium", "hard", "very_hard"):
        subset = [row for row in scored if row["tier"] == tier]
        axis.scatter(
            [row["retrieval_dtw"] for row in subset],
            [row["improvement"] for row in subset],
            label=tier.replace("_", " "),
            color=colors[tier],
            s=36,
        )
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xlabel("Offline retrieval DTW")
    axis.set_ylabel("Online success-rate improvement")
    axis.set_title("Retrieval quality against online improvement")
    axis.legend(frameon=False)
    save(figure, "retrieval_vs_improvement.png")
    return paths


def _fmt_rate(successes: int, total: int, low: float, high: float) -> str:
    return f"{successes}/{total} ({successes / total:.2f}, [{low:.2f}, {high:.2f}])"


def roster_section(document: dict[str, Any]) -> str:
    lines = [
        "# General-task compressor benchmark",
        "",
        "One shared prefix-output compressor is trained on all 50 Meta-World tasks.",
        "The representation is the VLM prefix output after the final RMSNorm, masked-mean pooled, then `Linear(input, 256) → GELU → Linear(256, 64)` and L2 normalization.",
        "The primary evaluation retrieves top-1 from a shared bank of 50 episodes from each of the 35 evaluation tasks, with no task filter. The flow weight is 1. The default exponent is `p = clip(r / beta, 0.05, 2)`, where `r` is the base success rate and `beta` is the retrieval cosine. The exponent column is the value stored with each recorded run.",
        "",
        "## Frozen roster",
        "",
        "The 35 evaluation tasks were frozen from the stage-1 survey, the stage-2 survey, and the 100-episode push-wall baseline of 75/100. A later success rate can disagree with a tier. It does not remove the task.",
        "",
    ]
    for note in document.get("notes") or []:
        lines.append(f"- {note}")
    lines.extend(["", "| Tier | Tasks |", "|---|---|"])
    for tier in ("medium", "hard", "very_hard", "easy"):
        names = ", ".join(f"`{task}`" for task in document["tiers"][tier])
        lines.append(f"| {tier.replace('_', ' ')} | {names} |")
    lines.extend(
        [
            "",
            "## Reach success signal",
            "",
            document["reach_v3_audit"]["survey_note"],
            "`reach-v3` stays in the very-hard evaluation set. Success is the environment flag. Episodes also store max reward so a high shaped reward on a failed episode stays visible.",
            "",
        ]
    )
    return "\n".join(lines)


def render_markdown(rows: list[dict[str, Any]], tiers: dict[str, dict[str, float]], provenance: dict[str, Any]) -> str:
    lines = [
        "## Per-task results",
        "",
        "| Task | Tier | Calibration | Exponent | Memory episodes | Memory windows | Base | Steered | Improvement | Rescued | Lost | Base steps | Steered steps | Retrieval DTW | Recall@1 |",
        "|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ordered = sorted(rows, key=lambda row: (["medium", "hard", "very_hard"].index(row["tier"]), row["task"]))
    for row in ordered:
        retrieval = "" if row["retrieval_dtw"] is None else f"{row['retrieval_dtw']:.3f}"
        recall = "" if row["recall_at_1"] is None else f"{row['recall_at_1']:.3f}"
        base = _fmt_rate(row["base_successes"], row["base_episodes"], row["base_ci95"][0], row["base_ci95"][1])
        steered = _fmt_rate(
            row["steered_successes"], row["steered_episodes"], row["steered_ci95"][0], row["steered_ci95"][1]
        )
        lines.append(
            "| {task} | {tier} | {p:.3f} | {alpha:.3f} | {memory} | {windows} | {base} | {steered} | {imp:+.3f} | {rescued} | {lost} | {bsteps:.1f} | {ssteps:.1f} | {retrieval} | {recall} |".format(
                task=row["task"],
                tier=row["tier"].replace("_", " "),
                p=float(row["p_calibration"]),
                alpha=float(row["alpha"]),
                memory=row["memory_episodes"],
                windows=row["memory_windows"],
                base=base,
                steered=steered,
                imp=row["improvement"],
                rescued=row["rescued"],
                lost=row["lost"],
                bsteps=row["base_mean_steps"],
                ssteps=row["steered_mean_steps"],
                retrieval=retrieval,
                recall=recall,
            )
        )
    lines.extend(["", "## Tier macro averages", "", "Macro averages give each task equal weight. Pooled rates are shown beside them.", ""])
    lines.append("| Tier | Tasks | Macro base | Macro steered | Macro improvement | Pooled base | Pooled steered |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for tier in ("medium", "hard", "very_hard"):
        if tier not in tiers:
            continue
        item = tiers[tier]
        lines.append(
            f"| {tier.replace('_', ' ')} | {int(item['n_tasks'])} | {item['macro_base']:.3f} | {item['macro_steered']:.3f} | {item['macro_improvement']:+.3f} | {item['pooled_base']:.3f} | {item['pooled_steered']:.3f} |"
        )
    if rows:
        harmed = [row["task"] for row in rows if row["consistent_harm"]]
        negative = [row["task"] for row in rows if row["improvement"] < 0]
        lines.extend(
            [
                "",
                "## What the shared compressor changes",
                "",
                "The compressor is the same checkpoint on every task. Differences in the success-rate change therefore mix the shared representation with the task's baseline difficulty and its exponent.",
                "The improvement-versus-baseline plot is colored by the frozen tier so a gain on a medium task is not read as the same result as a gain on a very-hard task.",
                "",
                f"Tasks with a lower steered rate: {', '.join(negative) if negative else 'none'}.",
                f"Tasks whose scene-clustered 95% interval for the improvement lies entirely below zero: {', '.join(harmed) if harmed else 'none'}.",
                "",
                "A negative interval means the paired episodes, with repeated noises kept inside their scene, do not support a gain. Those tasks stay in the table.",
                "",
            ]
        )
    lines.extend(["", "## Reproducibility", ""])
    for key in (
        "git_commit",
        "lerobot_commit",
        "policy",
        "policy_revision",
        "checkpoint_sha256",
        "seed",
    ):
        if key in provenance:
            lines.append(f"- {key}: `{provenance[key]}`")
    commands = provenance.get("commands") or []
    if commands:
        lines.extend(["", "Commands:", "", "```bash"])
        lines.extend(commands)
        lines.append("```")
    lines.append("")
    return "\n".join(lines)


def expected_eval_tasks(rows: list[dict[str, Any]]) -> None:
    found = [row["task"] for row in rows]
    if found != sorted(found):
        pass
    missing = [task for task in EVAL_TASKS if task not in set(found)]
    if missing:
        raise ValueError(f"report is missing {len(missing)} evaluation tasks, starting with {missing[:5]}")


def finite(value: float) -> bool:
    return math.isfinite(float(value))
