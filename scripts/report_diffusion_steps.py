#!/usr/bin/env python3
"""Summarize a paired denoising sweep on its common completed episode set."""

from __future__ import annotations

import argparse
import random
import statistics
from pathlib import Path

from run_diffusion_steps import ARMS, REFERENCE, read_json, read_rows, result_path, validated_rows, write_json


def quantile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    rank = fraction * (len(ordered) - 1)
    index = int(rank)
    return ordered[index] + (rank - index) * (ordered[min(index + 1, len(ordered) - 1)] - ordered[index])


def paired_estimate(values_by_task, draws, rng):
    """Keep tasks fixed and resample paired episode contrasts within each task."""
    if not values_by_task:
        return None
    estimate = statistics.mean(statistics.mean(values) for values in values_by_task)
    bootstrap = [
        sum(sum(rng.choices(values, k=len(values))) / len(values) for values in values_by_task) / len(values_by_task)
        for _ in range(draws)
    ]
    return {"difference": estimate, "ci95": [quantile(bootstrap, q) for q in (.025, .975)]}


def smoke_checks(plan, rows, conditions):
    mismatches = []
    reproduction = []
    published_subset = []
    if plan["stage"] != "smoke":
        return None
    for task in plan["tasks"]:
        for episode_id in plan["episodes"][task]:
            hashes = {}
            for (steps, arm), task_rows in rows[task].items():
                row = task_rows.get(episode_id)
                if row is None:
                    continue
                for index, replan in enumerate(row["flow_plans"]):
                    hashes.setdefault(index, {})[f"{steps}:{arm}"] = replan.get("noise_sha256")
            for index, values in hashes.items():
                if None in values.values() or len(set(values.values())) > 1:
                    mismatches.append({"task": task, "episode_id": episode_id, "replan": index, "hashes": values})
        for steps, arm in conditions:
            if steps != 10:
                continue
            published = {r["episode_id"]: r for r in read_rows(REFERENCE / task / f"{ARMS[arm]}.jsonl")}
            for episode_id, scene in plan["episodes"][task].items():
                reference = published[episode_id]
                if any(reference[key] != value for key, value in scene.items()):
                    raise SystemExit(f"Published scene or seed mismatch for {episode_id}")
                published_subset.append({
                    "task": task, "arm": arm, "episode_id": episode_id,
                    "success": reference["success"], "length": reference["n_steps"], **scene,
                })
            for episode_id, row in rows[task][steps, arm].items():
                reference = published[episode_id]
                keys = ("seed", "noise_seed", "config_fingerprint", "success", "n_steps")
                diff = {key: [reference.get(key), row[key]] for key in keys if reference.get(key) != row[key]}
                reproduction.append({"task": task, "arm": arm, "episode_id": episode_id, "differences": diff})
    first_replans = sum(
        all(episode_id in rows[task][condition] for condition in conditions)
        for task in plan["tasks"] for episode_id in plan["episodes"][task]
    )
    return {"fully_paired_first_replans": first_replans, "noise_mismatches": mismatches,
            "published_10_step_comparison": reproduction, "published_10_step_subset": published_subset}


def summarize(output, plan, draws):
    conditions = [(steps, arm) for steps in plan["steps"] for arm in plan["arms"]]
    rows = {
        task: {c: validated_rows(result_path(output, task, *c), plan, task, *c) for c in conditions}
        for task in plan["tasks"]
    }
    common = {
        task: [eid for eid in plan["episodes"][task] if all(eid in rows[task][c] for c in conditions)]
        for task in plan["tasks"]
    }
    coverage = {}
    rng = random.Random(6758)
    for task, ids in common.items():
        coverage[task] = {
            "tier": plan["tiers"][task], "expected": len(plan["episodes"][task]), "common": len(ids),
            "completed": {f"{n}:{arm}": len(rows[task][n, arm]) for n, arm in conditions},
            "missing": {
                f"{n}:{arm}": [eid for eid in plan["episodes"][task] if eid not in rows[task][n, arm]]
                for n, arm in conditions
            },
            "paired_episode_ids": ids,
        }
    arms = {}
    for n, arm in conditions:
        per_task = {task: [rows[task][n, arm][eid] for eid in ids] for task, ids in common.items() if ids}
        episodes = [row for task_rows in per_task.values() for row in task_rows]
        steady = [r for row in episodes for r in row["flow_plans"] if not r.get("warmup")]
        latency = [p["inference_seconds"] * 1000 for p in steady]
        denoise = [p["denoise_seconds"] * 1000 for p in steady if p.get("denoise_seconds") is not None]
        rates = {task: statistics.mean(row["success"] for row in task_rows) for task, task_rows in per_task.items()}
        arms[f"{n}:{arm}"] = {
            "task_macro_success": statistics.mean(rates.values()) if rates else None,
            "episodes": len(episodes), "per_task_success": rates, "latency_samples": len(latency),
            "latency_ms_p50": quantile(latency, .5), "latency_ms_p95": quantile(latency, .95),
            "denoiser_ms_p50": quantile(denoise, .5), "denoiser_ms_p95": quantile(denoise, .95),
            "episode_wall_seconds_mean": statistics.mean(r["wall_seconds"] for r in episodes) if episodes else None,
            "replans": sum(r["n_replans"] for r in episodes),
            "denoiser_calls": sum(r["denoiser_calls"] for r in episodes),
            "prefix_calls": sum(r["prefix_calls"] for r in episodes),
            "extra_backbone_calls": sum(r["extra_backbone_calls"] for r in episodes),
        }

    comparisons = {}
    base_latency = arms.get("10:base", {}).get("latency_ms_p50")
    for n in sorted(plan["steps"]):
        if n >= 10 or 10 not in plan["steps"]:
            continue
        base, memory, base10, memory10 = (n, "base"), (n, "last_h"), (10, "base"), (10, "last_h")
        contrasts = {
            "base_step_cost": {base: 1, base10: -1},
            "memory_step_cost": {memory: 1, memory10: -1},
            "memory_gain": {memory: 1, base: -1},
            "practical_tradeoff": {memory: 1, base10: -1},
            "sensitivity_interaction": {memory: 1, memory10: -1, base: -1, base10: 1},
        }
        for name, coefficients in contrasts.items():
            task_values = {
                task: [sum(w * rows[task][condition][eid]["success"] for condition, w in coefficients.items())
                       for eid in ids]
                for task, ids in common.items() if ids
            }
            comparisons[f"{n}:{name}"] = {
                "macro": paired_estimate(list(task_values.values()), draws, rng),
                "per_task": {task: paired_estimate([values], draws, rng) for task, values in task_values.items()},
            }
        latency = arms[f"{n}:last_h"]["latency_ms_p50"]
        comparisons[f"{n}:practical_tradeoff"]["median_latency_ratio_to_base10"] = (
            latency / base_latency if latency is not None and base_latency else None
        )
    tier_coverage = {}
    for tier in sorted(set(plan["tiers"].values())):
        members = [v for v in coverage.values() if v["tier"] == tier]
        tier_coverage[tier] = {
            "tasks_with_pairs": sum(v["common"] > 0 for v in members), "tasks_planned": len(members),
            "common_episode_ids": sum(v["common"] for v in members),
            "planned_episode_ids": sum(v["expected"] for v in members),
        }
    failures = output / "failed_conditions.json"
    preflight = output / "preflight_failure.json"
    return {
        "stage": plan["stage"], "coverage": coverage, "tier_coverage": tier_coverage, "arms": arms,
        "comparisons": comparisons, "bootstrap_draws": draws, "bootstrap_seed": 6758,
        "failed_conditions": read_json(failures) if failures.exists() else [],
        "preflight_failure": read_json(preflight) if preflight.exists() else None,
        "smoke_checks": smoke_checks(plan, rows, conditions),
    }


def markdown(summary):
    def number(value, scale=1):
        return "—" if value is None else f"{value * scale:.1f}"

    lines = [
        "# Paired SmolVLA denoising sweep", "",
        "Success is the task-macro mean over the episode IDs available in every planned condition.",
        "The 95% percentile bootstrap keeps tasks fixed and resamples paired episodes within each task.",
        "Comparisons are exploratory. No noninferiority margin was specified.", "",
        "| Steps and arm | Paired episodes | Success (%) | Latency p50 / p95 (ms) | Denoiser p50 / p95 (ms) | Mean episode wall time (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, arm in summary["arms"].items():
        lines.append(
            f"| {name} | {arm['episodes']} | {number(arm['task_macro_success'], 100)} | "
            f"{number(arm['latency_ms_p50'])} / {number(arm['latency_ms_p95'])} | "
            f"{number(arm['denoiser_ms_p50'])} / {number(arm['denoiser_ms_p95'])} | "
            f"{number(arm['episode_wall_seconds_mean'])} |"
        )
    lines += ["", "| Tier | Tasks with pairs / planned | Paired / planned episode IDs |", "|---|---:|---:|"]
    for tier, row in summary["tier_coverage"].items():
        lines.append(f"| {tier} | {row['tasks_with_pairs']} / {row['tasks_planned']} | "
                     f"{row['common_episode_ids']} / {row['planned_episode_ids']} |")
    lines += ["", "| Task | Tier | Common / planned |", "|---|---|---:|"]
    for task, row in summary["coverage"].items():
        lines.append(f"| {task} | {row['tier']} | {row['common']} / {row['expected']} |")
    lines += ["", "| Steps and contrast | Change (pp) | 95% CI (pp) | p50 latency / Base(10) |", "|---|---:|---:|---:|"]
    for name, row in summary["comparisons"].items():
        result = row["macro"]
        if result is not None:
            low, high = result["ci95"]
            ratio = row.get("median_latency_ratio_to_base10")
            lines.append(f"| {name} | {result['difference'] * 100:+.1f} | "
                         f"[{low * 100:+.1f}, {high * 100:+.1f}] | "
                         f"{'—' if ratio is None else f'{ratio:.2f}×'} |")
    valid_times = {name: arm for name, arm in summary["arms"].items() if arm["latency_ms_p50"] is not None}
    if valid_times:
        fastest = min(valid_times, key=lambda name: valid_times[name]["latency_ms_p50"])
        lines += ["", f"{fastest} had the lowest measured median latency on the paired slice."]
    else:
        lines += ["", "The paired slice contains no steady-state latency observations."]
    if summary["smoke_checks"] is not None:
        smoke = summary["smoke_checks"]
        published = smoke["published_10_step_comparison"]
        lines += ["", f"Smoke audit covered {smoke['fully_paired_first_replans']} fully paired first replans. "
                  f"There were {len(smoke['noise_mismatches'])} noise mismatches and "
                  f"{sum(bool(row['differences']) for row in published)} published-row discrepancies "
                  f"among {len(published)} 10-step comparisons."]
    if summary["preflight_failure"]:
        lines += ["", f"Runtime preflight stopped execution. {summary['preflight_failure']['error']}"]
    lines += ["", f"Recorded condition failures in the latest invocation: {len(summary['failed_conditions'])}.",
              "Per-task contrasts, missing episode IDs, and smoke discrepancies are in analysis.json."]
    return "\n".join(lines) + "\n"


def plot(output, summary, steps):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for arm, label in (("base", "Base"), ("last_h", "Memory")):
        measured = [(n, summary["arms"][f"{n}:{arm}"]) for n in sorted(steps)]
        success = [(n, row["task_macro_success"] * 100) for n, row in measured if row["task_macro_success"] is not None]
        timings = [(row["latency_ms_p50"], row["task_macro_success"] * 100) for _, row in measured
                   if row["latency_ms_p50"] is not None]
        for axis, pairs in zip(axes, (success, timings)):
            if pairs:
                axis.plot(*zip(*pairs), "o-", label=label)
                axis.legend()
    axes[0].set(xlabel="Denoising steps", ylabel="Task-macro success (%)", xticks=sorted(steps))
    axes[1].set(xlabel="Median inference latency (ms)", ylabel="Task-macro success (%)")
    fig.savefig(output / "success_latency.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
    metadata = args.output / "metadata.json"
    plan = read_json(metadata if metadata.exists() else args.output / "plan.json")
    summary = summarize(args.output, plan, args.draws)
    write_json(args.output / "analysis.json", summary)
    (args.output / "report.md").write_text(markdown(summary))
    if not args.no_plots and any(arm["episodes"] for arm in summary["arms"].values()):
        plot(args.output, summary, plan["steps"])
    if summary["smoke_checks"] and summary["smoke_checks"]["noise_mismatches"]:
        raise SystemExit("Smoke noise audit found mismatches. See analysis.json.")


if __name__ == "__main__":
    main()
