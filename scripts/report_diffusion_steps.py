#!/usr/bin/env python3
"""Summarize a paired denoising sweep on its common completed episode set."""

from __future__ import annotations

import argparse
import math
import random
import statistics
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

from run_diffusion_steps import ARMS, REFERENCE, read_json, read_rows, result_path, validated_rows, write_json
from robot_memory.adaptive_steering import steering_exponent


def quantile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    rank = fraction * (len(ordered) - 1)
    index = int(rank)
    return ordered[index] + (rank - index) * (ordered[min(index + 1, len(ordered) - 1)] - ordered[index])


def write_artifact(path, build, mode):
    """Publish analysis artifacts without following existing output symlinks."""
    temporary = None
    try:
        with NamedTemporaryFile(mode=mode, dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            build(handle)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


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


def finite(value, lower=-math.inf, upper=math.inf):
    return type(value) in (int, float) and math.isfinite(value) and lower <= value <= upper


def matches_grid(values, expected):
    return (isinstance(values, list) and len(values) == len(expected)
            and all(finite(v) and math.isclose(v, x, rel_tol=0, abs_tol=1e-7)
                    for v, x in zip(values, expected)))


def audit_episode(row, steps, arm, calibration, execute, audit_noise, cuda):
    """Reject malformed scientific observations before they enter an estimate."""
    expected_grid = [1 - index / steps for index in range(steps)]
    if not matches_grid(row.get("flow_time_grid"), expected_grid):
        return "unexpected flow time grid"
    for key in ("sum_reward", "max_reward"):
        if not finite(row.get(key)):
            return f"nonfinite or missing {key}"
    for key in ("wall_seconds", "environment_reset_seconds", "environment_step_seconds"):
        if not finite(row.get(key), 0):
            return f"invalid or missing {key}"
    if cuda and (type(row.get("peak_cuda_allocated_bytes")) is not int or row["peak_cuda_allocated_bytes"] <= 0):
        return "invalid or missing CUDA peak allocation"
    if row["n_replans"] != math.ceil(row["n_steps"] / execute):
        return "replan count disagrees with episode length and action horizon"
    if arm == "last_h" and row.get("n_steered_chunks") != row["n_replans"]:
        return "retrieval was not recorded for every replan"
    if (row["denoiser_calls"], row["prefix_calls"], row["extra_backbone_calls"]) != (
        steps * row["n_replans"], row["n_replans"], 0,
    ):
        return "episode call counts disagree with the planned budget"
    for index, replan in enumerate(row["flow_plans"]):
        if not isinstance(replan, dict):
            return f"invalid replan {index}"
        if any(replan.get(key) != expected for key, expected in (
            ("noise_draws", 1), ("denoiser_calls", steps), ("prefix_calls", 1), ("extra_backbone_calls", 0),
        )):
            return f"unexpected call counts at replan {index}"
        if type(replan.get("warmup")) is not bool:
            return f"invalid warm-up marker at replan {index}"
        for key in ("inference_seconds", "retrieval_seconds"):
            if not finite(replan.get(key), 0) or (key == "inference_seconds" and replan[key] == 0):
                return f"invalid or missing {key} at replan {index}"
        denoise = replan.get("denoise_seconds")
        if (cuda or denoise is not None) and not finite(denoise, 0):
            return f"invalid denoise_seconds at replan {index}"
        if audit_noise:
            noise_hash = replan.get("noise_sha256")
            if not isinstance(noise_hash, str) or len(noise_hash) != 64 or any(
                digit not in "0123456789abcdef" for digit in noise_hash
            ):
                return f"invalid initial-noise digest at replan {index}"
            if not matches_grid(replan.get("times"), expected_grid):
                return f"unexpected observed time grid at replan {index}"
        weights = replan.get("prefix_weights")
        if not isinstance(weights, list) or len(weights) != steps or not all(finite(v, 0, 1) for v in weights):
            return f"invalid steering weights at replan {index}"
        if arm == "base":
            if any(weights) or replan["retrieval_seconds"] != 0:
                return f"base arm used retrieval or steering at replan {index}"
            continue
        cosine = replan.get("retrieval_cosine")
        if not finite(cosine, -1.000001, 1.000001):
            return f"invalid retrieval cosine at replan {index}"
        exponent = float(f"{steering_exponent(calibration, cosine):.8f}")
        schedule = f"pow:{exponent:g}"
        if replan.get("steering_schedule") != schedule or any(
            not math.isclose(w, t ** float(schedule[4:]), rel_tol=1e-5, abs_tol=1e-7)
            for w, t in zip(weights, row["flow_time_grid"])
        ):
            return f"steering schedule or weights disagree with calibration at replan {index}"
    return None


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
            path = REFERENCE / task / f"{ARMS[arm]}.jsonl"
            published = {r["episode_id"]: r for r in read_rows(path)}
            for episode_id, scene in plan["episodes"][task].items():
                reference = published.get(episode_id)
                if reference is None or any(reference.get(key) != value for key, value in scene.items()):
                    raise SystemExit(f"Published scene or seed mismatch for {episode_id} in {path}")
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


def project_full_runtime(plan, arms, completed, progress):
    """Scale rollout and worker-startup costs separately from a complete pilot."""
    if not (plan["stage"] == "pilot" and completed == 1600 and len(plan["tasks"]) == 8
            and set(plan["steps"]) == {4, 6, 8, 10} and plan.get("limit") == 25):
        return None
    pilot_rollout_seconds = sum(row["episode_wall_seconds_total"] for row in arms.values())
    rollout_hours = pilot_rollout_seconds / completed * 28000 / 3600
    attempts = (progress or {}).get("condition_attempts", [])
    startup_hours = None
    if len(attempts) == 64 and all(
        row.get("completed_episodes") == 25 and row.get("exit_code") == 0
        and not row.get("interrupted") and finite(row.get("elapsed_seconds"), 0) for row in attempts
    ):
        worker_seconds = sum(row["elapsed_seconds"] for row in attempts)
        startup_hours = max(0, worker_seconds - pilot_rollout_seconds) / len(attempts) * 280 / 3600
    return {"rollout_hours": rollout_hours, "worker_overhead_hours": startup_hours,
            "total_hours": rollout_hours + startup_hours if startup_hours is not None else None}


def summarize(output, plan, draws):
    tasks, steps, arms = (plan[key] for key in ("tasks", "steps", "arms"))
    if (plan["stage"] not in {"smoke", "pilot", "full"} or not tasks or len(set(tasks)) != len(tasks)
            or not steps or any(type(n) is not int or n < 1 for n in steps) or len(set(steps)) != len(steps)
            or len(arms) != len(ARMS) or set(arms) != set(ARMS)
            or any(not plan["episodes"].get(task) for task in tasks)):
        raise SystemExit(f"Invalid task, episode, budget, or arm selection in {output} metadata")
    conditions = [(steps, arm) for steps in plan["steps"] for arm in plan["arms"]]
    cuda = plan.get("device", "").startswith("cuda")
    warmup_replans = plan.get("runtime", {}).get("warmup_replans_per_task_arm", 0)
    rows = {
        task: {c: validated_rows(result_path(output, task, *c), plan, task, *c) for c in conditions}
        for task in plan["tasks"]
    }
    for task, timelines in rows.items():
        for (steps, arm), task_rows in timelines.items():
            path = result_path(output, task, steps, arm)
            for eid, row in task_rows.items():
                error = audit_episode(row, steps, arm, float(plan["calibration"][task]),
                                      plan["protocol"]["execute"], plan["protocol"]["audit_noise"], cuda)
                if error:
                    raise SystemExit(f"Malformed observation in {path} ({eid}): {error}")
            observed = (replan for row in task_rows.values() for replan in row["flow_plans"])
            if any(not replan["warmup"] for replan in islice(observed, warmup_replans)):
                raise SystemExit(f"Missing initial warm-up markers in {path}")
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
        steady = [r for row in episodes for r in row["flow_plans"] if not r["warmup"]]
        rates = {task: statistics.mean(row["success"] for row in task_rows) for task, task_rows in per_task.items()}
        arms[f"{n}:{arm}"] = {
            "task_macro_success": statistics.mean(rates.values()) if rates else None,
            "episodes": len(episodes), "per_task_success": rates, "latency_samples": len(steady),
            "episode_wall_seconds_mean": statistics.mean(r["wall_seconds"] for r in episodes) if episodes else None,
            "episode_wall_seconds_total": sum(r["wall_seconds"] for r in episodes),
            "environment_reset_seconds_mean": statistics.mean(r["environment_reset_seconds"] for r in episodes)
            if episodes else None,
            "environment_step_seconds_mean": statistics.mean(r["environment_step_seconds"] for r in episodes)
            if episodes else None,
            "replans": sum(r["n_replans"] for r in episodes),
            "denoiser_calls": sum(r["denoiser_calls"] for r in episodes),
            "prefix_calls": sum(r["prefix_calls"] for r in episodes),
            "extra_backbone_calls": sum(r["extra_backbone_calls"] for r in episodes),
            "peak_cuda_allocated_bytes": max((r["peak_cuda_allocated_bytes"] for r in episodes
                                               if r.get("peak_cuda_allocated_bytes") is not None), default=None),
        }
        for field, metric in (("inference_seconds", "latency"), ("denoise_seconds", "denoiser"),
                              ("retrieval_seconds", "retrieval")):
            samples = [p[field] * 1000 for p in steady if p.get(field) is not None]
            for name, fraction in (("p50", .5), ("p95", .95)):
                arms[f"{n}:{arm}"][f"{metric}_ms_{name}"] = quantile(samples, fraction)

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
    progress_path = output / "progress.json"
    progress = read_json(progress_path) if progress_path.exists() else None
    completed = sum(sum(item["completed"].values()) for item in coverage.values())
    planned = sum(item["expected"] * len(conditions) for item in coverage.values())
    failed = read_json(failures) if failures.exists() else []
    unresolved_failures = [row for row in failed if not row.get("resolved", False)]
    preflight_failure = read_json(preflight) if preflight.exists() else None
    smoke = smoke_checks(plan, rows, conditions)
    if smoke is not None:
        smoke["passed"] = (
            completed == planned and not unresolved_failures and not preflight_failure and not smoke["noise_mismatches"]
            and (progress is None or progress.get("status") == "complete")
            and all(arm["latency_samples"] > 0 for arm in arms.values())
        )
    return {
        "stage": plan["stage"], "coverage": coverage, "tier_coverage": tier_coverage, "arms": arms,
        "comparisons": comparisons, "bootstrap_draws": draws, "bootstrap_seed": 6758,
        "coverage_complete": completed == planned, "completed_rollouts": completed, "planned_rollouts": planned,
        "progress": progress, "failed_conditions": failed, "unresolved_failures": unresolved_failures,
        "preflight_failure": preflight_failure,
        "smoke_checks": smoke,
        "full_runtime_projection": project_full_runtime(plan, arms, completed, progress),
    }


def markdown(summary):
    def number(value, scale=1):
        return "—" if value is None else f"{value * scale:.1f}"

    lines = [
        "# Paired SmolVLA denoising sweep", "",
        f"Completed {summary['completed_rollouts']} of {summary['planned_rollouts']} planned rollouts.",
        "Success is the task-macro mean over the episode IDs available in every planned condition.",
        "The 95% percentile bootstrap keeps tasks fixed and resamples paired episodes within each task.",
        "Comparisons are exploratory. No noninferiority margin was specified.",
        "Latency percentiles pool steady-state replans from the common episode slice. Arms can visit different observations and contribute different numbers of replans.",
        "Environment step time includes any observation rendering performed by the simulator.", "",
        "| Steps and arm | Paired episodes | Success (%) | Steady-state samples | Latency p50 / p95 (ms) | Denoiser p50 / p95 (ms) | Retrieval p50 / p95 (ms) | Mean reset + step time (s) | Mean episode wall time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, arm in summary["arms"].items():
        lines.append(
            f"| {name} | {arm['episodes']} | {number(arm['task_macro_success'], 100)} | {arm['latency_samples']} | "
            f"{number(arm['latency_ms_p50'])} / {number(arm['latency_ms_p95'])} | "
            f"{number(arm['denoiser_ms_p50'])} / {number(arm['denoiser_ms_p95'])} | "
            f"{number(arm['retrieval_ms_p50'])} / {number(arm['retrieval_ms_p95'])} | "
            f"{number(arm['environment_reset_seconds_mean'])} + {number(arm['environment_step_seconds_mean'])} | "
            f"{number(arm['episode_wall_seconds_mean'])} |"
        )
    if not summary["coverage_complete"]:
        lines += ["", "Coverage is incomplete. The common-slice estimates can change as pending conditions finish."]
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
        status = "PASS" if smoke["passed"] else "FAIL"
        lines += ["", f"Smoke protocol audit **{status}**. {smoke['fully_paired_first_replans']} fully paired first replans. "
                  f"There were {len(smoke['noise_mismatches'])} noise mismatches and "
                  f"{sum(bool(row['differences']) for row in published)} published-row discrepancies "
                  f"among {len(published)} 10-step comparisons. Review historical outcome and length discrepancies before the pilot."]
    if summary["preflight_failure"]:
        lines += ["", f"Runtime preflight stopped execution. {summary['preflight_failure']['error']}"]
    projection = summary["full_runtime_projection"]
    if projection is not None:
        lines += ["", f"The complete pilot projects roughly {projection['rollout_hours']:.1f} hours for "
                  "28,000 rollouts. Task mix and trajectory lengths can change the actual runtime."]
        if projection["total_hours"] is not None:
            lines += [f"The estimate is {projection['total_hours']:.1f} hours including "
                      f"{projection['worker_overhead_hours']:.1f} hours of projected worker overhead."]
    lines += ["", f"Recorded {len(summary['failed_conditions'])} condition failures across invocations. "
              f"{len(summary['unresolved_failures'])} remain unresolved.",
              "Per-task contrasts, missing episode IDs, and smoke discrepancies are in analysis.json."]
    return "\n".join(lines) + "\n"


def plot(output, summary, steps):
    import matplotlib

    matplotlib.use("Agg")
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
    if not summary["coverage_complete"]:
        fig.suptitle("Partial paired coverage")
    try:
        write_artifact(output / "success_latency.png", lambda file: fig.savefig(file, format="png", dpi=180), "wb")
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--require-complete", action="store_true", help="Exit nonzero on partial coverage.")
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
    if args.output.resolve().is_relative_to(REFERENCE.resolve()):
        parser.error("choose a sweep report directory outside the published reference results")
    metadata = args.output / "metadata.json"
    plan_file = metadata if metadata.exists() else args.output / "plan.json"
    try:
        plan = read_json(plan_file)
        summary = summarize(args.output, plan, args.draws)
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise SystemExit(f"Cannot analyze run at {args.output}: {error}") from error
    write_json(args.output / "analysis.json", summary)
    write_artifact(args.output / "report.md", lambda file: file.write(markdown(summary)), "w")
    if not args.no_plots and any(arm["episodes"] for arm in summary["arms"].values()):
        plot(args.output, summary, plan["steps"])
    if summary["smoke_checks"] and not summary["smoke_checks"]["passed"]:
        raise SystemExit("Smoke protocol audit failed. See report.md and analysis.json.")
    if args.require_complete and not summary["coverage_complete"]:
        raise SystemExit("Run coverage is incomplete. See report.md and analysis.json.")


if __name__ == "__main__":
    main()
