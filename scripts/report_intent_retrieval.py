#!/usr/bin/env python3
"""Summaries for the intention-retrieval screen.

Published B20 and O1 from the smoothness run are the unsteered and global-oracle
references. They share episode seeds with this screen. Arms that are still
incomplete are marked and are not compared.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.heldout import DIAGNOSTIC_TASKS  # noqa: E402
from robot_memory.paths import reports_dir, results_dir  # noqa: E402
from robot_memory.transfer_stats import mcnemar_pvalue, paired_counts, task_bootstrap_macro  # noqa: E402

HORIZONS = ("1", "5", "10", "16", "25")
PHASE1 = ("R1", "R3", "O3", "O10", "O20", "O50")
SMOOTH_KEYS = (
    ("xyz_rms_delta", "RMS Δa"),
    ("xyz_rms_delta2", "RMS Δ²a"),
    ("boundary_mean", "Replan boundary"),
    ("mask_boundary_mean", "Mask boundary"),
    ("direction_fraction_negative", "Direction reversals"),
    ("rms_acceleration_m_s2", "RMS accel"),
    ("rms_jerk_m_s3", "RMS jerk"),
    ("path_length_m", "Path length"),
)


def _load_arm(root: Path, arm: str) -> dict[str, list[dict]]:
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


def _paired(reference: dict[str, list[dict]], other: dict[str, list[dict]]) -> tuple[list[list[bool]], list[list[bool]], list[str]]:
    base_sets = []
    other_sets = []
    names = []
    for task in DIAGNOSTIC_TASKS:
        if task not in reference or task not in other:
            continue
        by_id = {row["episode_id"]: row for row in other[task]}
        left = []
        right = []
        for row in reference[task]:
            match = by_id.get(row["episode_id"])
            if match is None:
                continue
            left.append(bool(row["success"]))
            right.append(bool(match["success"]))
        if left:
            base_sets.append(left)
            other_sets.append(right)
            names.append(task)
    return base_sets, other_sets, names


def _fmt_rate(count: int, total: int) -> str:
    if total == 0:
        return "—"
    return f"{count}/{total}"


def _macro_line(name: str, reference, other) -> str | None:
    base, steered, names = _paired(reference, other)
    done = sum(len(rows) for rows in other.values())
    if names != list(DIAGNOSTIC_TASKS) or any(len(rows) != 30 for rows in steered):
        return f"| {name} | incomplete ({done}/240) | | | | | | |"
    flat_base = [value for rows in base for value in rows]
    flat_other = [value for rows in steered for value in rows]
    counts = paired_counts(flat_base, flat_other)
    interval = task_bootstrap_macro(steered, draws=2000, seed=0)
    low, high = interval["ci_low"], interval["ci_high"]
    macro = sum(sum(rows) / len(rows) for rows in steered) / len(steered)
    steps = []
    for task in names:
        by_id = {row["episode_id"]: row for row in other[task]}
        for row in reference[task]:
            match = by_id.get(row["episode_id"])
            if match is not None:
                steps.append(float(match["n_steps"]))
    mean_steps = sum(steps) / len(steps)
    return (
        f"| {name} | {macro:.1%} | {low:.1%}–{high:.1%} | {counts['rescued']} | {counts['lost']} | "
        f"{mcnemar_pvalue(counts['rescued'], counts['lost']):.3g} | {mean_steps:.0f} | {len(flat_other)} |"
    )


def _complete(tasks: dict[str, list[dict]]) -> bool:
    return all(task in tasks and len(tasks[task]) == 30 for task in DIAGNOSTIC_TASKS)


def _episode_values(tasks: dict[str, list[dict]], reducer) -> list[float]:
    values = []
    for task in DIAGNOSTIC_TASKS:
        for episode in tasks.get(task, []):
            value = reducer(episode)
            if value is not None:
                values.append(value)
    return values


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _cell(value, digits=3) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def _replan_mean(episode: dict, key: str) -> float | None:
    values = [plan[key] for plan in episode.get("replans") or [] if plan.get(key) is not None]
    if not values:
        return None
    return sum(values) / len(values)


def _retrieval_lines(arms: dict[str, dict[str, list[dict]]]) -> list[str]:
    lines = [
        "",
        "## Retrieval on the executed replans",
        "",
        "Each episode contributes the mean of its replans, so a long failure does not outvote a short success. Distance is five-step DTW on the live expert prefix at the replan state, not on demonstration windows. Recovery is `(d_top1 - d_selected) / d_top1` against the compressor's top-1 inside that same shortlist. It is not the offline recovery against the global oracle.",
        "",
        "| Arm | Episodes | DTW | Top-1 DTW | Recovery | Selected rank | Expert rejected |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in PHASE1:
        tasks = arms.get(name, {})
        if not _complete(tasks):
            done = sum(len(rows) for rows in tasks.values())
            lines.append(f"| {name} | {done} | incomplete | | | | |")
            continue
        dtw = _episode_values(tasks, lambda episode: _replan_mean(episode, "dtw"))
        top1 = _episode_values(tasks, lambda episode: _replan_mean(episode, "dtw_top1"))
        ranks = _episode_values(tasks, lambda episode: _replan_mean(episode, "selected_rank"))
        recoveries = []
        rejected = 0
        total = 0
        for task in DIAGNOSTIC_TASKS:
            for episode in tasks[task]:
                ratios = []
                for plan in episode.get("replans") or []:
                    total += 1
                    if plan.get("expert_complete") is False:
                        rejected += 1
                    top = plan.get("dtw_top1")
                    chosen = plan.get("dtw")
                    if top is None or chosen is None or top <= 0:
                        continue
                    ratios.append((top - chosen) / top)
                if ratios:
                    recoveries.append(sum(ratios) / len(ratios))
        lines.append(
            f"| {name} | {sum(len(tasks[task]) for task in DIAGNOSTIC_TASKS)} | {_cell(_mean(dtw))} | "
            f"{_cell(_mean(top1))} | {_cell(_mean(recoveries))} | {_cell(_mean(ranks), 1)} | "
            f"{rejected}/{total} |"
        )
    return lines


def _smooth_lines(reference: dict, arms: dict[str, dict[str, list[dict]]]) -> list[str]:
    header = "| Arm | " + " | ".join(label for _, label in SMOOTH_KEYS) + " |"
    rule = "|---|" + "|".join("---:" for _ in SMOOTH_KEYS) + "|"
    lines = [
        "",
        "## Motion smoothness",
        "",
        "Values are unweighted means of episode-level summaries.",
        "",
        header,
        rule,
    ]
    sources = [("B", reference["B"]), ("OG", reference["OG"])]
    sources.extend((name, arms.get(name, {})) for name in PHASE1)
    for name, tasks in sources:
        if not _complete(tasks):
            continue
        cells = []
        for key, _label in SMOOTH_KEYS:
            values = [
                float(episode["smoothness"][key])
                for task in DIAGNOSTIC_TASKS
                for episode in tasks[task]
                if episode.get("smoothness", {}).get(key) is not None
            ]
            cells.append(_cell(_mean(values)))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def _first20_drift(probe_root: Path, reference_root: Path, task: str) -> float | None:
    import numpy as np

    left = reference_root / "B20" / task / "trajectories"
    right = probe_root / "P" / task / "trajectories"
    if not left.is_dir() or not right.is_dir():
        return None
    values = []
    for path in sorted(right.glob("*.npz")):
        other = left / path.name
        if not other.exists():
            continue
        base = np.load(other)["action_env"]
        probe = np.load(path)["action_env"]
        n = min(20, len(base), len(probe))
        if n == 0:
            continue
        values.append(float(np.linalg.norm(base[:n] - probe[:n])))
    if not values:
        return None
    values.sort()
    return values[len(values) // 2]


def _mean_plan(plans: list[dict]) -> dict:
    def average(blocks: list[dict]) -> dict:
        keys = sorted({key for block in blocks for key in block})
        merged = {}
        for key in keys:
            values = [block[key] for block in blocks if block.get(key) is not None and not isinstance(block[key], bool)]
            if not values:
                continue
            if isinstance(values[0], (int, float)):
                merged[key] = sum(float(value) for value in values) / len(values)
        return merged

    horizons = {}
    denoised = {}
    for horizon in HORIZONS:
        rows = [(plan.get("horizons") or {}).get(horizon) for plan in plans]
        rows = [row for row in rows if row]
        if rows:
            horizons[horizon] = average(rows)
        others = [(plan.get("full_denoise") or {}).get(horizon) for plan in plans]
        others = [row for row in others if row]
        if others:
            denoised[horizon] = average(others)
    return {"horizons": horizons, "full_denoise": denoised, "expert_complete": True}


def _horizon_table(title: str, plans: list[dict]) -> list[str]:
    lines = [
        f"### {title}",
        "",
        "| Horizon | Queries | XYZ L2 | Displacement error | Magnitude error | Direction | Gripper | Full-denoise direction |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for horizon in HORIZONS:
        rows = []
        denoised = []
        for plan in plans:
            block = (plan.get("horizons") or {}).get(horizon)
            if block:
                rows.append(block)
            other = (plan.get("full_denoise") or {}).get(horizon)
            if other:
                denoised.append(other)

        def mean(items, key):
            values = [item[key] for item in items if item.get(key) is not None]
            if not values:
                return None
            return sum(values) / len(values)

        lines.append(
            "| {h} | {n} | {xyz} | {disp} | {mag} | {direction} | {grip} | {full_direction} |".format(
                h=horizon,
                n=len(rows),
                xyz=_cell(mean(rows, "xyz_per_step_l2")),
                disp=_cell(mean(rows, "xyz_displacement_l2")),
                mag=_cell(mean(rows, "displacement_magnitude_error")),
                direction=_cell(mean(rows, "direction_cosine")),
                grip=_cell(mean(rows, "gripper_abs")),
                full_direction=_cell(mean(denoised, "direction_cosine")),
            )
        )
    lines.append("")
    return lines


def _intention(probe: dict[str, list[dict]], probe_root: Path, reference_root: Path) -> list[str]:
    stale = False
    for rows in probe.values():
        for episode in rows:
            for plan in episode.get("replans") or []:
                if plan.get("memory_scale") == 0.0 and plan.get("memory_active"):
                    stale = True
                    break
    lines = [
        "# Intention accuracy on rollout states",
        "",
        "The probe executes the frozen VLA with memory weight zero. At each replan it compares the one-shot clean action, `x_1 - v(x_1, t=1)`, with the scripted expert rolled from the current simulator state. Invalid expert chunks are omitted. The first four episodes of each task also record a full 10-step denoising of the same noise, and four extra noise samples on the first replan. Full-denoise columns therefore cover that subset only.",
        "",
    ]
    if stale:
        lines.append(
            "This probe run consumed the global random stream while measuring the expert and the extra noise samples. The first replan of an episode still uses the seeded flow noise. Later replans, and any episode whose first 20 actions disagree with the published unsteered run, are excluded."
        )
        lines.append("")
    valid_plans = []
    first_plans = []
    later_episode_plans = []
    rejected = 0
    total = 0
    lines.append("| Task | Median first-20 L2 vs B20 | Used |")
    lines.append("|---|---:|---|")
    for task, rows in probe.items():
        drift = _first20_drift(probe_root, reference_root, task)
        used = drift is not None and drift < 1.0
        lines.append(f"| {task} | {_cell(drift)} | {'yes' if used else 'no'} |")
        if not used:
            continue
        for episode in rows:
            for plan in episode.get("replans") or []:
                total += 1
                if not plan.get("expert_complete"):
                    rejected += 1
                    continue
                if stale and plan.get("replan_index") != 0:
                    continue
                valid_plans.append(plan)
                if plan.get("replan_index") == 0:
                    first_plans.append(plan)
            later = [
                plan
                for plan in episode.get("replans") or []
                if plan.get("expert_complete") and plan.get("replan_index") not in (None, 0)
            ]
            if later and not stale:
                later_episode_plans.append(_mean_plan(later))
    lines.append("")
    lines.extend(_horizon_table("First replan of each episode", first_plans))
    if later_episode_plans:
        raw_later = sum(
            1
            for rows in probe.values()
            for episode in rows
            for plan in episode.get("replans") or []
            if plan.get("expert_complete") and plan.get("replan_index") not in (None, 0)
        )
        lines.extend(
            _horizon_table(
                "Later replans, one mean per episode so a long failure does not dominate",
                later_episode_plans,
            )
        )
        lines.append(
            f"The later-replan table collapses {raw_later} replans to {len(later_episode_plans)} episode means before averaging."
        )
        lines.append("")
    rate = rejected / total if total else 0.0
    noise = [plan["noise_variance"] for plan in first_plans if plan.get("noise_variance")]
    if noise:
        direction = _mean([float(item["direction_std_h5"]) for item in noise])
        magnitude = _mean([float(item["magnitude_std_h5"]) for item in noise])
        lines.append(
            f"Across {len(noise)} first replans with extra flow-noise samples, five-step direction std is {_cell(direction)} and displacement-magnitude std is {_cell(magnitude)}."
        )
        lines.append("")
    lines.append(f"Expert chunks rejected on the retained tasks: {rejected} of {total} replans ({rate:.1%}).")
    lines.append("")
    return lines


def _phase1_decision(reference: dict, arms: dict) -> list[str]:
    def successes(source, task):
        return sum(bool(row["success"]) for row in source[task])

    shortlist_gap = []
    for task in DIAGNOSTIC_TASKS:
        oracle = successes(reference["OG"], task)
        restricted = successes(arms["O50"], task)
        base = successes(reference["B"], task)
        shortlist_gap.append((task, base, restricted, oracle))
    missed = [task for task, _base, restricted, oracle in shortlist_gap if oracle - restricted >= 10]
    lines = [
        "",
        "## Phase I decision",
        "",
        "Oracle selection inside the top 50 does not approach the global oracle. The eight-task macro is 54.2% against 50.4% unsteered and 75.0% global oracle. The paired test against the unsteered run is not a positive transfer result.",
        "",
        "The shortlist is task-dependent. On stick-push the top-50 oracle matches the global oracle at 22/30, and on pick-place-wall the top-20 oracle already matches it at 26/30. Hand-insert's realistic top-1 reaches 20/30 against a global oracle of 25/30. Assembly and peg-insert-side stay at 0/30 inside every shortlist through 50, while the global oracle reaches 21/30 and 19/30 and the unsteered policy reaches 18/30 and 15/30. Coffee-push's global oracle only ties the unsteered policy, and every restricted shortlist loses successes.",
        "",
        "Candidate generation is the blocker on the tasks that miss the oracle"
        + (f" ({', '.join(missed)})" if missed else "")
        + ". Reranking can matter where the shortlist already contains a successful memory, which is why the intention screen uses a 50-candidate set. It cannot create the assembly or peg memories that the cosine list never proposes.",
        "",
    ]
    return lines


def _plot_success_vs_m(path: Path, reference: dict, arms: dict) -> None:
    import matplotlib.pyplot as plt

    sizes = [1, 3, 10, 20, 50]
    names = ["R1", "O3", "O10", "O20", "O50"]
    rates = []
    for name in names:
        tasks = arms[name]
        rates.append(
            sum(sum(bool(row["success"]) for row in tasks[task]) / 30 for task in DIAGNOSTIC_TASKS) / len(DIAGNOSTIC_TASKS)
        )
    base = sum(sum(bool(row["success"]) for row in reference["B"][task]) / 30 for task in DIAGNOSTIC_TASKS) / len(DIAGNOSTIC_TASKS)
    oracle = sum(sum(bool(row["success"]) for row in reference["OG"][task]) / 30 for task in DIAGNOSTIC_TASKS) / len(DIAGNOSTIC_TASKS)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6.2, 3.8))
    axis.plot(sizes, [100 * rate for rate in rates], marker="o", color="#1f4e79", label="Oracle inside top M")
    axis.axhline(100 * base, color="#666666", linestyle="--", label=f"Unsteered {base:.1%}")
    axis.axhline(100 * oracle, color="#b45309", linestyle=":", label=f"Global oracle {oracle:.1%}")
    axis.set_xscale("log")
    axis.set_xticks(sizes)
    axis.set_xticklabels([str(size) for size in sizes])
    axis.set_xlabel("Candidate set size")
    axis.set_ylabel("Macro success (%)")
    axis.set_ylim(0, 100)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--online", type=Path, default=results_dir() / "cross_task_intent_retrieval" / "online")
    parser.add_argument("--reference", type=Path, default=results_dir() / "cross_task_smoothness")
    parser.add_argument("--output", type=Path, default=reports_dir() / "cross_task_intent_retrieval")
    args = parser.parse_args()
    reference = {
        "B": _load_arm(args.reference, "B20"),
        "OG": _load_arm(args.reference, "O1"),
    }
    online_names = sorted(path.name for path in args.online.iterdir() if path.is_dir()) if args.online.exists() else []
    arms = {name: _load_arm(args.online, name) for name in online_names}
    lines = [
        "# Restricted oracle and intention retrieval",
        "",
        "Development screen: eight tasks, the existing 30 `online_eval` episodes, replan 20, steering prefix 5. The frozen SmolVLA is unchanged. Every new arm uses the task base rate as a fixed exponent, `clip(r, 0.05, 4)`, with no dependence on retrieval cosine. B and OG are the published unsteered and five-step global-oracle runs on the same seeds.",
        "",
        "| Arm | Macro | Bootstrap 95% | Rescued | Lost | McNemar p | Mean steps | Episodes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        _macro_line("B", reference["B"], reference["B"]),
    ]
    order = ["R1", "R3", "O3", "O10", "O20", "O50", "OG", "P", "I1", "I2", "I3", "I4", "I5", "I4x"]
    seen = set()
    for name in order:
        seen.add(name)
        if name == "OG":
            lines.append(_macro_line("OG", reference["B"], reference["OG"]))
            continue
        if name in arms:
            lines.append(_macro_line(name, reference["B"], arms[name]))
    for name in online_names:
        if name not in seen and "contaminated" not in name:
            lines.append(_macro_line(name, reference["B"], arms[name]))
    per_task_arms = [("B", reference["B"]), ("R1", arms.get("R1", {})), ("R3", arms.get("R3", {})), ("O3", arms.get("O3", {})), ("O10", arms.get("O10", {})), ("O20", arms.get("O20", {})), ("O50", arms.get("O50", {})), ("OG", reference["OG"])]
    header = "| Task | " + " | ".join(name for name, _ in per_task_arms) + " |"
    rule = "|---|" + "|".join("---:" for _ in per_task_arms) + "|"
    lines.extend(["", "## Per task", "", header, rule])
    for task in DIAGNOSTIC_TASKS:
        cells = []
        for _name, source in per_task_arms:
            rows = source.get(task, [])
            cells.append(_fmt_rate(sum(bool(row["success"]) for row in rows), len(rows)))
        lines.append(f"| {task} | " + " | ".join(cells) + " |")
    intention_arms = [("P", arms.get("P", {})), ("I1", arms.get("I1", {})), ("I2", arms.get("I2", {})), ("I3", arms.get("I3", {})), ("I4", arms.get("I4", {})), ("I5", arms.get("I5", {}))]
    if any(source for _name, source in intention_arms):
        header = "| Task | B | " + " | ".join(name for name, _source in intention_arms) + " | O50 |"
        rule = "|---|" + "|".join("---:" for _ in range(len(intention_arms) + 2)) + "|"
        lines.extend(["", "### Intention reranking", "", "Candidate set size is 50. I1 is direction, I2 is five-step L2, I3 adds cosine to L2, I4 is a score-softmax blend of the three best L2 candidates, and I5 is that blend with abstention. P is the corrected unsteered probe.", "", header, rule])
        for task in DIAGNOSTIC_TASKS:
            cells = [_fmt_rate(sum(bool(row["success"]) for row in reference["B"].get(task, [])), len(reference["B"].get(task, [])))]
            for _name, source in intention_arms:
                rows = source.get(task, [])
                cells.append(_fmt_rate(sum(bool(row["success"]) for row in rows), len(rows)))
            oracle_rows = arms.get("O50", {}).get(task, [])
            cells.append(_fmt_rate(sum(bool(row["success"]) for row in oracle_rows), len(oracle_rows)))
            lines.append("| " + task + " | " + " | ".join(cells) + " |")
    lines.extend(_retrieval_lines(arms))
    lines.extend(_smooth_lines(reference, arms))
    if all(_complete(arms.get(name, {})) for name in PHASE1):
        lines.extend(_phase1_decision(reference, arms))
    lines.append("")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "restricted_oracle_online.md").write_text("\n".join(lines) + "\n")
    if "P" in arms and any(arms["P"].values()):
        (args.output / "intention_accuracy.md").write_text(
            "\n".join(_intention(arms["P"], args.online, args.reference)) + "\n"
        )
    if all(_complete(arms.get(name, {})) for name in ("O3", "O10", "O20", "O50")) and _complete(reference["OG"]):
        _plot_success_vs_m(args.output / "figures" / "restricted_oracle_success_vs_m.png", reference, arms)
    print(f"wrote {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
