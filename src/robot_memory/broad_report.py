"""Summaries for the broader cross-task memory evaluation.

Episode resampling measures uncertainty inside the recorded tasks. Task
resampling measures how much the macro gain moves when tasks are exchanged.
Those are different questions and are reported separately.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence

import numpy as np

from robot_memory.broad_protocol import transfer_relation
from robot_memory.task_roster import tier_of
from robot_memory.transfer_stats import mcnemar_pvalue, paired_counts, task_bootstrap_macro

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


def align_episodes(reference: dict[str, list[dict]], other: dict[str, list[dict]]) -> list[dict]:
    """Pair episodes that both arms finished, one record per task."""
    paired = []
    for task in sorted(set(reference) & set(other)):
        by_id = {row["episode_id"]: row for row in other[task]}
        left = []
        right = []
        ids = []
        for row in reference[task]:
            match = by_id.get(row["episode_id"])
            if match is None:
                continue
            left.append(bool(row["success"]))
            right.append(bool(match["success"]))
            ids.append(row["episode_id"])
        if left:
            paired.append({"task": task, "base": left, "other": right, "episode_ids": ids})
    return paired


def _macro(flags: Sequence[Sequence[bool]]) -> float:
    return float(np.mean([float(np.mean(rows)) for rows in flags]))


def episode_difference_interval(paired: Sequence[dict], *, draws: int = 2000, seed: int = 0) -> dict[str, float]:
    """Bootstrap episodes inside each task, then average the task differences."""
    generator = np.random.default_rng(seed)
    bases = [np.asarray(row["base"], dtype=np.float64) for row in paired]
    others = [np.asarray(row["other"], dtype=np.float64) for row in paired]
    point = float(np.mean([other.mean() - base.mean() for base, other in zip(bases, others, strict=True)]))
    samples = np.empty(draws, dtype=np.float64)
    for draw in range(draws):
        gains = []
        for base, other in zip(bases, others, strict=True):
            pick = generator.integers(0, base.size, size=base.size)
            gains.append(float(other[pick].mean() - base[pick].mean()))
        samples[draw] = float(np.mean(gains))
    low, high = np.quantile(samples, [0.025, 0.975])
    return {"difference": point, "ci_low": float(low), "ci_high": float(high), "draws": float(draws)}


def task_difference_interval(paired: Sequence[dict], *, draws: int = 2000, seed: int = 1) -> dict[str, float]:
    """Bootstrap tasks. This is the uncertainty of the macro gain across tasks."""
    gains = np.asarray(
        [float(np.mean(row["other"]) - np.mean(row["base"])) for row in paired],
        dtype=np.float64,
    )
    generator = np.random.default_rng(seed)
    point = float(gains.mean())
    samples = np.empty(draws, dtype=np.float64)
    for draw in range(draws):
        pick = generator.integers(0, gains.size, size=gains.size)
        samples[draw] = float(gains[pick].mean())
    low, high = np.quantile(samples, [0.025, 0.975])
    return {"difference": point, "ci_low": float(low), "ci_high": float(high), "draws": float(draws), "n_tasks": float(gains.size)}


def task_outcomes(paired: Sequence[dict]) -> dict[str, int]:
    improved = unchanged = degraded = 0
    for row in paired:
        gain = sum(row["other"]) - sum(row["base"])
        if gain > 0:
            improved += 1
        elif gain < 0:
            degraded += 1
        else:
            unchanged += 1
    return {"improved": improved, "unchanged": unchanged, "degraded": degraded, "n_tasks": len(paired)}


def comparison_summary(reference: dict[str, list[dict]], other: dict[str, list[dict]]) -> dict:
    """Paired success, tier rates, and both uncertainty intervals."""
    paired = align_episodes(reference, other)
    if not paired:
        raise ValueError("the two arms have no paired episodes")
    flat_base = [flag for row in paired for flag in row["base"]]
    flat_other = [flag for row in paired for flag in row["other"]]
    counts = paired_counts(flat_base, flat_other)
    other_sets = [row["other"] for row in paired]
    base_sets = [row["base"] for row in paired]
    interval = task_bootstrap_macro(other_sets, draws=2000, seed=0)
    base_interval = task_bootstrap_macro(base_sets, draws=2000, seed=0)
    steps = []
    for row in paired:
        by_id = {episode["episode_id"]: episode for episode in other[row["task"]]}
        for episode_id in row["episode_ids"]:
            steps.append(float(by_id[episode_id]["n_steps"]))
    tiers: dict[str, list[dict]] = defaultdict(list)
    for row in paired:
        tiers[tier_of(row["task"])].append(row)
    tier_rows = {}
    for tier, rows in tiers.items():
        tier_rows[tier] = {
            "n_tasks": len(rows),
            "base": _macro([row["base"] for row in rows]),
            "other": _macro([row["other"] for row in rows]),
            "difference": _macro([row["other"] for row in rows]) - _macro([row["base"] for row in rows]),
        }
    per_task = []
    for row in paired:
        per_task.append(
            {
                "task": row["task"],
                "tier": tier_of(row["task"]),
                "n": len(row["base"]),
                "base": int(sum(row["base"])),
                "other": int(sum(row["other"])),
                "rescued": int(sum(not left and right for left, right in zip(row["base"], row["other"], strict=True))),
                "lost": int(sum(left and not right for left, right in zip(row["base"], row["other"], strict=True))),
            }
        )
    return {
        "n_tasks": len(paired),
        "n_episodes": len(flat_other),
        "base_macro": _macro(base_sets),
        "other_macro": _macro(other_sets),
        "base_ci": (base_interval["ci_low"], base_interval["ci_high"]),
        "other_ci": (interval["ci_low"], interval["ci_high"]),
        "counts": counts,
        "mcnemar": mcnemar_pvalue(counts["rescued"], counts["lost"]),
        "mean_steps": float(np.mean(steps)),
        "episode_difference": episode_difference_interval(paired),
        "task_difference": task_difference_interval(paired),
        "outcomes": task_outcomes(paired),
        "tiers": tier_rows,
        "per_task": per_task,
    }


def _selected(replan: dict, key: str, list_key: str):
    if replan.get(key) is not None:
        return replan[key]
    values = replan.get(list_key) or []
    rank = replan.get("selected_rank")
    if values and rank:
        index = int(rank) - 1
        if 0 <= index < len(values):
            return values[index]
    if len(values) == 1:
        return values[0]
    return None


def retrieval_summary(tasks: dict[str, list[dict]]) -> dict:
    """Source identity, direction agreement, rank, and switching, one vote per episode."""
    cosines = []
    directions = []
    valid_flags = []
    ranks = []
    magnitudes = []
    grippers = []
    switches = []
    relations = Counter()
    leaks = 0
    selections = 0
    for task, episodes in tasks.items():
        for episode in episodes:
            chosen = []
            episode_cosine = []
            episode_direction = []
            episode_rank = []
            episode_magnitude = []
            episode_gripper = []
            for replan in episode.get("replans") or []:
                if not replan.get("memory_active", True) and replan.get("selected_source_task") is None and not replan.get("source_tasks"):
                    continue
                source = _selected(replan, "selected_source_task", "source_tasks")
                episode_id = _selected(replan, "selected_episode_id", "episode_ids")
                if source is None:
                    continue
                selections += 1
                relation = transfer_relation(task, str(source))
                relations[relation] += 1
                if relation == "same-task":
                    leaks += 1
                chosen.append((str(source), None if episode_id is None else str(episode_id)))
                if replan.get("selected_cosine") is not None:
                    episode_cosine.append(float(replan["selected_cosine"]))
                elif replan.get("top1_cosine") is not None and replan.get("selected_rank") in (None, 1):
                    episode_cosine.append(float(replan["top1_cosine"]))
                if replan.get("selected_direction") is not None:
                    episode_direction.append(float(replan["selected_direction"]))
                if replan.get("selected_direction_valid") is not None:
                    valid_flags.append(bool(replan["selected_direction_valid"]))
                if replan.get("selected_rank") is not None:
                    episode_rank.append(float(replan["selected_rank"]))
                if replan.get("selected_magnitude") is not None:
                    episode_magnitude.append(float(replan["selected_magnitude"]))
                if replan.get("selected_gripper") is not None:
                    episode_gripper.append(float(replan["selected_gripper"]))
            if episode_cosine:
                cosines.append(float(np.mean(episode_cosine)))
            if episode_direction:
                directions.append(float(np.mean(episode_direction)))
            if episode_rank:
                ranks.append(float(np.mean(episode_rank)))
            if episode_magnitude:
                magnitudes.append(float(np.mean(episode_magnitude)))
            if episode_gripper:
                grippers.append(float(np.mean(episode_gripper)))
            if len(chosen) > 1:
                switches.append(
                    sum(left != right for left, right in zip(chosen, chosen[1:], strict=False)) / (len(chosen) - 1)
                )
    def mean(values: list[float]) -> float | None:
        if not values:
            return None
        return float(np.mean(values))

    return {
        "selections": selections,
        "same_task_leaks": leaks,
        "cosine": mean(cosines),
        "direction": mean(directions),
        "direction_valid_rate": None if not valid_flags else float(np.mean(valid_flags)),
        "rank": mean(ranks),
        "magnitude": mean(magnitudes),
        "gripper": mean(grippers),
        "switching": mean(switches),
        "relations": dict(relations),
    }


def source_counts(tasks: dict[str, list[dict]], episode_ids: dict[str, set[str]] | None = None) -> Counter:
    """Count selected source tasks, optionally on a subset of episode ids."""
    counts: Counter = Counter()
    for task, episodes in tasks.items():
        for episode in episodes:
            if episode_ids is not None and episode["episode_id"] not in episode_ids.get(task, set()):
                continue
            for replan in episode.get("replans") or []:
                source = _selected(replan, "selected_source_task", "source_tasks")
                if source is not None:
                    counts[str(source)] += 1
    return counts


def stratum_ids(reference: dict[str, list[dict]], other: dict[str, list[dict]]) -> dict[str, dict[str, set[str]]]:
    """Episode ids in the rescued, lost, success, and failure strata of ``other``."""
    strata = {name: defaultdict(set) for name in ("success", "failure", "rescued", "lost")}
    for row in align_episodes(reference, other):
        task = row["task"]
        for episode_id, base, steered in zip(row["episode_ids"], row["base"], row["other"], strict=True):
            strata["success" if steered else "failure"][task].add(episode_id)
            if (not base) and steered:
                strata["rescued"][task].add(episode_id)
            elif base and (not steered):
                strata["lost"][task].add(episode_id)
    return {name: dict(ids) for name, ids in strata.items()}


def latency_summary(tasks: dict[str, list[dict]]) -> dict[str, float | None]:
    """Median and 90th percentile of realistic planning time. Privileged time is not included."""
    buckets = {key: [] for key in ("planning_s", "retrieval_s", "vlm_s", "compressor_s", "flow_s")}
    peaks = []
    for episodes in tasks.values():
        for episode in episodes:
            if episode.get("peak_gpu_bytes") is not None:
                peaks.append(float(episode["peak_gpu_bytes"]))
            for replan in episode.get("replans") or []:
                for key in buckets:
                    if replan.get(key) is not None:
                        buckets[key].append(float(replan[key]))
    summary: dict[str, float | None] = {}
    for key, values in buckets.items():
        if not values:
            summary[f"{key}_median"] = None
            summary[f"{key}_p90"] = None
            continue
        array = np.asarray(values, dtype=np.float64)
        summary[f"{key}_median"] = float(np.quantile(array, 0.5))
        summary[f"{key}_p90"] = float(np.quantile(array, 0.9))
    summary["peak_gpu_bytes_median"] = None if not peaks else float(np.median(peaks))
    summary["n_replans"] = float(sum(len(buckets[key]) for key in ("planning_s",)))
    return summary


def smoothness_macro(tasks: dict[str, list[dict]]) -> dict[str, float | None]:
    """Mean of per-task means, so a long task does not outweigh a short one."""
    summary = {}
    for key, _label in SMOOTH_KEYS:
        task_means = []
        for episodes in tasks.values():
            values = []
            for episode in episodes:
                value = (episode.get("smoothness") or {}).get(key)
                if value is not None and math.isfinite(float(value)):
                    values.append(float(value))
            if values:
                task_means.append(float(np.mean(values)))
        summary[key] = None if not task_means else float(np.mean(task_means))
    return summary


def fmt_pct(value: float | None, digits: int = 1) -> str:
    if value is None or not math.isfinite(value):
        return "—"
    return f"{100.0 * value:.{digits}f}%"


def fmt_num(value: float | None, digits: int = 3) -> str:
    if value is None or not math.isfinite(float(value)):
        return "—"
    return f"{float(value):.{digits}f}"


def fmt_ms(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{1000.0 * float(value):.1f}"
