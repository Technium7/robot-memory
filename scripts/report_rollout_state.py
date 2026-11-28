#!/usr/bin/env python3
"""Write the rollout-state collection, offline, and online reports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.broad_report import comparison_summary  # noqa: E402
from robot_memory.heldout import DIAGNOSTIC_TASKS  # noqa: E402
from robot_memory.intent_retrieval import select_episode_slice  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.paths import reports_dir, results_dir  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _development_ids() -> dict[str, list[str]]:
    chosen = {}
    for task in DIAGNOSTIC_TASKS:
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        chosen[task] = select_episode_slice(list(manifest["roles"]["online_eval"]), 0, 30)
    return chosen


def _load_arm(directory: Path, ids: dict[str, list[str]]) -> dict[str, list[dict]]:
    loaded = {}
    for task, episode_ids in ids.items():
        rows = _read_jsonl(directory / task / "episodes.jsonl")
        by_id = {str(row["episode_id"]): row for row in rows}
        loaded[task] = [by_id[episode_id] for episode_id in episode_ids if episode_id in by_id]
    return loaded


def _collection() -> str:
    root = results_dir() / "rollout_state_retrieval" / "unsteered"
    rows = []
    for path in sorted(root.glob("*/episodes.jsonl")) if root.exists() else []:
        rows.extend(_read_jsonl(path))
    if not rows:
        return "No unsteered rollouts have been saved yet.\n"
    tasks = sorted({row["task"] for row in rows})
    replans = sum(int(row["n_replans"]) for row in rows)
    high = sum(int(row["n_high"]) for row in rows)
    low = sum(int(row["n_low"]) for row in rows)
    invalid = sum(int(row["n_invalid"]) for row in rows)
    labeled = high + low + invalid
    success = sum(bool(row["success"]) for row in rows) / len(rows)
    recover = [int(row["recover_success"]) for row in rows if int(row.get("recover_success", -1)) >= 0]
    lines = [
        "# Rollout-state collection",
        "",
        "Unsteered frozen SmolVLA rollouts on the 42 source tasks. The eight diagnostic tasks are absent. Each replan stores the deployment one-shot and a five-step scripted expert label taken from a restored simulator state.",
        "",
        f"- Tasks collected: {len(tasks)}",
        f"- Episodes: {len(rows)}",
        f"- Replans: {replans}",
        f"- Episode success: {success:.1%}",
        f"- Labels high / low / invalid: {high} / {low} / {invalid}",
        f"- Valid label rate: {(high + low) / labeled:.1%}" if labeled else "- Valid label rate: n/a",
        f"- First-replan recoveries: {sum(recover)} / {len(recover)}" if recover else "- First-replan recoveries: n/a",
        "",
        "The frozen compressor was trained with all 50 tasks in its data, including the diagnostic tasks, so this is a memory-held-out feasibility run rather than a strict task holdout. Easy-task queries use the same bank, which contains no easy-task memories.",
        "",
    ]
    return "\n".join(lines)


def _fmt(metrics: dict) -> str:
    if not metrics:
        return "n/a"
    return (
        f"DTW {metrics['selected_dtw']:.3f} (oracle {metrics['oracle_dtw']:.3f}, excess {metrics['excess_dtw']:.3f}), "
        f"exact {metrics['exact_oracle']:.1%}, near {metrics['near_oracle']:.1%}, "
        f"spearman {metrics['spearman']:.3f}, expert direction {metrics['expert_direction']:.3f}, "
        f"n={int(metrics['n'])}"
    )


def _offline() -> str:
    path = results_dir() / "rollout_state_retrieval" / "selector" / "matrix.json"
    if not path.exists():
        return "Offline matrix has not been written yet.\n"
    matrix = json.loads(path.read_text())
    best = json.loads((results_dir() / "rollout_state_retrieval" / "selector" / "best.json").read_text())
    lines = [
        "# Offline generalization",
        "",
        "Each cell is the validation shortlist. S0 is the published expert-state selector. Direction picks the best five-step direction feature inside the same visual top-50. The bank-source slice drops easy tasks, which were not in the published training rows.",
        "",
    ]
    for method, payload in best.items():
        lines.append(
            f"- {method} seed {payload['seed']}: val recall {payload['val_recall']:.3f}, val DTW {payload['val_dtw']:.3f}, tau {payload['tau_a']:.3f}"
        )
    lines.append("")
    for distribution, models in matrix.items():
        lines.append(f"## {distribution}")
        lines.append("")
        for model, metrics in models.items():
            lines.append(f"- {model}: {_fmt(metrics)}")
            bank = metrics.get("bank_source") if metrics else None
            if bank:
                lines.append(f"  - bank-source tasks: {_fmt(bank)}")
        lines.append("")
    gap = results_dir() / "rollout_state_retrieval" / "oneshot_gap.json"
    if gap.exists():
        payload = json.loads(gap.read_text())
        lines.append(
            f"On the published windows the one-shot and the cached full prediction differ by mean squared error {payload['mean_squared_error']:.4f} over {payload['queries']} queries."
        )
        lines.append("")
    return "\n".join(lines)


def _online() -> str:
    ids = _development_ids()
    root = results_dir() / "rollout_state_retrieval" / "online"
    published = {
        "B20": results_dir() / "broad_cross_task_evaluation" / "stage_a1" / "B20",
        "direction": results_dir() / "clipped_action_memory" / "realistic_weight05" / "RRR",
        "S0": results_dir() / "oracle_distilled_selector" / "online" / "SEL",
    }
    loaded = {name: _load_arm(path, ids) for name, path in published.items()}
    for method_dir in sorted(root.glob("*")) if root.exists() else []:
        arm = _load_arm(method_dir / "SEL", ids)
        if any(arm.values()):
            loaded[method_dir.name] = arm
    lines = [
        "# Online selector comparison",
        "",
        "Eight diagnostic development episodes, `online_eval[0:30]`. Replan 20, visual top-50, raw prior, memory weight 0.5, calibrated exponent, horizon 50, 10 flow steps. S0, direction, and the unsteered baseline are the published runs on these same episode ids. New selectors use the seed with the best validation recall.",
        "",
    ]
    reference = loaded.get("B20")
    if not reference or not any(reference.values()):
        lines.append("The unsteered development episodes are not available for pairing.")
        lines.append("")
        return "\n".join(lines)
    for name, arm in loaded.items():
        if name == "B20" or not any(arm.values()):
            continue
        try:
            summary = comparison_summary(reference, arm)
        except ValueError as exc:
            lines.append(f"- {name}: {exc}")
            continue
        gain = summary["episode_difference"]
        lines.append(
            f"- {name}: {summary['other_macro']:.1%} versus unsteered {summary['base_macro']:.1%} "
            f"on {summary['n_episodes']} episodes. Gain {gain['difference']:.1%} "
            f"(episode bootstrap {gain['ci_low']:.1%} to {gain['ci_high']:.1%}). "
            f"Rescued {summary['counts']['rescued']}, lost {summary['counts']['lost']}, "
            f"McNemar p={summary['mcnemar']:.3f}. "
            f"Tasks improved/unchanged/degraded "
            f"{summary['outcomes']['improved']}/{summary['outcomes']['unchanged']}/{summary['outcomes']['degraded']}."
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    directory = reports_dir() / "rollout_state_retrieval"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "dataset_collection.md").write_text(_collection())
    (directory / "offline_generalization_matrix.md").write_text(_offline())
    (directory / "online_selector_comparison.md").write_text(_online())
    print(f"wrote {directory}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
