#!/usr/bin/env python3
"""Write the general-task report from frozen manifests and finished evaluations."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.general_benchmark import expected_sizes, memory_episodes_still_needed, next_collection_action  # noqa: E402
from robot_memory.general_report import (  # noqa: E402
    expected_eval_tasks,
    macro_by_tier,
    render_markdown,
    roster_section,
    summarize_task_result,
    write_plots,
)
from robot_memory.manifest import file_sha256  # noqa: E402
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.task_roster import (  # noqa: E402
    ALL_TASKS,
    EVAL_TASKS,
    REACH_SURVEY_NOTE,
    roster_document,
    tier_disagreements,
)
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from robot_memory.versions import collect_versions  # noqa: E402


def _load(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _git(root: Path) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    apply_default_env()
    result_root = results_dir() / "general_task_benchmark"
    report_root = reports_dir() / "general_task_benchmark"
    report_root.mkdir(parents=True, exist_ok=True)
    steering_path = result_root / "steering_manifest.json"
    steering_doc = _load(steering_path) or {"tasks": []}
    steering = {row["task"]: row for row in steering_doc.get("tasks", [])}
    measured = {
        task: float(row["p_calibration"])
        for task, row in steering.items()
        if row.get("p_calibration") is not None
    }
    rows = []
    missing = []
    for task in EVAL_TASKS:
        base = _load(result_root / "online" / task / "base.json")
        steered = _load(result_root / "online" / task / "last_h_m300.json")
        retrieval = _load(result_root / "retrieval" / f"{task}.json")
        if base is None or steered is None or task not in steering:
            missing.append(task)
            continue
        bank = result_root / "banks" / task / "m300.npz"
        record = steering[task]
        record = dict(record)
        record["memory_episodes"] = 300
        if bank.exists():
            record["bank_sha256"] = file_sha256(bank)
        rows.append(summarize_task_result(task, base, steered, retrieval, record))
    payload = {
        "roster": roster_document(),
        "tier_disagreements": tier_disagreements(measured) if measured else [],
        "reach_survey_note": REACH_SURVEY_NOTE,
        "missing_tasks": missing,
        "tasks": rows,
        "tiers": macro_by_tier(rows) if rows else {},
        "versions": collect_versions(ROOT),
        "git_commit": _git(ROOT),
    }
    result_root.mkdir(parents=True, exist_ok=True)
    (result_root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    if rows and not missing:
        expected_eval_tasks(rows)
        write_plots(rows, report_root)
    elif rows and args.allow_partial:
        write_plots(rows, report_root)
    provenance = {
        "git_commit": payload["git_commit"],
        "lerobot_commit": (payload["versions"] or {}).get("lerobot_commit"),
        "policy": "lerobot/smolvla_metaworld",
        "reach_note": REACH_SURVEY_NOTE,
        "commands": [
            "python scripts/orchestrate_general_data.py --config configs/general_task_benchmark.yaml",
            "python scripts/train_general_compressor.py --config configs/general_task_benchmark.yaml",
            "python scripts/build_general_memory_banks.py",
            "python scripts/calibrate_general_steering.py",
            "python scripts/eval_general_benchmark.py --smoke",
            "python scripts/eval_general_benchmark.py",
            "python scripts/report_general_benchmark.py",
        ],
    }
    checkpoint = result_root / "compressor" / "checkpoints" / "general_last_h.json"
    if checkpoint.exists():
        provenance["checkpoint_sha256"] = json.loads(checkpoint.read_text()).get("sha256")
    text = roster_section(payload["roster"]) + "\n" + render_markdown(rows, payload["tiers"], provenance)
    plan_lines = ["", "## Data plan", "", "Existing validated splits are kept. Memory pools already above 300 are not reshuffled; the bank uses their first 300 ids.", ""]
    new_demos = 0
    for task in ALL_TASKS:
        dataset = dataset_dir_for(task)
        manifest_path = dataset / "manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
        action = next_collection_action(task, manifest)
        if action == "collect":
            sizes = expected_sizes(task)
            new_demos += sizes["compressor_train"] + sizes["compressor_val"] + sizes["retrieval_test"] + sizes["memory_pool"]
        elif action == "extend_memory":
            new_demos += memory_episodes_still_needed(task, manifest)
        plan_lines.append(f"- `{task}`: {action}")
    plan_lines.extend(["", f"New scripted demonstrations still required: {new_demos}."])
    if new_demos:
        plan_lines.append(
            "Stored demonstrations in the existing push-wall set average about 56 MB because each one keeps the image trajectory. "
            f"{new_demos} new demonstrations need about {new_demos * 56 / 1024:.0f} GB. "
            "The commands below are the run once that space is free. This report does not fill in success rates that have not been measured."
        )
    plan_lines.append("")
    text += "\n".join(plan_lines)
    if missing:
        text += "\n## Status\n\nThe following evaluation tasks do not have a finished paired run yet:\n\n"
        text += "\n".join(f"- `{task}`" for task in missing) + "\n"
    (report_root / "report.md").write_text(text)
    print(f"Wrote {report_root / 'report.md'} ({len(rows)} tasks, {len(missing)} missing)")
    if missing and not args.allow_partial:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
