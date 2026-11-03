#!/usr/bin/env python3
"""Write the stage-1 and stage-2 multi-task reports from saved eval JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402


def _load(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _cell(payload: dict | None) -> str:
    if payload is None:
        return "pending"
    low = payload.get("wilson_low")
    high = payload.get("wilson_high")
    interval = "" if low is None else f" [{low:.3f}, {high:.3f}]"
    return f"{payload['n_success']}/{payload['n_episodes']}{interval}"


def _paired(base: dict | None, other: dict | None) -> str:
    if base is None or other is None:
        return "pending"
    from robot_memory.multitask import paired_outcomes

    try:
        counts = paired_outcomes(base["episodes"], other["episodes"])
    except ValueError as exc:
        return f"unavailable ({exc})"
    return (
        f"rescued {counts['rescued']}, regressed {counts['regressed']}, "
        f"both success {counts['both_success']}, both failure {counts['both_failure']}"
    )


def _video_lines(payload: dict | None, label: str) -> list[str]:
    if payload is None:
        return []
    success = next((episode for episode in payload["episodes"] if episode.get("success") and episode.get("video_path")), None)
    failure = next((episode for episode in payload["episodes"] if not episode.get("success") and episode.get("video_path")), None)
    lines = []
    if success:
        lines.append(
            f"- {label} success: `{success['episode_id']}` seed {success['seed']}, "
            f"{success['n_steps']} steps, `{success['video_path']}`"
        )
    if failure:
        lines.append(
            f"- {label} failure: `{failure['episode_id']}` seed {failure['seed']}, "
            f"{failure['n_steps']} steps, `{failure['video_path']}`"
        )
    return lines


def _mean_length(payload: dict | None) -> str:
    if payload is None:
        return "pending"
    steps = [int(episode["n_steps"]) for episode in payload["episodes"]]
    return f"{sum(steps) / len(steps):.1f}"


def write_task_specific(root: Path, destination: Path) -> None:
    names = {
        "Push-wall": "push_wall",
        "Peg-insert-side": "peg_insert_side",
        "Bin-picking": "bin_picking",
    }
    rows = []
    notes = [
        "# Task-specific memory steering",
        "",
        "Each task uses its own Last-H compressor, trained on that task's `compressor_train` split and selected on `compressor_val`. The memory bank is the 50 held-out `memory_pool` demonstrations. Steering is top-1 cosine retrieval with `gamma(t) = t^2` and `beta = 1`. Random steering draws one chunk from the same bank. The expert column is the privileged same-scene scripted prior, not a deployable method.",
        "",
        "Push-wall reuses the existing Last-H checkpoint, base rollout, and square-schedule top-1 result. Its expert reference is the existing oracle run, which used `gamma = t^0.5`. The new tasks use `gamma = t^2` for the expert reference as well.",
        "",
        "| Task | Base | Random memory | Task-specific Last-H | Expert reference |",
        "|---|---|---|---|---|",
    ]
    detail = ["", "## Paired outcomes against the base policy", ""]
    videos = ["", "## Rollout videos", ""]
    lengths = ["", "## Rollout length and overhead", "", "| Task | Method | Mean steps | Mean wall seconds | Mean retrieval cosine |", "|---|---|---:|---:|---:|"]
    for label, slug in names.items():
        run = root / "task_specific" / f"compressor_{slug}" / "steering"
        base = _load(run / "base.json")
        random = _load(run / "random_m50.json")
        last_h = _load(run / "last_h_m50.json")
        oracle = _load(run / "oracle.json")
        if slug == "push_wall" and base is None:
            legacy = results_dir() / "kv_compression"
            base = _load(legacy / "steering" / "base.json")
            last_h = last_h or _load(legacy / "topk" / "last_h_m50_k1_top1.json")
            oracle = oracle or _load(legacy / "steering" / "oracle.json")
            random = random or _load(legacy / "steering" / "random_m50.json")
        rows.append(f"| {label} | {_cell(base)} | {_cell(random)} | {_cell(last_h)} | {_cell(oracle)} |")
        detail.append(f"- {label}, Last-H: {_paired(base, last_h)}")
        detail.append(f"- {label}, random: {_paired(base, random)}")
        videos.extend(_video_lines(last_h, f"{label} Last-H"))
        for method, payload in (("base", base), ("random", random), ("last_h", last_h), ("oracle", oracle)):
            cosine = "—" if payload is None else payload.get("mean_top_score")
            cosine_text = "—" if cosine is None else f"{float(cosine):.3f}"
            wall = "—" if payload is None or payload.get("mean_wall_seconds") is None else f"{float(payload['mean_wall_seconds']):.1f}"
            lengths.append(f"| {label} | {method} | {_mean_length(payload)} | {wall} | {cosine_text} |")
    if not any("success" in line or "/" in line for line in videos):
        videos.append("Videos are written beside each new steering JSON under `videos/` when an eval run requests them.")
    text = "\n".join(notes + rows + detail + lengths + videos) + "\n"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text)


def write_shared(root: Path, destination: Path) -> None:
    lines = [
        "# Shared multi-task compressor",
        "",
        "The shared Last-H compressor is trained on the pooled `compressor_train` episodes, 200 from each task. Batches contain an equal number of windows from each task. The loss is the original soft-DTW contrastive loss. Embeddings from different checkpoints are not mixed in one bank.",
        "",
        "A task-specific action chunk is not assumed to solve a different task. Condition D logs the source task of every retrieval. A high cosine across tasks is recorded; it is not treated as evidence that the chunks are interchangeable.",
        "",
        "## Task-specific compressor versus shared compressor",
        "",
        "Condition A is the stage-1 compressor and bank. Condition B encodes the same memory-pool episodes with the shared checkpoint and still retrieves only inside that task.",
        "",
        "| Task | A success | B success | A retrieval DTW | B retrieval DTW |",
        "|---|---|---|---|---|",
    ]
    for task in ("push-wall-v3", "peg-insert-side-v3", "bin-picking-v3"):
        specific = _load(root / "shared" / "compare" / task / "specific.json")
        shared = _load(root / "shared" / "compare" / task / "shared.json")
        lines.append(
            f"| {task} | {_cell(None if specific is None else specific.get('online'))} | "
            f"{_cell(None if shared is None else shared.get('online'))} | "
            f"{_dtw(specific)} | {_dtw(shared)} |"
        )
    lines.extend(
        [
            "",
            "## Mixed-task retrieval",
            "",
            "Condition C filters the shared bank to the current task and must match condition B on the same candidate entries. Condition D does not filter. Counts below are source demonstrations, not stored action windows.",
            "",
            "| Task | Bank demonstrations | Success | Fraction from the correct task | Cross-task frequency | Mean cosine |",
            "|---|---:|---|---:|---:|---:|",
        ]
    )
    found = False
    mixed_root = root / "shared" / "mixed"
    if mixed_root.exists():
        for path in sorted(mixed_root.glob("*/*.json")):
            payload = json.loads(path.read_text())
            if "n_success" not in payload:
                continue
            found = True
            summary = payload.get("source_task_summary") or {}
            demos = payload.get("n_source_demonstrations")
            correct = summary.get("fraction_correct_task")
            cross = summary.get("cross_task_frequency")
            cosine = summary.get("mean_cosine", payload.get("mean_top_score"))
            lines.append(
                f"| {payload.get('task')} | {demos if demos is not None else '—'} | {_cell(payload)} | "
                f"{_fmt(correct)} | {_fmt(cross)} | {_fmt(cosine)} |"
            )
    if not found:
        lines.append("| pending | | | | | |")
    lines.extend(
        [
            "",
            "## Compressor trained on two tasks, memory from the third",
            "",
            "The held-out task contributes no training or validation windows. Its `memory_pool` is encoded with the two-task checkpoint.",
            "",
            "| Held-out task | Success | Retrieval DTW | Fraction from the held-out bank |",
            "|---|---|---|---|",
        ]
    )
    transfer = root / "leave_one_out"
    wrote_transfer = False
    if transfer.exists():
        for path in sorted(transfer.glob("*/steering/last_h_m50.json")):
            payload = json.loads(path.read_text())
            wrote_transfer = True
            lines.append(
                f"| {payload.get('task')} | {_cell(payload)} | — | {_fmt((payload.get('source_task_summary') or {}).get('fraction_correct_task', payload.get('fraction_correct_task')))} |"
            )
    if not wrote_transfer:
        lines.append("| pending | | | |")
    checkpoint = _load(root / "shared" / "shared_last_h_64d" / "checkpoints" / "shared_last_h_64d.json")
    lines.extend(["", "## Shared checkpoint", ""])
    if checkpoint is None:
        lines.append("Training has not written `shared_last_h_64d` yet.")
    else:
        lines.append(f"- Checkpoint sha256: `{checkpoint.get('sha256')}`")
        lines.append(f"- Seed: {checkpoint.get('seed')}")
        lines.append(f"- Best epoch: {checkpoint.get('best_epoch')}")
        lines.append(f"- Validation mean DTW: {checkpoint.get('best_val_mean_dtw')}")
        lines.append(f"- Tasks: {checkpoint.get('tasks')}")
        lines.append(f"- Train episodes per task: {checkpoint.get('train_episodes_per_task')}")
        lines.append(f"- Task-balanced batches: {checkpoint.get('balance_tasks')}")
        lines.append(f"- Manifest hashes: `{json.dumps(checkpoint.get('manifest_hashes'), sort_keys=True)}`")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n")


def _dtw(payload: dict | None) -> str:
    if payload is None or payload.get("retrieval_dtw") is None:
        return "pending"
    return f"{float(payload['retrieval_dtw']):.4f}"


def _fmt(value) -> str:
    if value is None:
        return "—"
    return f"{float(value):.3f}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=None)
    args = parser.parse_args()
    apply_default_env()
    root = args.results or (results_dir() / "multitask")
    write_task_specific(root, reports_dir() / "multitask" / "task_specific.md")
    write_shared(root, reports_dir() / "multitask" / "shared.md")
    print(f"Wrote {reports_dir() / 'multitask'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
