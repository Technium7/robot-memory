#!/usr/bin/env python3
"""Fixed gamma schedules on 15 held-out tasks, shared 50-episode bank.

The bank is the first 50 stored episodes from each of the 35 evaluation tasks,
pooled, with no task filter. Retrieval is top-1. Beta stays 1, so the six
schedules are exactly t^0.1, t^0.25, t^0.5, t^1, t^2, and gamma = 1.

The 15 tasks are the five highest, five middle, and five lowest base rates on
the published 100-episode held-out test. Finished t^0.5 rollouts for the five
highest tasks are copied from shared_memory_m50_pow05 and are not run again.
A jsonl is appended after every episode, so a restarted process continues.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.flow_steering import require_schedule  # noqa: E402
from robot_memory.general_benchmark import append_unique_jsonl, read_jsonl  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.reporting import wilson_interval  # noqa: E402
from robot_memory.tasks import dataset_dir_for, fingerprint_version_for  # noqa: E402
from robot_memory.shared_memory import build_shared_bank  # noqa: E402
from eval_kv_steering import _bank_retriever, _load_encoder, _rollout  # noqa: E402
from eval_low_success_memory import _action_stats, _mean  # noqa: E402
from eval_shared_memory import _same_task_fraction  # noqa: E402

# Ranked by the published 100-episode base rate, ties broken by task name.
BEST = (
    "push-wall-v3",
    "sweep-v3",
    "disassemble-v3",
    "reach-wall-v3",
    "door-lock-v3",
)
MIDDLE = (
    "sweep-into-v3",
    "peg-insert-side-v3",
    "coffee-pull-v3",
    "assembly-v3",
    "reach-v3",
)
WORST = (
    "lever-pull-v3",
    "pick-place-v3",
    "dial-turn-v3",
    "soccer-v3",
    "handle-pull-side-v3",
)
BANDS = {"best": BEST, "middle": MIDDLE, "worst": WORST}

# name, schedule string, exponent or None for the constant schedule gamma = 1.
SCHEDULES = (
    ("pow_0.10", "pow:0.1", 0.1, "t^0.1"),
    ("pow_0.25", "pow:0.25", 0.25, "t^0.25"),
    ("pow_0.50", "pow:0.5", 0.5, "t^0.5"),
    ("pow_1.00", "pow:1", 1.0, "t^1"),
    ("pow_2.00", "pow:2", 2.0, "t^2"),
    ("constant", "constant", None, "1"),
)


def _roster(published: dict) -> list[tuple[str, dict]]:
    ranked = sorted(published["tasks"], key=lambda row: (-int(row["base_successes"]), str(row["task"])))
    if len(ranked) != 35:
        raise SystemExit(f"published summary has {len(ranked)} tasks, expected 35")
    selected = {
        "best": [row["task"] for row in ranked[:5]],
        "middle": [row["task"] for row in ranked[15:20]],
        "worst": [row["task"] for row in ranked[-5:]],
    }
    if selected != {band: list(names) for band, names in BANDS.items()}:
        raise SystemExit(f"held-out ranking changed: {selected}")
    by_name = {row["task"]: row for row in ranked}
    grouped = []
    for band, names in BANDS.items():
        for name in names:
            grouped.append((band, by_name[name]))
    return grouped


def _online_ids(task: str) -> tuple[dict, list[str], int]:
    manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
    online_ids = list(manifest["roles"]["online_eval"])
    if len(online_ids) != 100 or len(set(online_ids)) != 100:
        raise SystemExit(f"{task} online_eval has {len(set(online_ids))} unique episodes")
    return manifest, online_ids, fingerprint_version_for(task)


def _complete(path: Path, online_ids: list[str]) -> list[dict] | None:
    if not path.exists():
        return None
    rows = read_jsonl(path)
    by_id = {str(row["episode_id"]): row for row in rows}
    if len(by_id) != len(rows):
        raise SystemExit(f"{path} repeats an episode")
    if any(episode_id not in by_id for episode_id in online_ids):
        return None
    return [by_id[episode_id] for episode_id in online_ids]


def _adopt_finished_pow05(benchmark: Path, root: Path) -> None:
    """Keep the five finished t^0.5 runs. Do not roll those episodes again."""
    source_dir = benchmark / "shared_memory_m50_pow05"
    dest_dir = root / "pow_0.50"
    dest_dir.mkdir(parents=True, exist_ok=True)
    for task in BEST:
        _manifest, online_ids, _version = _online_ids(task)
        dest = dest_dir / f"{task}.jsonl"
        if _complete(dest, online_ids) is not None:
            continue
        source = source_dir / f"{task}.jsonl"
        adopted = _complete(source, online_ids)
        if adopted is None:
            raise SystemExit(f"missing finished t^0.5 run {source}")
        if dest.exists():
            raise SystemExit(f"{dest} is a partial file and {source} is already complete")
        shutil.copyfile(source, dest)
        dest.with_suffix(".reused").write_text(str(source) + "\n")
        successes = sum(bool(row["success"]) for row in adopted)
        print(f"reuse pow_0.50 {task}: {successes}/100 from {source}", flush=True)


def _row(band: str, task_row: dict, schedule_name: str, label: str, exponent: float | None, episodes: list[dict], reused: bool) -> dict:
    successes = sum(bool(row["success"]) for row in episodes)
    low, high = wilson_interval(successes, len(episodes))
    return {
        "task": task_row["task"],
        "band": band,
        "base_successes": int(task_row["base_successes"]),
        "base_episodes": int(task_row["base_episodes"]),
        "published_alpha": float(task_row["alpha"]),
        "schedule": schedule_name,
        "schedule_label": label,
        "exponent": exponent,
        "n_episodes": len(episodes),
        "n_success": successes,
        "success_rate": successes / len(episodes),
        "wilson_low": low,
        "wilson_high": high,
        "mean_cosine": _mean([float(row["mean_cosine"]) for row in episodes]),
        "fraction_same_task": _mean([float(row["fraction_same_task"]) for row in episodes]),
        "mean_steps": _mean([float(row["n_steps"]) for row in episodes]),
        "wall_seconds": sum(float(row["wall_seconds"]) for row in episodes),
        "reused": reused,
    }


def _write_outputs(root: Path, grouped: list[tuple[str, dict]], bank: dict) -> bool:
    rows = []
    complete = True
    for band, task_row in grouped:
        task = str(task_row["task"])
        _manifest, online_ids, _version = _online_ids(task)
        for name, _schedule, exponent, label in SCHEDULES:
            path = root / name / f"{task}.jsonl"
            episodes = _complete(path, online_ids)
            if episodes is None:
                complete = False
                continue
            rows.append(_row(band, task_row, name, label, exponent, episodes, path.with_suffix(".reused").exists()))
    payload = {
        "scenes": "online_eval",
        "memory": "50 episodes from each of the 35 evaluation tasks, shared",
        "source_tasks": 35,
        "episodes_per_source_task": 50,
        "n_source_episodes": len(set(bank["episode_id"])),
        "n_windows": len(bank["episode_id"]),
        "task_filter": False,
        "retrieval": "top1",
        "beta": 1.0,
        "schedules": [label for _name, _schedule, _exponent, label in SCHEDULES],
        "complete": complete,
        "per_source_task": bank["per_task"],
        "rows": rows,
    }
    (root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    if complete:
        _plot(root, payload)
        _plot_best_exponent(root, payload)
    return complete


def _best_exponent_rows(payload: dict) -> list[dict]:
    """One row per task: winning schedule mapped to a polynomial exponent.

    ``gamma = 1`` maps to 0. The unsteered base maps to 4. Power schedules keep
    their exponent. Ties prefer ``gamma = 1``, then the smaller power, then base.
    """
    label_to_exponent = {"1": 0.0, "t^0.1": 0.1, "t^0.25": 0.25, "t^0.5": 0.5, "t^1": 1.0, "t^2": 2.0}
    tie_rank = {"1": 0, "t^0.1": 1, "t^0.25": 2, "t^0.5": 3, "t^1": 4, "t^2": 5, "base": 6}
    rows = []
    for band in ("best", "middle", "worst"):
        band_rows = [row for row in payload["rows"] if row["band"] == band]
        tasks = list(dict.fromkeys(row["task"] for row in band_rows))
        for task in tasks:
            by_label = {row["schedule_label"]: row for row in band_rows if row["task"] == task}
            base_successes = int(by_label["t^0.1"]["base_successes"])
            candidates = []
            for label, exponent in label_to_exponent.items():
                row = by_label[label]
                candidates.append(
                    {
                        "label": label,
                        "exponent": exponent,
                        "n_success": int(row["n_success"]),
                        "success_rate": float(row["success_rate"]),
                    }
                )
            candidates.append(
                {
                    "label": "base",
                    "exponent": 4.0,
                    "n_success": base_successes,
                    "success_rate": base_successes / 100.0,
                }
            )
            best = max(item["n_success"] for item in candidates)
            winners = [item for item in candidates if item["n_success"] == best]
            winners.sort(key=lambda item: tie_rank[item["label"]])
            chosen = winners[0]
            rows.append(
                {
                    "task": task,
                    "band": band,
                    "base_successes": base_successes,
                    "base_success_rate": base_successes / 100.0,
                    "best_label": chosen["label"],
                    "best_exponent": float(chosen["exponent"]),
                    "best_successes": int(chosen["n_success"]),
                    "best_success_rate": float(chosen["success_rate"]),
                }
            )
    return rows


def _plot_best_exponent(root: Path, payload: dict) -> None:
    rows = _best_exponent_rows(payload)
    (root / "best_exponent.json").write_text(json.dumps({"rows": rows}, indent=2) + "\n")
    colors = {"best": "tab:blue", "middle": "tab:orange", "worst": "tab:red"}
    figure, axis = plt.subplots(figsize=(7.2, 4.4))
    for band in ("best", "middle", "worst"):
        band_rows = [row for row in rows if row["band"] == band]
        axis.scatter(
            [row["base_success_rate"] for row in band_rows],
            [row["best_exponent"] for row in band_rows],
            s=42,
            color=colors[band],
            label=f"{band} base rate",
            zorder=3,
        )
        for row in band_rows:
            axis.annotate(
                row["task"].removesuffix("-v3"),
                (row["base_success_rate"], row["best_exponent"]),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=7,
                color=colors[band],
            )
    fit_rows = [row for row in rows if row["task"] != "reach-v3"]
    xs = np.asarray([row["base_success_rate"] for row in fit_rows], dtype=np.float64)
    ys = np.asarray([row["best_exponent"] for row in fit_rows], dtype=np.float64)
    slope, intercept = np.polyfit(xs, ys, 1)
    x_line = np.linspace(0.0, 1.0, 100)
    y_line = np.maximum(0.05, slope * x_line + intercept)
    axis.plot(
        x_line,
        y_line,
        color="0.25",
        linewidth=1.2,
        label=f"fit w/o reach: y=max(0.05, {slope:.2f}x{intercept:+.2f})",
        zorder=2,
    )
    axis.set_yticks([0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0], ["0 (γ=1)", "0.1", "0.25", "0.5", "1", "2", "4 (base)"])
    axis.set_xlim(-0.02, 1.02)
    axis.set_ylim(0.0, 4.35)
    axis.set_xlabel("Base success rate")
    axis.set_ylabel("Best steering exponent")
    axis.set_title("Shared 50-episode bank: best gamma per task")
    axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    path = reports_dir() / "general_task_benchmark" / "schedule_grid_best_exponent.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)
    print(path, flush=True)
    for row in rows:
        print(
            f"{row['band']} {row['task']}: best={row['best_label']} "
            f"exponent={row['best_exponent']:g} success={row['best_successes']}/100 "
            f"(base={row['base_successes']}/100)",
            flush=True,
        )


def _plot(root: Path, payload: dict) -> None:
    # Constant prior first, then rising exponents, then the unsteered base.
    schedule_labels = ["1", "t^0.1", "t^0.25", "t^0.5", "t^1", "t^2"]
    labels = [*schedule_labels, "base"]
    figure, axes = plt.subplots(3, 1, figsize=(8.2, 8.2), sharex=True, sharey=True)
    for axis, band in zip(axes, ("best", "middle", "worst"), strict=True):
        band_rows = [row for row in payload["rows"] if row["band"] == band]
        tasks = list(dict.fromkeys(row["task"] for row in band_rows))
        for task in tasks:
            task_rows = {row["schedule_label"]: row for row in band_rows if row["task"] == task}
            base = task_rows[next(iter(task_rows))]["base_successes"] / 100
            values = [task_rows[label]["success_rate"] for label in schedule_labels]
            values.append(base)
            axis.plot(np.arange(len(labels)), values, marker="o", linewidth=1.2, label=task.removesuffix("-v3"))
        axis.set_ylabel("Success rate")
        axis.set_ylim(-0.02, 1.02)
        axis.set_title(f"{band} base rate, shared 50-episode bank")
        axis.legend(frameon=False, fontsize=7, ncol=3)
    axes[-1].set_xticks(np.arange(len(labels)), labels)
    axes[-1].set_xlabel("gamma")
    figure.tight_layout()
    path = reports_dir() / "general_task_benchmark" / "schedule_grid_m50.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)
    print(path, flush=True)


def _run_schedule(
    *,
    task: str,
    band: str,
    rate: float,
    schedule_name: str,
    schedule: str,
    exponent: float | None,
    label: str,
    root: Path,
    runtime,
    module,
    bank: dict,
    manifest: dict,
    online_ids: list[str],
    version: int,
    action_mean,
    action_std,
) -> None:
    log_path = root / schedule_name / f"{task}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    done = {str(row["episode_id"]) for row in (read_jsonl(log_path) if log_path.exists() else [])}
    if len(done) != (len(read_jsonl(log_path)) if log_path.exists() else 0):
        raise SystemExit(f"{log_path} repeats an episode")
    from robot_memory.retrieved_steering import RetrievedActionSteerer

    for episode_id in online_ids:
        if episode_id in done:
            continue
        record = manifest["episodes"][episode_id]
        seed = int(record["seed"])
        retriever = _bank_retriever(
            bank,
            retrieval_k=1,
            retrieval_mode="top1",
            retrieval_temperature=1.0,
            allowed_tasks=None,
            center=False,
            center_mean=getattr(module, "center_mean", None),
        )
        steerer = RetrievedActionSteerer(
            runtime["policy"],
            module,
            "last_h",
            retriever,
            beta=1.0,
            schedule=schedule,
            transform=getattr(module, "transform_net", None),
            action_mean=action_mean,
            action_std=action_std,
            representation=getattr(module, "feature_representation", "vlm_prefix_output"),
        )
        if steerer.schedule != require_schedule(schedule) or steerer.beta != 1.0:
            raise SystemExit(f"{task} did not keep schedule {schedule} at beta 1")
        if steerer.schedule_from_cosine is not None:
            raise SystemExit(f"{task} attached a cosine exponent to a fixed schedule")
        steerer.install()
        try:
            episode = _rollout(
                runtime,
                seed,
                seed,
                None,
                expected_fingerprint=str(record["config_fingerprint"]),
                fingerprint_version=version,
                task=task,
            )
        finally:
            steerer.uninstall()
        cosines = [float(row["scores"][0]) for row in steerer.retrieval_log]
        if not cosines or any(value != value for value in cosines):
            raise SystemExit(f"{task} {episode_id} recorded no retrieval cosine")
        episode["episode_id"] = episode_id
        episode["noise_seed"] = seed
        episode["config_fingerprint"] = str(record["config_fingerprint"])
        episode["p_calibration"] = rate
        episode["band"] = band
        episode["schedule"] = steerer.schedule
        episode["schedule_label"] = label
        episode["exponent"] = exponent
        episode["mean_cosine"] = _mean(cosines)
        episode["fraction_same_task"] = _same_task_fraction(steerer.retrieval_log, task)
        episode["n_steered_chunks"] = steerer.n_chunks
        append_unique_jsonl(log_path, episode, "episode_id")
        print(
            f"{band} {task} {label} {episode_id}: success={episode['success']} "
            f"cosine={episode['mean_cosine']:.3f} same={episode['fraction_same_task']:.2f}",
            flush=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--policy", default="lerobot/smolvla_metaworld")
    args = parser.parse_args()
    apply_default_env()
    from robot_memory.policy_runtime import load_runtime

    benchmark = results_dir() / "general_task_benchmark"
    published = json.loads((benchmark / "summary.json").read_text())
    grouped = _roster(published)
    root = benchmark / "schedule_grid_m50"
    root.mkdir(parents=True, exist_ok=True)
    _adopt_finished_pow05(benchmark, root)
    bank = build_shared_bank(benchmark)
    if len(set(bank["episode_id"])) != 1750 or len(set(bank["task_id"])) != 35:
        raise SystemExit(
            f"shared bank has {len(set(bank['episode_id']))} episodes from {len(set(bank['task_id']))} tasks"
        )
    print(
        f"shared bank: {len(set(bank['episode_id']))} episodes, {len(bank['episode_id'])} windows, "
        f"beta 1, schedules {[label for _name, _schedule, _exponent, label in SCHEDULES]}",
        flush=True,
    )
    checkpoint = benchmark / "compressor" / "checkpoints" / "general_last_h.pt"
    module = _load_encoder(benchmark / "compressor", "last_h", args.device, checkpoint_path=checkpoint)
    for band, task_row in grouped:
        task = str(task_row["task"])
        manifest, online_ids, version = _online_ids(task)
        pending = []
        for name, schedule, _exponent, _label in SCHEDULES:
            if _complete(root / name / f"{task}.jsonl", online_ids) is None:
                pending.append((name, schedule))
        if not pending:
            print(f"skip {band} {task}: six schedules complete", flush=True)
            continue
        action_mean, action_std = _action_stats(dataset_dir_for(task))
        runtime = load_runtime(task, args.policy, args.device)
        try:
            for name, schedule, exponent, label in SCHEDULES:
                if _complete(root / name / f"{task}.jsonl", online_ids) is not None:
                    print(f"skip {band} {task} {label}", flush=True)
                    continue
                _run_schedule(
                    task=task,
                    band=band,
                    rate=float(task_row["p_calibration"]),
                    schedule_name=name,
                    schedule=schedule,
                    exponent=exponent,
                    label=label,
                    root=root,
                    runtime=runtime,
                    module=module,
                    bank=bank,
                    manifest=manifest,
                    online_ids=online_ids,
                    version=version,
                    action_mean=action_mean,
                    action_std=action_std,
                )
                episodes = _complete(root / name / f"{task}.jsonl", online_ids)
                if episodes is None:
                    raise SystemExit(f"{task} {label} is still incomplete")
                successes = sum(bool(row["success"]) for row in episodes)
                print(f"{band} {task} {label}: {successes}/100", flush=True)
        finally:
            from lerobot.envs import close_envs

            close_envs(runtime["envs"])
        _write_outputs(root, grouped, bank)
    if not _write_outputs(root, grouped, bank):
        raise SystemExit("schedule grid is still incomplete")
    print("SCHEDULE_GRID_M50_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
