#!/usr/bin/env python3
"""Compare uncentered vs EMA-centered compressors on the schedule-grid tasks.

The 15 tasks are the five highest, middle, and lowest held-out base rates from
the steering-strength study. Memory is the shared first-50 episodes from each
of the 35 evaluation tasks. Schedules:

  - default ``steering_exponent(p_calibration)``
  - constant ``pow:0.5``

Uncentered ``pow:0.5`` cells reuse ``schedule_grid_m50/pow_0.50`` when complete.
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

from robot_memory.adaptive_steering import steering_exponent  # noqa: E402
from robot_memory.flow_steering import require_schedule  # noqa: E402
from robot_memory.general_benchmark import append_unique_jsonl, read_jsonl  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.memory_bank import load_bank  # noqa: E402
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.reporting import wilson_interval  # noqa: E402
from robot_memory.shared_memory import build_shared_bank  # noqa: E402
from robot_memory.tasks import dataset_dir_for, fingerprint_version_for  # noqa: E402
from eval_kv_steering import _bank_retriever, _load_encoder, _rollout  # noqa: E402
from eval_low_success_memory import _action_stats, _mean  # noqa: E402
from eval_schedule_grid import BEST, MIDDLE, WORST, _complete, _roster  # noqa: E402
from eval_shared_memory import _same_task_fraction  # noqa: E402

COMPRESSORS = (
    ("current", "uncentered"),
    ("ema", "ema_centered"),
)
SCHEDULES = (
    ("default_exponent", "default"),
    ("pow_0.50", "t^0.5"),
)


def _online_ids(task: str) -> tuple[dict, list[str], int]:
    manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
    online_ids = list(manifest["roles"]["online_eval"])
    if len(online_ids) != 100 or len(set(online_ids)) != 100:
        raise SystemExit(f"{task} online_eval has {len(set(online_ids))} unique episodes")
    return manifest, online_ids, fingerprint_version_for(task)


def _load_current_bank(benchmark: Path) -> dict:
    return build_shared_bank(benchmark)


def _load_ema_bank(benchmark: Path) -> dict:
    path = benchmark / "compressor_ema" / "banks" / "shared_m50.npz"
    if not path.exists():
        raise SystemExit(f"missing EMA shared bank {path}; run build_general_ema_banks.py first")
    bank = load_bank(path)
    if len(set(bank["episode_id"])) != 1750 or len(set(bank.get("task_id") or [])) != 35:
        raise SystemExit(
            f"EMA bank has {len(set(bank['episode_id']))} episodes from "
            f"{len(set(bank.get('task_id') or []))} tasks"
        )
    return bank


def _adopt_current_pow05(benchmark: Path, root: Path) -> None:
    source_dir = benchmark / "schedule_grid_m50" / "pow_0.50"
    dest_dir = root / "current" / "pow_0.50"
    dest_dir.mkdir(parents=True, exist_ok=True)
    for task in (*BEST, *MIDDLE, *WORST):
        _manifest, online_ids, _version = _online_ids(task)
        dest = dest_dir / f"{task}.jsonl"
        if _complete(dest, online_ids) is not None:
            continue
        source = source_dir / f"{task}.jsonl"
        adopted = _complete(source, online_ids)
        if adopted is None:
            print(f"current pow0.5 {task}: schedule_grid cell incomplete, will roll", flush=True)
            continue
        if dest.exists():
            raise SystemExit(f"{dest} is partial while {source} is complete")
        shutil.copyfile(source, dest)
        dest.with_suffix(".reused").write_text(str(source) + "\n")
        successes = sum(bool(row["success"]) for row in adopted)
        print(f"reuse current pow_0.50 {task}: {successes}/100 from {source}", flush=True)


def _schedule_for(task_row: dict, schedule_name: str) -> tuple[str, float | None, object]:
    rate = float(task_row["p_calibration"])
    if schedule_name == "default_exponent":
        exponent = float(steering_exponent(rate))
        return f"pow:{exponent:.8f}", exponent, (lambda cosine, success_rate=rate: steering_exponent(success_rate, cosine))
    if schedule_name == "pow_0.50":
        return "pow:0.5", 0.5, None
    raise SystemExit(f"unknown schedule {schedule_name}")


def _run_cell(
    *,
    compressor: str,
    schedule_name: str,
    label: str,
    band: str,
    task_row: dict,
    root: Path,
    runtime,
    module,
    bank: dict,
) -> list[dict]:
    task = str(task_row["task"])
    manifest, online_ids, version = _online_ids(task)
    log_path = root / compressor / schedule_name / f"{task}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    finished = _complete(log_path, online_ids)
    if finished is not None:
        return finished
    schedule, exponent, schedule_from_cosine = _schedule_for(task_row, schedule_name)
    action_mean, action_std = _action_stats(dataset_dir_for(task))
    from robot_memory.retrieved_steering import RetrievedActionSteerer

    done = {str(row["episode_id"]) for row in (read_jsonl(log_path) if log_path.exists() else [])}
    if len(done) != (len(read_jsonl(log_path)) if log_path.exists() else 0):
        raise SystemExit(f"{log_path} repeats an episode")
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
            schedule=schedule if schedule_from_cosine is None else "pow:0.50000000",
            transform=getattr(module, "transform_net", None),
            action_mean=action_mean,
            action_std=action_std,
            representation=getattr(module, "feature_representation", "vlm_prefix_output"),
            schedule_from_cosine=schedule_from_cosine,
        )
        if schedule_from_cosine is None:
            if steerer.schedule != require_schedule(schedule) or steerer.beta != 1.0:
                raise SystemExit(f"{task} did not keep schedule {schedule} at beta 1")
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
        cosines = []
        exponents = []
        for row in steerer.retrieval_log:
            if "retrieval_cosine" in row:
                cosines.append(float(row["retrieval_cosine"]))
            elif row.get("scores"):
                cosines.append(float(row["scores"][0]))
            if "gamma_exponent" in row:
                exponents.append(float(row["gamma_exponent"]))
            elif exponent is not None:
                exponents.append(float(exponent))
        if not cosines or any(value != value for value in cosines):
            raise SystemExit(f"{compressor} {schedule_name} {task} {episode_id} recorded no cosine")
        episode["episode_id"] = episode_id
        episode["noise_seed"] = seed
        episode["config_fingerprint"] = str(record["config_fingerprint"])
        episode["p_calibration"] = float(task_row["p_calibration"])
        episode["band"] = band
        episode["compressor"] = compressor
        episode["schedule_name"] = schedule_name
        episode["schedule_label"] = label
        episode["exponent"] = exponent
        episode["mean_cosine"] = _mean(cosines)
        episode["mean_exponent"] = _mean(exponents) if exponents else exponent
        episode["fraction_same_task"] = _same_task_fraction(steerer.retrieval_log, task)
        episode["n_steered_chunks"] = steerer.n_chunks
        append_unique_jsonl(log_path, episode, "episode_id")
        print(
            f"{compressor} {band} {task} {label} {episode_id}: success={episode['success']} "
            f"cosine={episode['mean_cosine']:.3f} exp={episode['mean_exponent']:.3f}",
            flush=True,
        )
    finished = _complete(log_path, online_ids)
    if finished is None:
        raise SystemExit(f"{log_path} is still incomplete")
    return finished


def _row(band: str, task_row: dict, compressor: str, schedule_name: str, label: str, episodes: list[dict], reused: bool) -> dict:
    successes = sum(bool(row["success"]) for row in episodes)
    low, high = wilson_interval(successes, len(episodes))
    rate = float(task_row["p_calibration"])
    return {
        "task": task_row["task"],
        "band": band,
        "base_successes": int(task_row["base_successes"]),
        "p_calibration": rate,
        "default_exponent": float(steering_exponent(rate)),
        "compressor": compressor,
        "schedule": schedule_name,
        "schedule_label": label,
        "n_episodes": len(episodes),
        "n_success": successes,
        "success_rate": successes / len(episodes),
        "wilson_low": low,
        "wilson_high": high,
        "mean_cosine": _mean([float(row["mean_cosine"]) for row in episodes]),
        "mean_exponent": _mean([float(row.get("mean_exponent", float("nan"))) for row in episodes]),
        "fraction_same_task": _mean([float(row["fraction_same_task"]) for row in episodes]),
        "reused": reused,
    }


def _write_summary(root: Path, grouped: list[tuple[str, dict]], banks: dict[str, dict]) -> bool:
    rows = []
    complete = True
    for band, task_row in grouped:
        task = str(task_row["task"])
        _manifest, online_ids, _version = _online_ids(task)
        for compressor, _cname in COMPRESSORS:
            for schedule_name, label in SCHEDULES:
                path = root / compressor / schedule_name / f"{task}.jsonl"
                episodes = _complete(path, online_ids)
                if episodes is None:
                    complete = False
                    continue
                rows.append(
                    _row(
                        band,
                        task_row,
                        compressor,
                        schedule_name,
                        label,
                        episodes,
                        path.with_suffix(".reused").exists(),
                    )
                )
    payload = {
        "scenes": "online_eval",
        "memory": "50 episodes from each of the 35 evaluation tasks, shared",
        "source_tasks": 35,
        "episodes_per_source_task": 50,
        "n_source_episodes": {name: len(set(bank["episode_id"])) for name, bank in banks.items()},
        "n_windows": {name: len(bank["episode_id"]) for name, bank in banks.items()},
        "task_filter": False,
        "retrieval": "top1",
        "beta": 1.0,
        "schedules": [label for _name, label in SCHEDULES],
        "compressors": [name for name, _label in COMPRESSORS],
        "complete": complete,
        "rows": rows,
    }
    (root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    if complete:
        _plot(root, payload)
        _write_markdown(root, payload)
    return complete


def _plot(root: Path, payload: dict) -> None:
    figure, axes = plt.subplots(3, 2, figsize=(10.5, 8.8), sharey=True)
    schedule_titles = {"default_exponent": "default steering_exponent(p)", "pow_0.50": "constant t^0.5"}
    for col, (schedule_name, _label) in enumerate(SCHEDULES):
        for row_i, band in enumerate(("best", "middle", "worst")):
            axis = axes[row_i, col]
            band_rows = [row for row in payload["rows"] if row["band"] == band and row["schedule"] == schedule_name]
            tasks = list(dict.fromkeys(row["task"] for row in band_rows))
            positions = np.arange(len(tasks))
            width = 0.36
            current = []
            ema = []
            bases = []
            for task in tasks:
                by_comp = {row["compressor"]: row for row in band_rows if row["task"] == task}
                current.append(float(by_comp["current"]["success_rate"]))
                ema.append(float(by_comp["ema"]["success_rate"]))
                bases.append(int(by_comp["current"]["base_successes"]) / 100.0)
            axis.bar(positions - width / 2, current, width, label="current", color="0.35")
            axis.bar(positions + width / 2, ema, width, label="EMA", color="tab:blue")
            axis.plot(positions, bases, "o", color="tab:red", markersize=4, label="base")
            axis.set_xticks(positions, [task.removesuffix("-v3") for task in tasks], rotation=25, ha="right")
            axis.set_ylim(0.0, 1.0)
            if col == 0:
                axis.set_ylabel("Success rate")
            if row_i == 0:
                axis.set_title(schedule_titles[schedule_name])
            if col == 1:
                axis.text(1.02, 0.5, f"{band} base", transform=axis.transAxes, va="center", rotation=90)
            if row_i == 0 and col == 0:
                axis.legend(frameon=False, fontsize=8)
    figure.suptitle("Current vs EMA-centered compressor, shared 50-episode bank")
    figure.tight_layout()
    path = reports_dir() / "general_task_benchmark" / "ema_compressor_compare.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)
    print(path, flush=True)


def _write_markdown(root: Path, payload: dict) -> None:
    lines = [
        "# Current vs EMA-centered compressor",
        "",
        "Shared bank: first 50 stored episodes from each of the 35 evaluation tasks.",
        "Tasks: five highest / middle / lowest held-out base rates from the steering-strength study.",
        "Schedules: default `steering_exponent(p_calibration)` and constant `t^0.5`.",
        "",
    ]
    for schedule_name, label in SCHEDULES:
        lines.append(f"## {label}")
        lines.append("")
        lines.append("| Band | Task | Base | Current | EMA | Δ |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for band in ("best", "middle", "worst"):
            band_rows = [row for row in payload["rows"] if row["band"] == band and row["schedule"] == schedule_name]
            tasks = list(dict.fromkeys(row["task"] for row in band_rows))
            for task in tasks:
                by_comp = {row["compressor"]: row for row in band_rows if row["task"] == task}
                cur = by_comp["current"]
                ema = by_comp["ema"]
                delta = int(ema["n_success"]) - int(cur["n_success"])
                lines.append(
                    f"| {band} | {task.removesuffix('-v3')} | {cur['base_successes']} | "
                    f"{cur['n_success']}/100 | {ema['n_success']}/100 | {delta:+d} |"
                )
        lines.append("")
        for band in ("best", "middle", "worst"):
            band_rows = [row for row in payload["rows"] if row["band"] == band and row["schedule"] == schedule_name]
            cur = np.mean([row["success_rate"] for row in band_rows if row["compressor"] == "current"])
            ema = np.mean([row["success_rate"] for row in band_rows if row["compressor"] == "ema"])
            lines.append(f"- {band} macro: current {cur:.2f}, EMA {ema:.2f}, Δ {ema - cur:+.2f}")
        lines.append("")
    path = reports_dir() / "general_task_benchmark" / "ema_compressor_compare.md"
    path.write_text("\n".join(lines) + "\n")
    print(path, flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--policy", default="lerobot/smolvla_metaworld")
    parser.add_argument(
        "--compressors",
        nargs="*",
        default=["current", "ema"],
        choices=["current", "ema"],
    )
    parser.add_argument(
        "--schedules",
        nargs="*",
        default=["default_exponent", "pow_0.50"],
        choices=["default_exponent", "pow_0.50"],
    )
    args = parser.parse_args()
    apply_default_env()
    from robot_memory.policy_runtime import load_runtime

    benchmark = results_dir() / "general_task_benchmark"
    published = json.loads((benchmark / "summary.json").read_text())
    grouped = _roster(published)
    root = benchmark / "ema_compressor_compare"
    root.mkdir(parents=True, exist_ok=True)
    if "current" in args.compressors and "pow_0.50" in args.schedules:
        _adopt_current_pow05(benchmark, root)

    banks = {}
    modules = {}
    if "current" in args.compressors:
        banks["current"] = _load_current_bank(benchmark)
        modules["current"] = _load_encoder(
            benchmark / "compressor",
            "last_h",
            args.device,
            checkpoint_path=benchmark / "compressor" / "checkpoints" / "general_last_h.pt",
        )
    if "ema" in args.compressors:
        banks["ema"] = _load_ema_bank(benchmark)
        modules["ema"] = _load_encoder(
            benchmark / "compressor_ema",
            "last_h",
            args.device,
            checkpoint_path=benchmark / "compressor_ema" / "checkpoints" / "general_last_h_ema.pt",
        )
        if not getattr(modules["ema"], "ema_centered", False) or getattr(modules["ema"], "center_mean", None) is None:
            raise SystemExit("EMA checkpoint did not load an ema_mean for retrieval centering")

    for name, bank in banks.items():
        print(
            f"{name} bank: {len(set(bank['episode_id']))} episodes, {len(bank['episode_id'])} windows",
            flush=True,
        )

    for band, task_row in grouped:
        task = str(task_row["task"])
        pending = []
        for compressor in args.compressors:
            for schedule_name in args.schedules:
                path = root / compressor / schedule_name / f"{task}.jsonl"
                _manifest, online_ids, _version = _online_ids(task)
                if _complete(path, online_ids) is None:
                    pending.append((compressor, schedule_name))
        if not pending:
            print(f"skip {band} {task}: requested cells complete", flush=True)
            continue
        runtime = load_runtime(task, args.policy, args.device)
        try:
            for compressor, schedule_name in pending:
                label = dict(SCHEDULES)[schedule_name]
                episodes = _run_cell(
                    compressor=compressor,
                    schedule_name=schedule_name,
                    label=label,
                    band=band,
                    task_row=task_row,
                    root=root,
                    runtime=runtime,
                    module=modules[compressor],
                    bank=banks[compressor],
                )
                successes = sum(bool(row["success"]) for row in episodes)
                print(f"{compressor} {band} {task} {label}: {successes}/100", flush=True)
        finally:
            from lerobot.envs import close_envs

            close_envs(runtime["envs"])
        _write_summary(root, grouped, banks)

    if not _write_summary(root, grouped, banks):
        raise SystemExit("EMA compressor comparison is still incomplete")
    print("EMA_COMPRESSOR_COMPARE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
