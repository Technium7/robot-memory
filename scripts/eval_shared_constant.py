#!/usr/bin/env python3
"""Constant gamma(t) = t^exponent on the high-success tasks, shared 50-episode bank.

The bank is the same one used by eval_shared_memory.py: the first 50 stored
episodes from each of the 35 evaluation tasks, with no task filter. Only the
seven highest calibration-success tasks are rolled out. The squared
steering_exponent results are left in place and compared when this run finishes.
"""

from __future__ import annotations

import argparse
import json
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
from robot_memory.tasks import dataset_dir_for, fingerprint_version_for  # noqa: E402
from eval_kv_steering import _bank_retriever, _load_encoder, _rollout  # noqa: E402
from eval_low_success_memory import _action_stats, _mean  # noqa: E402
from eval_memory_size_bands import select_bands  # noqa: E402
from robot_memory.shared_memory import build_shared_bank  # noqa: E402
from eval_shared_memory import _same_task_fraction  # noqa: E402


def _shared_bank(benchmark: Path) -> dict:
    try:
        return build_shared_bank(benchmark)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

def _slug(exponent: float) -> str:
    if exponent == 0.5:
        return "pow05"
    return "pow" + f"{exponent:.2f}".replace(".", "")


def _write_summary(
    root: Path,
    tasks: list[dict],
    episodes_by_task: dict[str, list[dict]],
    bank: dict,
    exponent: float,
    schedule: str,
) -> None:
    rows = []
    for task_row in tasks:
        task = task_row["task"]
        episodes = episodes_by_task[task]
        successes = sum(bool(row["success"]) for row in episodes)
        rows.append(
            {
                "task": task,
                "group": "high",
                "p_calibration": float(task_row["p_calibration"]),
                "published_alpha": float(task_row["alpha"]),
                "n_episodes": len(episodes),
                "n_success": successes,
                "success_rate": successes / len(episodes),
                "mean_cosine": _mean([float(row["mean_cosine"]) for row in episodes]),
                "mean_exponent": exponent,
                "fraction_same_task": _mean([float(row["fraction_same_task"]) for row in episodes]),
            }
        )
    payload = {
        "scenes": "online_eval",
        "memory": "50 episodes from each of the 35 evaluation tasks, shared",
        "source_tasks": 35,
        "episodes_per_source_task": 50,
        "n_source_episodes": len(set(bank["episode_id"])),
        "n_windows": len(bank["episode_id"]),
        "schedule": schedule,
        "exponent": exponent,
        "task_filter": False,
        "tasks": [row["task"] for row in tasks],
        "per_source_task": bank["per_task"],
        "rows": rows,
    }
    (root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")


def _load_constant(benchmark: Path, exponent: float) -> dict[str, dict]:
    path = benchmark / f"shared_memory_m50_{_slug(exponent)}" / "summary.json"
    if not path.exists():
        return {}
    return {row["task"]: row for row in json.loads(path.read_text())["rows"]}


def _compare(root: Path, exponent: float) -> None:
    benchmark = results_dir() / "general_task_benchmark"
    constant = json.loads((root / "summary.json").read_text())
    squared = {
        row["task"]: row
        for row in json.loads((benchmark / "shared_memory_m50" / "summary.json").read_text())["rows"]
        if row["group"] == "high"
    }
    published = {row["task"]: row for row in json.loads((benchmark / "summary.json").read_text())["tasks"]}
    other_exponent = 0.15 if exponent == 0.5 else 0.5
    other_constant = _load_constant(benchmark, other_exponent)
    key = f"constant_{exponent}"
    other_key = f"constant_{other_exponent}"
    comparison = []
    for row in constant["rows"]:
        task = row["task"]
        other = squared[task]
        entry = {
            "task": task,
            "p_calibration": row["p_calibration"],
            "base": int(published[task]["base_successes"]),
            "squared_exponent": int(other["n_success"]),
            "squared_mean_exponent": float(other["mean_exponent"]),
            key: int(row["n_success"]),
            "constant_mean_cosine": row["mean_cosine"],
            "squared_mean_cosine": other["mean_cosine"],
            "constant_same_task": row["fraction_same_task"],
            "squared_same_task": other["fraction_same_task"],
        }
        if task in other_constant:
            entry[other_key] = int(other_constant[task]["n_success"])
        comparison.append(entry)
    (root / "comparison.json").write_text(json.dumps({"rows": comparison}, indent=2) + "\n")
    labels = [row["task"].removesuffix("-v3") for row in comparison]
    positions = np.arange(len(comparison))
    series = [("squared exponent", [row["squared_exponent"] / 100 for row in comparison], "0.35")]
    if other_key in comparison[0]:
        series.append((f"constant {other_exponent}", [row[other_key] / 100 for row in comparison], "tab:blue"))
    series.append((f"constant {exponent}", [row[key] / 100 for row in comparison], "tab:orange"))
    width = 0.8 / len(series)
    figure, axis = plt.subplots(figsize=(8.6, 3.6))
    for index, (label, values, color) in enumerate(series):
        offset = (index - (len(series) - 1) / 2) * width
        axis.bar(positions + offset, values, width, label=label, color=color)
    axis.set_xticks(positions, labels, rotation=25, ha="right")
    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel("Success rate")
    axis.set_title("High-success tasks, shared 50-episode bank")
    axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    path = reports_dir() / "general_task_benchmark" / f"shared_constant_{_slug(exponent)}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    print(path, flush=True)
    for row in comparison:
        extra = ""
        if other_key in row:
            extra = f" constant_{other_exponent}={row[other_key]}/100"
        print(
            f"{row['task']}: base={row['base']}/100 squared={row['squared_exponent']}/100 "
            f"constant_{exponent}={row[key]}/100{extra}",
            flush=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--policy", default="lerobot/smolvla_metaworld")
    parser.add_argument("--exponent", type=float, default=0.5)
    args = parser.parse_args()
    apply_default_env()
    from robot_memory.policy_runtime import load_runtime
    from robot_memory.retrieved_steering import RetrievedActionSteerer

    exponent = float(args.exponent)
    if exponent <= 0.0:
        raise SystemExit(f"exponent must be positive, got {exponent}")
    schedule = require_schedule(f"pow:{exponent:.8f}")
    benchmark = results_dir() / "general_task_benchmark"
    published = json.loads((benchmark / "summary.json").read_text())
    tasks = select_bands(published)["high"]
    root = benchmark / f"shared_memory_m50_{_slug(exponent)}"
    root.mkdir(parents=True, exist_ok=True)
    bank = _shared_bank(benchmark)
    print(
        f"shared bank: {len(set(bank['episode_id']))} episodes, {len(bank['episode_id'])} windows, "
        f"schedule {schedule}",
        flush=True,
    )
    checkpoint = benchmark / "compressor" / "checkpoints" / "general_last_h.pt"
    module = _load_encoder(benchmark / "compressor", "last_h", args.device, checkpoint_path=checkpoint)
    finished: dict[str, list[dict]] = {}
    for task_row in tasks:
        task = str(task_row["task"])
        rate = float(task_row["p_calibration"])
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        online_ids = list(manifest["roles"]["online_eval"])
        if len(online_ids) != 100 or len(set(online_ids)) != 100:
            raise SystemExit(f"{task} online_eval has {len(set(online_ids))} unique episodes")
        version = fingerprint_version_for(task)
        action_mean, action_std = _action_stats(dataset_dir_for(task))
        runtime = load_runtime(task, args.policy, args.device)
        log_path = root / f"{task}.jsonl"
        try:
            logged_rows = read_jsonl(log_path) if log_path.exists() else []
            done = {str(row["episode_id"]) for row in logged_rows}
            if len(done) != len(logged_rows):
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
                    schedule=schedule,
                    transform=getattr(module, "transform_net", None),
                    action_mean=action_mean,
                    action_std=action_std,
                    representation=getattr(module, "feature_representation", "vlm_prefix_output"),
                )
                if steerer.schedule != schedule or steerer.schedule_from_cosine is not None:
                    raise SystemExit(f"{task} did not keep a fixed {schedule} schedule")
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
                episode["group"] = "high"
                episode["schedule"] = schedule
                episode["mean_cosine"] = _mean(cosines)
                episode["mean_exponent"] = exponent
                episode["fraction_same_task"] = _same_task_fraction(steerer.retrieval_log, task)
                episode["n_steered_chunks"] = steerer.n_chunks
                append_unique_jsonl(log_path, episode, "episode_id")
                print(
                    f"high {task} {episode_id}: success={episode['success']} "
                    f"cosine={episode['mean_cosine']:.3f} same={episode['fraction_same_task']:.2f} "
                    f"exponent={exponent:.3f}",
                    flush=True,
                )
            logged = read_jsonl(log_path)
            by_id = {str(row["episode_id"]): row for row in logged}
            missing_ids = [episode_id for episode_id in online_ids if episode_id not in by_id]
            if missing_ids:
                raise SystemExit(f"{task} is still missing {len(missing_ids)} episodes")
            finished[task] = [by_id[episode_id] for episode_id in online_ids]
            successes = sum(bool(row["success"]) for row in finished[task])
            print(f"high {task}: {successes}/100", flush=True)
        finally:
            from lerobot.envs import close_envs

            close_envs(runtime["envs"])
    _write_summary(root, tasks, finished, bank, exponent, schedule)
    _compare(root, exponent)
    print(f"SHARED_CONSTANT_{_slug(exponent).upper()}_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
