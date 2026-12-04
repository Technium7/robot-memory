#!/usr/bin/env python3
"""Memory-size sweep for the middle and highest calibration-success tasks.

Tasks are ordered by calibration success. The middle seven are the central
band of the 35-task roster, and the highest seven are the top of that order.
The lowest seven were already evaluated separately. Each retrieval uses
``p = clip(r / beta, 0.05, 4)`` from ``steering_exponent``, with ``beta`` the retrieval cosine. Memory is a nested prefix of the published
300-episode bank. The published ``alpha(p)`` manifest is not rewritten.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.adaptive_steering import steering_exponent  # noqa: E402
from robot_memory.general_benchmark import append_unique_jsonl, read_jsonl  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.memory_bank import load_bank  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.tasks import dataset_dir_for, fingerprint_version_for  # noqa: E402
from eval_kv_steering import _bank_retriever, _load_encoder, _rollout  # noqa: E402
from eval_low_success_memory import SIZES, _action_stats, _mean, _size_summary, _subset_bank  # noqa: E402
from plot_memory_size_bands import write_plots  # noqa: E402

BAND_SIZE = 7


def select_bands(summary: dict) -> dict[str, list[dict]]:
    ordered = sorted(summary["tasks"], key=lambda row: (float(row["p_calibration"]), str(row["task"])))
    if len(ordered) < BAND_SIZE * 3:
        raise SystemExit(f"need at least {BAND_SIZE * 3} tasks, found {len(ordered)}")
    middle = (len(ordered) - BAND_SIZE) // 2
    bands = {
        "medium": ordered[middle : middle + BAND_SIZE],
        "high": ordered[-BAND_SIZE:],
    }
    names = [row["task"] for band in bands.values() for row in band]
    if len(names) != len(set(names)):
        raise SystemExit(f"band selection overlaps: {names}")
    return bands


def _write_global(root: Path, bands: dict[str, list[dict]]) -> None:
    rows = []
    for band, tasks in bands.items():
        for task in tasks:
            for size in SIZES:
                path = root / task["task"] / f"m{size}.json"
                if not path.exists():
                    continue
                row = json.loads(path.read_text())
                row["group"] = band
                rows.append(row)
    payload = {
        "scenes": "online_eval",
        "selection": "central 7 and top 7 by p_calibration",
        "sizes": list(SIZES),
        "schedule": "steering_exponent(p_calibration)",
        "exponent_clip": [0.15, 0.5],
        "groups": {
            band: [
                {"task": row["task"], "p_calibration": float(row["p_calibration"]), "published_alpha": float(row["alpha"])}
                for row in tasks
            ]
            for band, tasks in bands.items()
        },
        "rows": rows,
    }
    (root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--policy", default="lerobot/smolvla_metaworld")
    args = parser.parse_args()
    apply_default_env()
    from robot_memory.policy_runtime import load_runtime
    from robot_memory.retrieved_steering import RetrievedActionSteerer

    benchmark = results_dir() / "general_task_benchmark"
    published = json.loads((benchmark / "summary.json").read_text())
    bands = select_bands(published)
    for band, tasks in bands.items():
        print(f"band {band}:", flush=True)
        for row in tasks:
            print(f"  {row['task']} p={float(row['p_calibration']):.3f} published_alpha={float(row['alpha']):.3f}", flush=True)
    root = benchmark / "memory_size_bands"
    root.mkdir(parents=True, exist_ok=True)
    checkpoint = benchmark / "compressor" / "checkpoints" / "general_last_h.pt"
    module = _load_encoder(benchmark / "compressor", "last_h", args.device, checkpoint_path=checkpoint)
    for band, tasks in bands.items():
        for task_row in tasks:
            task = str(task_row["task"])
            rate = float(task_row["p_calibration"])
            manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
            online_ids = list(manifest["roles"]["online_eval"])
            if len(online_ids) != 100 or len(set(online_ids)) != 100:
                raise SystemExit(f"{task} online_eval has {len(set(online_ids))} unique episodes")
            stored = json.loads((benchmark / "banks" / task / "selected_episodes.json").read_text())
            if len(stored) < max(SIZES):
                raise SystemExit(f"{task} bank list has {len(stored)} episodes")
            bank = load_bank(benchmark / "banks" / task / "m300.npz")
            version = fingerprint_version_for(task)
            action_mean, action_std = _action_stats(dataset_dir_for(task))
            runtime = load_runtime(task, args.policy, args.device)

            def exponent_for(cosine: float, success_rate: float = rate) -> float:
                return steering_exponent(success_rate, cosine)

            try:
                for size in SIZES:
                    log_path = root / task / f"m{size}.jsonl"
                    logged_rows = read_jsonl(log_path)
                    done = {str(row["episode_id"]) for row in logged_rows}
                    if len(done) != len(logged_rows):
                        raise SystemExit(f"{log_path} repeats an episode")
                    subset = _subset_bank(bank, stored[:size])
                    unique = list(dict.fromkeys(subset["episode_id"]))
                    if len(unique) != size:
                        raise SystemExit(f"{task} m{size} has {len(unique)} episodes")
                    for episode_id in online_ids:
                        if episode_id in done:
                            continue
                        record = manifest["episodes"][episode_id]
                        seed = int(record["seed"])
                        retriever = _bank_retriever(
                            subset,
                            retrieval_k=1,
                            retrieval_mode="top1",
                            retrieval_temperature=1.0,
                            allowed_tasks=[task],
                            center=False,
                            center_mean=getattr(module, "center_mean", None),
                        )
                        steerer = RetrievedActionSteerer(
                            runtime["policy"],
                            module,
                            "last_h",
                            retriever,
                            beta=1.0,
                            schedule="pow:0.15000000",
                            transform=getattr(module, "transform_net", None),
                            action_mean=action_mean,
                            action_std=action_std,
                            representation=getattr(module, "feature_representation", "vlm_prefix_output"),
                            schedule_from_cosine=exponent_for,
                        )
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
                        cosines = [float(row["retrieval_cosine"]) for row in steerer.retrieval_log]
                        exponents = [float(row["gamma_exponent"]) for row in steerer.retrieval_log]
                        if not cosines:
                            raise SystemExit(f"{task} {episode_id} recorded no retrievals")
                        episode["episode_id"] = episode_id
                        episode["noise_seed"] = seed
                        episode["config_fingerprint"] = str(record["config_fingerprint"])
                        episode["p_calibration"] = rate
                        episode["memory_episodes"] = size
                        episode["group"] = band
                        episode["mean_cosine"] = _mean(cosines)
                        episode["mean_exponent"] = _mean(exponents)
                        episode["n_steered_chunks"] = steerer.n_chunks
                        append_unique_jsonl(log_path, episode, "episode_id")
                        print(
                            f"{band} {task} m{size} {episode_id}: success={episode['success']} "
                            f"cosine={episode['mean_cosine']:.3f} exponent={episode['mean_exponent']:.3f}",
                            flush=True,
                        )
                    logged = read_jsonl(log_path)
                    by_id = {str(row["episode_id"]): row for row in logged}
                    missing_ids = [episode_id for episode_id in online_ids if episode_id not in by_id]
                    if missing_ids:
                        raise SystemExit(f"{task} m{size} is still missing {len(missing_ids)} episodes")
                    ordered_eps = [by_id[episode_id] for episode_id in online_ids]
                    payload = _size_summary(task, rate, size, ordered_eps, len(subset["episode_id"]))
                    payload["group"] = band
                    (root / task / f"m{size}.json").write_text(json.dumps(payload, indent=2) + "\n")
                    _write_global(root, bands)
                    print(
                        f"{band} {task} m{size}: {payload['n_success']}/{payload['n_episodes']} "
                        f"cosine={payload['mean_cosine']:.3f} exponent={payload['mean_exponent']:.3f}",
                        flush=True,
                    )
            finally:
                from lerobot.envs import close_envs

                close_envs(runtime["envs"])
    write_plots(root / "summary.json")
    print("MEMORY_SIZE_BANDS_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
