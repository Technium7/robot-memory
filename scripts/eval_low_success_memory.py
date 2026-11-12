#!/usr/bin/env python3
"""Steered rollouts for tasks whose calibration success is below 0.1.

The exponent is the squared schedule, ``steering_exponent(p, cosine)``, with
``p`` taken from calibration and the cosine taken from that chunk's top-1
retrieval. Memory is a nested prefix of the published 300-episode bank:
50, then 100, then 200, then 300. The scenes are the held-out online_eval
episodes. The published ``alpha(p)`` manifest is not rewritten.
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


def _action_stats(dataset: Path):
    import torch

    for relative in ("features_last_h/index.json", "features/index.json"):
        path = dataset / relative
        if path.exists():
            signature = json.loads(path.read_text())["action_norm"]
            return (
                torch.tensor(signature["mean"], dtype=torch.float32),
                torch.tensor(signature["std"], dtype=torch.float32),
            )
    raise SystemExit(f"{dataset} has no action_norm index")

SIZES = (50, 100, 200, 300)
SUCCESS_LIMIT = 0.1


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _subset_bank(bank: dict, episode_ids: list[str]) -> dict:
    keep = set(episode_ids)
    index = [row for row, episode_id in enumerate(bank["episode_id"]) if episode_id in keep]
    found = {bank["episode_id"][row] for row in index}
    missing = [episode_id for episode_id in episode_ids if episode_id not in found]
    if missing:
        raise SystemExit(f"bank is missing {len(missing)} requested episodes, first {missing[:3]}")
    sliced = {
        "z": bank["z"][index],
        "action_chunk": bank["action_chunk"][index],
        "timestep": bank["timestep"][index],
        "episode_id": [bank["episode_id"][row] for row in index],
    }
    if bank.get("task_id"):
        sliced["task_id"] = [bank["task_id"][row] for row in index]
    return sliced


def _low_tasks(summary: dict) -> list[dict]:
    chosen = [row for row in summary["tasks"] if float(row["p_calibration"]) < SUCCESS_LIMIT]
    if not chosen:
        raise SystemExit(f"no tasks have calibration success below {SUCCESS_LIMIT}")
    return chosen


def _size_summary(task: str, rate: float, size: int, episodes: list[dict], n_windows: int) -> dict:
    successes = sum(bool(row["success"]) for row in episodes)
    return {
        "task": task,
        "p_calibration": rate,
        "memory_episodes": size,
        "n_windows": n_windows,
        "n_episodes": len(episodes),
        "n_success": successes,
        "success_rate": successes / len(episodes),
        "mean_cosine": _mean([float(row["mean_cosine"]) for row in episodes]),
        "mean_exponent": _mean([float(row["mean_exponent"]) for row in episodes]),
    }


def _write_global(root: Path, tasks: list[str]) -> None:
    rows = []
    for task in tasks:
        for size in SIZES:
            path = root / task / f"m{size}.json"
            if path.exists():
                rows.append(json.loads(path.read_text()))
    payload = {
        "scenes": "online_eval",
        "success_limit": SUCCESS_LIMIT,
        "sizes": list(SIZES),
        "schedule": "steering_exponent(p_calibration, retrieval_cosine)",
        "exponent_clip": [0.15, 2.5],
        "rows": rows,
    }
    (root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--policy", default="lerobot/smolvla_metaworld")
    args = parser.parse_args()
    apply_default_env()
    from robot_memory.policy_runtime import load_runtime
    from robot_memory.retrieved_steering import RetrievedActionSteerer

    benchmark = results_dir() / "general_task_benchmark"
    published = json.loads((benchmark / "summary.json").read_text())
    selected = _low_tasks(published)
    by_task = {row["task"]: row for row in selected}
    tasks = list(args.tasks) if args.tasks else [row["task"] for row in selected]
    missing = [task for task in tasks if task not in by_task]
    if missing:
        raise SystemExit(f"not a calibration-success-below-{SUCCESS_LIMIT} task: {missing}")
    root = benchmark / "low_success_memory"
    root.mkdir(parents=True, exist_ok=True)
    checkpoint = benchmark / "compressor" / "checkpoints" / "general_last_h.pt"
    module = _load_encoder(benchmark / "compressor", "last_h", args.device, checkpoint_path=checkpoint)
    for task in tasks:
        rate = float(by_task[task]["p_calibration"])
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        online_ids = list(manifest["roles"]["online_eval"])
        if len(online_ids) != 100 or len(set(online_ids)) != 100:
            raise SystemExit(f"{task} online_eval has {len(set(online_ids))} unique episodes")
        selected_path = benchmark / "banks" / task / "selected_episodes.json"
        stored = json.loads(selected_path.read_text())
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
                done = {str(row["episode_id"]) for row in read_jsonl(log_path)}
                if len(done) != len(read_jsonl(log_path)):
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
                    episode["mean_cosine"] = _mean(cosines)
                    episode["mean_exponent"] = _mean(exponents)
                    episode["n_steered_chunks"] = steerer.n_chunks
                    append_unique_jsonl(log_path, episode, "episode_id")
                    print(
                        f"{task} m{size} {episode_id}: success={episode['success']} "
                        f"cosine={episode['mean_cosine']:.3f} exponent={episode['mean_exponent']:.3f}",
                        flush=True,
                    )
                logged = read_jsonl(log_path)
                by_id = {str(row["episode_id"]): row for row in logged}
                missing_ids = [episode_id for episode_id in online_ids if episode_id not in by_id]
                if missing_ids:
                    raise SystemExit(f"{task} m{size} is still missing {len(missing_ids)} episodes")
                ordered = [by_id[episode_id] for episode_id in online_ids]
                payload = _size_summary(task, rate, size, ordered, len(subset["episode_id"]))
                (root / task / f"m{size}.json").write_text(json.dumps(payload, indent=2) + "\n")
                _write_global(root, tasks)
                print(
                    f"{task} m{size}: {payload['n_success']}/{payload['n_episodes']} "
                    f"cosine={payload['mean_cosine']:.3f} exponent={payload['mean_exponent']:.3f}",
                    flush=True,
                )
        finally:
            from lerobot.envs import close_envs

            close_envs(runtime["envs"])
    print("LOW_SUCCESS_MEMORY_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
