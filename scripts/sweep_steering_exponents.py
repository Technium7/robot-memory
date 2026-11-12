#!/usr/bin/env python3
"""Probe half, the prescribed exponent, and double it on calibration scenes.

The published online_eval episodes are not rolled out again. Each probe uses
the same 20 scenes and 3 noise seeds that produced p, so a later fit of
alpha(p) does not read the held-out test. The frozen steering manifest is
left unchanged.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.adaptive_steering import probe_exponents  # noqa: E402
from robot_memory.general_benchmark import append_unique_jsonl, read_jsonl  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.memory_bank import load_bank  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS  # noqa: E402
from robot_memory.tasks import dataset_dir_for, fingerprint_version_for  # noqa: E402
from eval_kv_steering import _bank_retriever, _load_encoder, _rollout  # noqa: E402


def _exponent_name(exponent: float) -> str:
    return f"pow_{exponent:.8f}"


def _action_stats(dataset: Path):
    import torch

    for relative in ("features_last_h/index.json", "features/index.json"):
        path = dataset / relative
        if path.exists():
            signature = json.loads(path.read_text())["action_norm"]
            mean = torch.tensor(signature["mean"], dtype=torch.float32)
            std = torch.tensor(signature["std"], dtype=torch.float32)
            return mean, std
    raise SystemExit(f"{dataset} has no action_norm index")


def _write_summary(root: Path, tasks: list[str]) -> None:
    rows = []
    for task in tasks:
        path = root / task / "summary.json"
        if path.exists():
            rows.append(json.loads(path.read_text()))
    payload = {
        "scenes": "calibration",
        "uses_online_eval": False,
        "factors": [0.5, 1.0, 2.0],
        "tasks": rows,
    }
    (root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")


def _task_summary(task: str, prescribed: float, base_rate: float, probes: list[dict]) -> dict:
    return {
        "task": task,
        "p_calibration": base_rate,
        "prescribed_alpha": prescribed,
        "probes": probes,
    }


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
    steering = {
        row["task"]: row
        for row in json.loads((benchmark / "steering_manifest.json").read_text())["tasks"]
    }
    tasks = list(args.tasks) if args.tasks else list(EVAL_TASKS)
    missing = [task for task in tasks if task not in steering]
    if missing:
        raise SystemExit(f"steering manifest has no exponent for {missing}")
    root = benchmark / "exponent_sweep"
    root.mkdir(parents=True, exist_ok=True)
    checkpoint = benchmark / "compressor" / "checkpoints" / "general_last_h.pt"
    for task in tasks:
        prescribed = float(steering[task]["alpha"])
        exponents = probe_exponents(prescribed)
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        base_rows = read_jsonl(benchmark / "calibration" / f"{task}.jsonl")
        if len(base_rows) != int(steering[task]["n_calibration_episodes"]):
            raise SystemExit(f"{task} calibration log does not match the frozen count")
        base_by_key = {str(row["episode_key"]): row for row in base_rows}
        if len(base_by_key) != len(base_rows):
            raise SystemExit(f"{task} calibration log repeats an episode")
        dataset = dataset_dir_for(task)
        bank_path = benchmark / "banks" / task / "m300.npz"
        if not bank_path.exists():
            raise SystemExit(f"missing task bank {bank_path}")
        version = fingerprint_version_for(task)
        action_mean, action_std = _action_stats(dataset)
        bank = load_bank(bank_path)
        from robot_memory.manifest import assert_memory_episode_ids

        assert_memory_episode_ids(set(bank["episode_id"]), manifest)
        module = _load_encoder(benchmark / "compressor", "last_h", args.device, checkpoint_path=checkpoint)
        runtime = load_runtime(task, args.policy, args.device)
        probes = []
        try:
            for exponent, factor in zip(exponents, (0.5, 1.0, 2.0), strict=True):
                schedule = f"pow:{exponent:.8f}"
                label = _exponent_name(exponent)
                log_path = root / task / f"{label}.jsonl"
                done = {str(row["episode_key"]) for row in read_jsonl(log_path)}
                for row in base_rows:
                    key = str(row["episode_key"])
                    if key in done:
                        continue
                    retriever = _bank_retriever(
                        bank,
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
                        schedule=schedule,
                        transform=getattr(module, "transform_net", None),
                        action_mean=action_mean,
                        action_std=action_std,
                        similarity_beta=False,
                        cosine_gamma=False,
                        representation=getattr(module, "feature_representation", "vlm_prefix_output"),
                    )
                    steerer.install()
                    try:
                        episode = _rollout(
                            runtime,
                            int(row["seed"]),
                            int(row["noise_seed"]),
                            None,
                            expected_fingerprint=str(row["config_fingerprint"]),
                            fingerprint_version=version,
                            task=task,
                        )
                    finally:
                        steerer.uninstall()
                    episode["episode_key"] = key
                    episode["noise_seed"] = int(row["noise_seed"])
                    episode["config_fingerprint"] = str(row["config_fingerprint"])
                    episode["alpha"] = exponent
                    episode["schedule"] = schedule
                    episode["base_success"] = bool(row["success"])
                    episode["n_steered_chunks"] = steerer.n_chunks
                    append_unique_jsonl(log_path, episode, "episode_key")
                    print(
                        f"{task} {label} {key}: success={episode['success']} "
                        f"base={episode['base_success']} steps={episode['n_steps']}",
                        flush=True,
                    )
                logged = read_jsonl(log_path)
                by_key = {str(item["episode_key"]): item for item in logged}
                missing_keys = [key for key in base_by_key if key not in by_key]
                if missing_keys:
                    raise SystemExit(f"{task} {label} is still missing {len(missing_keys)} episodes")
                ordered = [by_key[key] for key in base_by_key]
                successes = sum(bool(item["success"]) for item in ordered)
                base_successes = sum(bool(item["base_success"]) for item in ordered)
                probes.append(
                    {
                        "alpha": exponent,
                        "factor": factor,
                        "n_episodes": len(ordered),
                        "n_success": successes,
                        "success_rate": successes / len(ordered),
                        "base_successes": base_successes,
                        "base_success_rate": base_successes / len(ordered),
                    }
                )
                print(
                    f"{task} {label}: {successes}/{len(ordered)} "
                    f"base {base_successes}/{len(ordered)}",
                    flush=True,
                )
        finally:
            from lerobot.envs import close_envs

            close_envs(runtime["envs"])
        record = _task_summary(task, prescribed, float(steering[task]["p_calibration"]), probes)
        task_dir = root / task
        task_dir.mkdir(parents=True, exist_ok=True)
        (task_dir / "summary.json").write_text(json.dumps(record, indent=2) + "\n")
        _write_summary(root, tasks)
        print(f"Wrote {task_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
