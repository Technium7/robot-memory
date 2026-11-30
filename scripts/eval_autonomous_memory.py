#!/usr/bin/env python3
"""Static expert versus autonomous memory on matched evaluation episodes.

The VLA and the compressor stay frozen. Memory subsets come from the plan
written by ``build_autonomous_memory_bank.py``. Diagnostic collection is a
separate process and must not be running.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.autonomous_memory import (  # noqa: E402
    rows_in_time_order,
    temporal_keep_indices,
    write_expert_vs_autonomous_report,
)
from robot_memory.continual import assert_slice_is_screen, retrieval_arm  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.memory_bank import load_bank  # noqa: E402
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.policy_runtime import action_norm_signature, load_runtime  # noqa: E402
from robot_memory.rollout_state import append_jsonl  # noqa: E402
from robot_memory.shared_memory import subset_bank  # noqa: E402
from robot_memory.tasks import dataset_dir_for, fingerprint_version_for  # noqa: E402
from eval_cross_task_smoothness import _UnsteeredTap, _silence_rollout_progress  # noqa: E402
from eval_intent_retrieval import _calibration, _make_steerer  # noqa: E402
from eval_kv_steering import _load_encoder, _rollout  # noqa: E402


def _collector_running() -> bool:
    proc = Path("/proc")
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            command = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode()
        except OSError:
            continue
        if "collect_diagnostic_rollouts.py" in command:
            return True
    return False


def _done(path: Path) -> set[str]:
    found = set()
    if not path.exists():
        return found
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            found.add(str(json.loads(line)["episode_id"]))
        except json.JSONDecodeError:
            continue
    return found


def _take(bank: dict, indices: list[int]) -> dict:
    import torch

    index = torch.as_tensor(indices, dtype=torch.long)
    taken = {
        "z": bank["z"].index_select(0, index).contiguous(),
        "action_chunk": bank["action_chunk"].index_select(0, index).contiguous(),
        "timestep": bank["timestep"][indices] if hasattr(bank["timestep"], "__getitem__") else bank["timestep"],
        "episode_id": [bank["episode_id"][int(item)] for item in indices],
        "metadata": dict(bank.get("metadata") or {}),
    }
    if "task_id" in bank:
        taken["task_id"] = [bank["task_id"][int(item)] for item in indices]
    return taken


def _window_bank(bank: dict, episode_ids: list[str], target: int) -> dict:
    ordered = rows_in_time_order(bank["episode_id"], bank["timestep"].tolist(), episode_ids)
    kept = temporal_keep_indices(len(ordered), int(target))
    return _take(bank, [ordered[index] for index in kept])


def _refresh(plan_path: Path, quality_path: Path, output: Path, report_path: Path, matched_baseline: Path | None) -> None:
    write_expert_vs_autonomous_report(
        plan_path,
        quality_path,
        output,
        report_path,
        results_dir() / "autonomous_continual_learning" / "diagnostic_unsteered" / "summary.json",
        matched_baseline=matched_baseline,
        adopt_matched_baseline=matched_baseline is not None,
    )


def main() -> int:
    _silence_rollout_progress()
    if _collector_running():
        raise SystemExit("diagnostic collection is using the GPU; the comparison stays queued")
    apply_default_env()
    import argparse
    import torch
    import yaml

    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, default=None)
    parser.add_argument("--quality", type=Path, default=None)
    parser.add_argument("--autonomous-bank", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--matched-baseline", type=Path, default=None)
    args = parser.parse_args()
    bank_dir = results_dir() / "autonomous_continual_learning" / "banks"
    plan_path = args.plan or (bank_dir / "plan.json")
    quality_path = args.quality or (bank_dir / "quality.json")
    plan = json.loads(plan_path.read_text())
    output = args.output or (results_dir() / "autonomous_continual_learning" / "expert_vs_autonomous")
    report_path = args.report or (reports_dir() / "autonomous_continual_learning" / "expert_vs_autonomous_memory.md")
    matched_baseline = args.matched_baseline
    output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((ROOT / "configs" / "general_task_benchmark.yaml").read_text())
    rates = {
        row["task"]: float(row["p_calibration"])
        for row in json.loads((results_dir() / "general_task_benchmark" / "steering_manifest.json").read_text())["tasks"]
    }
    expert_path = results_dir() / "general_task_benchmark" / "compressor_ema_cross_task" / "banks" / "shared_m50.npz"
    checkpoint = (
        results_dir()
        / "general_task_benchmark"
        / "compressor_ema_cross_task"
        / "checkpoints"
        / "general_last_h_ema_cross_task.pt"
    )
    expert_bank = load_bank(expert_path)
    autonomous_bank = load_bank(args.autonomous_bank or (bank_dir / "unsteered_success.npz"))
    calibration = _calibration(results_dir() / "cross_task_intent_retrieval" / "offline_coverage" / "summary.json")
    (output / "protocol.json").write_text(json.dumps(plan["protocol"], indent=2) + "\n")
    for record in plan["comparisons"]:
        assert_slice_is_screen(record["task"], 0)
        if record["task"] not in rates:
            raise SystemExit(f"steering manifest has no calibration rate for {record['task']}")
    for record in plan["comparisons"]:
        task = record["task"]
        pending = _pending_jobs(output, record)
        if not pending:
            print(f"complete {task}", flush=True)
            continue
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        runtime = load_runtime(task, config["policy"], "cuda")
        policy = runtime["policy"]
        if int(policy.config.chunk_size) != 50 or int(policy.model.config.num_steps) != 10:
            raise SystemExit(f"{task} expected chunk 50 and 10 flow steps")
        module = _load_encoder(
            results_dir() / "general_task_benchmark" / "compressor_ema_cross_task",
            "last_h",
            "cuda",
            checkpoint_path=checkpoint,
        )
        frozen = {name: parameter.detach().cpu().clone() for name, parameter in module.named_parameters()}
        ema = None if getattr(module, "center_mean", None) is None else module.center_mean.detach().cpu().clone()
        stats = action_norm_signature(runtime["normalizer"])
        mean = torch.tensor(stats["mean"][:4], dtype=torch.float32)
        std = torch.tensor(stats["std"][:4], dtype=torch.float32)
        try:
            for job in pending:
                _run_job(
                    job,
                    record,
                    output,
                    runtime,
                    policy,
                    module,
                    expert_bank,
                    autonomous_bank,
                    rates[task],
                    mean,
                    std,
                    calibration,
                    manifest,
                )
        finally:
            for name, parameter in module.named_parameters():
                if not torch.equal(frozen[name], parameter.detach().cpu()):
                    raise SystemExit(f"autonomous evaluation changed compressor parameter {name}")
            if ema is not None and not torch.equal(ema, module.center_mean.detach().cpu()):
                raise SystemExit("autonomous evaluation changed the EMA mean")
            runtime["env"].close()
        _refresh(plan_path, quality_path, output, report_path, matched_baseline)
        print(f"reported {task}", flush=True)
    _refresh(plan_path, quality_path, output, report_path, matched_baseline)
    print("AUTONOMOUS_COMPARISON_DONE", flush=True)
    return 0


def _pending_jobs(output: Path, record: dict) -> list[dict]:
    jobs = []
    for cell in record["cells"]:
        for source in ("expert", "autonomous"):
            episode_ids = list(cell[f"{source}_episodes"])
            directory = output / record["task"] / source / f"n{cell['size']}" / f"seed{cell['seed']}" / "episode"
            if _done(directory / "episodes.jsonl") != set(record["evaluation_episodes"]):
                jobs.append({**cell, "task": record["task"], "source": source, "match": "episode", "episode_ids": episode_ids})
    # Window jobs are added after episode counts are known on disk or from the banks at run time.
    for cell in record["cells"]:
        for source in ("expert", "autonomous"):
            directory = output / record["task"] / source / f"n{cell['size']}" / f"seed{cell['seed']}" / "window"
            if (directory / "same_as_episode.json").exists():
                continue
            if _done(directory / "episodes.jsonl") == set(record["evaluation_episodes"]):
                continue
            jobs.append(
                {
                    **cell,
                    "task": record["task"],
                    "source": source,
                    "match": "window",
                    "episode_ids": list(cell[f"{source}_episodes"]),
                }
            )
    return jobs


def _run_job(job, record, output, runtime, policy, module, expert_bank, autonomous_bank, rate, mean, std, calibration, manifest) -> None:
    import torch

    source_bank = expert_bank if job["source"] == "expert" else autonomous_bank
    full = subset_bank(source_bank, job["episode_ids"])
    other = "autonomous" if job["source"] == "expert" else "expert"
    other_ids = list(job[f"{other}_episodes"])
    other_count = int(subset_bank(expert_bank if other == "expert" else autonomous_bank, other_ids)["z"].shape[0])
    own_count = int(full["z"].shape[0])
    target = min(own_count, other_count)
    directory = output / job["task"] / job["source"] / f"n{job['size']}" / f"seed{job['seed']}" / job["match"]
    directory.mkdir(parents=True, exist_ok=True)
    if job["match"] == "window" and own_count == target:
        (directory / "same_as_episode.json").write_text(
            json.dumps({"same_as": "episode", "n_windows": own_count, "matched_windows": target}, indent=2) + "\n"
        )
        print(f"alias {job['source']} n{job['size']} seed{job['seed']} {job['task']} windows={own_count}", flush=True)
        return
    bank = full if job["match"] == "episode" else _window_bank(source_bank, job["episode_ids"], target)
    n_windows = int(bank["z"].shape[0])
    if n_windows < 1:
        raise SystemExit(f"{job['task']} {job['source']} n{job['size']} seed{job['seed']} has no windows")
    if job["match"] == "window" and n_windows != target:
        raise SystemExit(f"{job['task']} window match kept {n_windows}, expected {target}")
    arm = retrieval_arm("K3", n_windows)
    if int(arm["prefix"]) != 5 or float(arm["memory_scale"]) != 0.5 or int(arm["replan"]) != 20:
        raise SystemExit(f"K3 arm drifted from prefix 5, weight 0.5, replan 20: {arm}")
    if int(arm["candidate_m"]) > 3:
        raise SystemExit(f"K3 shortlist is {arm['candidate_m']}, expected at most 3")
    (directory / "bank.json").write_text(
        json.dumps(
            {
                "task": job["task"],
                "source": job["source"],
                "match": job["match"],
                "size": int(job["size"]),
                "seed": int(job["seed"]),
                "episode_ids": job["episode_ids"],
                "n_windows": n_windows,
                "matched_windows": target,
                "method": "K3",
            },
            indent=2,
        )
        + "\n"
    )
    policy.config.n_action_steps = int(arm["replan"])
    summary_path = directory / "episodes.jsonl"
    for episode_id in record["evaluation_episodes"]:
        if episode_id in _done(summary_path):
            continue
        episode_record = manifest["episodes"][episode_id]
        seed = int(episode_record["seed"])
        steerer = _make_steerer(
            arm,
            runtime,
            bank,
            module,
            job["task"],
            sorted(set(bank["task_id"])),
            rate,
            mean,
            std,
            calibration,
            0,
        )
        steerer.install()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        try:
            episode = _rollout(
                runtime,
                seed,
                seed,
                None,
                expected_fingerprint=str(episode_record["config_fingerprint"]),
                fingerprint_version=int(
                    episode_record.get("fingerprint_version")
                    or manifest.get("fingerprint_version")
                    or fingerprint_version_for(job["task"])
                ),
                task=job["task"],
            )
        finally:
            steerer.uninstall()
        append_jsonl(
            summary_path,
            {
                "episode_id": episode_id,
                "task": job["task"],
                "success": bool(episode["success"]),
                "n_steps": int(episode["n_steps"]),
                "wall_seconds": float(episode["wall_seconds"]),
                "source": job["source"],
                "match": job["match"],
                "size": int(job["size"]),
                "acquisition_seed": int(job["seed"]),
                "memory_episodes": job["episode_ids"],
                "n_memory_windows": n_windows,
                "method": "K3",
            },
        )
        print(
            f"K3 {job['source']} {job['match']} n{job['size']} seed{job['seed']} {job['task']} "
            f"{episode_id} success={bool(episode['success'])} steps={int(episode['n_steps'])}",
            flush=True,
        )


if __name__ == "__main__":
    raise SystemExit(main())
