#!/usr/bin/env python3
"""PCA-8 E50 reduced-step Experiment H on the ten holdout tasks.

Unsteered SmolVLA and PCA-8 intention, flow budgets 10/8/6/4. The published
ten-step protocol is unchanged except the Euler step count. The Last-H
shared-M50 pilot under results/diffusion_steps/pilot is not read or written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.pca8_defaults import load_pca8_defaults, require_pca8_fit  # noqa: E402

STARTING_COMMIT = "006d21550b5d9f4925bacd3c1ef718cd2940fe4b"
PROTOCOL = "pca8-e50-reduced-step"
ARMS = ("base", "pca8")
BUDGETS = (10, 8, 6, 4)
SMOKE_TASKS = ("push-wall-v3", "reach-v3")
SMOKE_BUDGETS = (10, 4)
SMOKE_EPISODES = 3
EXECUTE = 20
CHUNK = 50
WARMUP_REPLANS = 3

def output_root() -> Path:
    return results_dir() / "diffusion_steps" / "pca8_e50_holdout10"


def execution_order(tasks: list[str], budgets: tuple[int, ...], arms: tuple[str, ...] = ARMS) -> list[tuple[str, int, str]]:
    """Rotate budgets and arms by task so neither arm is always first."""
    conditions = [(budget, arm) for budget in budgets for arm in arms]
    order = []
    for index, task in enumerate(tasks):
        start = index % len(conditions)
        rotated = conditions[start:] + conditions[:start]
        order.extend((task, budget, arm) for budget, arm in rotated)
    return order


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def lerobot_commit() -> str:
    return subprocess.check_output(
        ["git", "-C", str(ROOT / "third_party" / "lerobot"), "rev-parse", "HEAD"], text=True
    ).strip()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(row) + "\n")
        handle.flush()


def result_path(root: Path, task: str, steps: int, arm: str) -> Path:
    return root / f"flow{steps}" / arm / f"{task}.jsonl"


def build_plan(
    *,
    stage: str,
    tasks: list[str],
    budgets: tuple[int, ...],
    episodes: dict[str, list[dict]],
    calibration: dict[str, float],
    banks: dict[str, dict],
    assets: dict[str, str],
) -> dict:
    order = execution_order(tasks, budgets)
    limit = len(next(iter(episodes.values())))
    if any(len(rows) != limit for rows in episodes.values()):
        raise SystemExit("every task must plan the same number of episodes")
    return {
        "schema": 1,
        "protocol": PROTOCOL,
        "starting_commit": STARTING_COMMIT,
        "stage": stage,
        "tasks": list(tasks),
        "budgets": list(budgets),
        "arms": list(ARMS),
        "episodes_per_task": limit,
        "planned_episodes": len(order) * limit,
        "execution_order": [list(item) for item in order],
        "episodes": episodes,
        "calibration": {task: f"{calibration[task]:.8f}" for task in tasks},
        "banks": banks,
        "assets": assets,
        "controller": {
            "chunk": CHUNK,
            "execute": EXECUTE,
            "steer_steps": 25,
            "memory_weight": 1.0,
            "retrieval": "intention_k3",
            "exponent": "clip(r_q / cosine, 0.05, 4.0)",
            "late_cutoff": False,
            "noise": "gaussian_at_t1",
            "grid": "1, 1-1/S, ..., 1/S",
            "encoder": "pca8",
            "memory": "nested same-task E50 seed 0",
        },
    }


def _load_episode_plan(tasks: list[str], limit: int) -> tuple[dict, dict]:
    from robot_memory.manifest import load_manifest
    from robot_memory.tasks import dataset_dir_for

    manifest_path = results_dir() / "general_task_benchmark" / "steering_manifest.json"
    rates = {
        row["task"]: float(row["p_calibration"])
        for row in json.loads(manifest_path.read_text())["tasks"]
    }
    episodes = {}
    for task in tasks:
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        chosen = list(manifest["roles"]["online_eval"])[:limit]
        if len(chosen) != limit or len(set(chosen)) != limit:
            raise SystemExit(f"{task} does not have {limit} unique online_eval ids")
        episodes[task] = []
        for episode_id in chosen:
            record = manifest["episodes"][episode_id]
            episodes[task].append(
                {
                    "episode_id": episode_id,
                    "seed": int(record["seed"]),
                    "config_fingerprint": str(record["config_fingerprint"]),
                    "fingerprint_version": int(
                        record.get("fingerprint_version") or manifest.get("fingerprint_version") or 1
                    ),
                }
            )
        if task not in rates:
            raise SystemExit(f"steering_manifest.json has no calibration for {task}")
    return episodes, rates


def _validate_bank(task: str, bank: dict, eval_rows: list[dict]) -> dict:
    import torch

    ids = list(bank["episode_id"])
    unique = list(dict.fromkeys(ids))
    if len(unique) != 50:
        raise SystemExit(f"{task} PCA-8 bank has {len(unique)} unique episodes, expected 50")
    if int(bank["z"].shape[-1]) != 8:
        raise SystemExit(f"{task} PCA-8 keys are {tuple(bank['z'].shape)}, expected 8-D")
    if not torch.isfinite(bank["z"]).all() or not torch.isfinite(bank["action_chunk"]).all():
        raise SystemExit(f"{task} PCA-8 bank has non-finite values")
    eval_ids = {row["episode_id"] for row in eval_rows}
    if set(unique) & eval_ids:
        raise SystemExit(f"{task} memory episodes overlap online_eval")
    from robot_memory.manifest import load_manifest
    from robot_memory.tasks import dataset_dir_for

    manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
    memory_prints = {str(manifest["episodes"][episode_id]["config_fingerprint"]) for episode_id in unique}
    eval_prints = {row["config_fingerprint"] for row in eval_rows}
    if memory_prints & eval_prints:
        raise SystemExit(f"{task} memory fingerprints overlap eval fingerprints")
    path = (
        ROOT
        / "results"
        / "general_task_benchmark"
        / "holdout10_representation_ablation"
        / "banks"
        / "pca8"
        / f"{task}_e50.npz"
    )
    return {
        "path": str(path.relative_to(ROOT)),
        "sha256": file_sha256(path),
        "n_windows": len(ids),
        "n_episodes": len(unique),
        "key_dim": 8,
    }


def prepare(stage: str) -> tuple[Path, dict]:
    from eval_ema_holdout10_one_memory import ACQUISITION_SEED
    from eval_holdout10_representation_ablation import (
        SIZES,
        _held_out,
        _hidden_pool,
        _key_transform,
        _projected_bank,
    )
    from robot_memory.continual import nested_memory_episodes
    from robot_memory.manifest import load_manifest
    from robot_memory.memory_bank import load_bank
    from robot_memory.tasks import dataset_dir_for
    from run_ema_compressor_task_holdout import holdout_root

    defaults = load_pca8_defaults()
    if int(defaults["flow_steps"]) != 10 or int(defaults["replan"]) != EXECUTE:
        raise SystemExit("pca8_default.yaml no longer matches the published ten-step protocol")
    if defaults["retrieval"] != "intention_k3" or defaults["encoder"] != "pca8":
        raise SystemExit("pca8_default.yaml is not intention_k3 PCA-8")
    require_pca8_fit(defaults)
    held = _held_out()
    if stage == "smoke":
        tasks = list(SMOKE_TASKS)
        budgets = SMOKE_BUDGETS
        limit = SMOKE_EPISODES
        if any(task not in held for task in tasks):
            raise SystemExit("smoke tasks are not in the holdout roster")
    else:
        tasks = list(held)
        budgets = BUDGETS
        limit = 100
    episodes, rates = _load_episode_plan(tasks, limit)
    transform = _key_transform("pca8", 0)
    banks = {}
    for task in tasks:
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        pool_path = results_dir() / "general_task_benchmark" / "banks" / task / "m300.npz"
        if not pool_path.exists():
            pool_path = holdout_root() / "banks" / task / "m300.npz"
        pool = load_bank(pool_path)
        unique = list(dict.fromkeys(pool["episode_id"]))
        nested = nested_memory_episodes(unique, SIZES, ACQUISITION_SEED)
        if 50 not in nested or ACQUISITION_SEED != 0:
            raise SystemExit("PCA-8 E50 banks are the representation-ablation nested seed-0 draw")
        hidden = _hidden_pool(task, pool, nested[50], manifest)
        bank = _projected_bank(task, "pca8", hidden, nested[50], transform, manifest)
        banks[task] = _validate_bank(task, bank, episodes[task])
    import yaml

    benchmark = yaml.safe_load((ROOT / "configs" / "general_task_benchmark.yaml").read_text())
    pca_path = ROOT / str(defaults["pca_path"])
    assets = {
        "policy": str(benchmark["policy"]),
        "pca8.npz": file_sha256(pca_path),
        "pca8_default.yaml": file_sha256(ROOT / "configs" / "pca8_default.yaml"),
        "steering_manifest.json": file_sha256(
            results_dir() / "general_task_benchmark" / "steering_manifest.json"
        ),
        "lerobot": lerobot_commit(),
        "flow_probe.py": file_sha256(ROOT / "src" / "robot_memory" / "flow_probe.py"),
        "eval_pca8_reduced_steps.py": file_sha256(Path(__file__).resolve()),
    }
    plan = build_plan(
        stage=stage,
        tasks=tasks,
        budgets=budgets,
        episodes=episodes,
        calibration=rates,
        banks=banks,
        assets=assets,
    )
    return output_root() / ("smoke" if stage == "smoke" else "sweep"), plan


def _publish_plan(root: Path, plan: dict, resume: bool) -> None:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "plan.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved != plan:
            raise SystemExit(f"{path} does not match this protocol; refusing to resume into a different plan")
        if not resume:
            raise SystemExit(f"{path} exists; pass --resume")
        return
    path.write_text(json.dumps(plan, indent=2) + "\n")


def _slim_plan(plan: dict, warmup: bool) -> dict:
    kept = {
        "inference_seconds": plan.get("inference_seconds"),
        "denoise_seconds": plan.get("denoise_seconds"),
        "retrieval_seconds": plan.get("retrieval_seconds", 0.0),
        "denoiser_calls": plan.get("denoiser_calls"),
        "noise_draws": plan.get("noise_draws"),
        "prefix_calls": plan.get("prefix_calls"),
        "backbone_calls": plan.get("backbone_calls"),
        "warmup": warmup,
    }
    if "noise_sha256" in plan:
        kept["noise_sha256"] = plan["noise_sha256"]
    if "times" in plan:
        kept["times"] = plan["times"]
    return kept


def _memory_fields(diagnostics: dict | None) -> dict:
    if not diagnostics:
        return {"fallback": True, "selected_cosine": None, "selected_rank": None}
    kept = diagnostics.get("intent_kept", True)
    return {
        "fallback": kept is False,
        "selected_cosine": diagnostics.get("selected_cosine", diagnostics.get("top1_cosine")),
        "selected_rank": diagnostics.get("selected_prefix_rank"),
        "gamma_exponent": diagnostics.get("gamma_exponent"),
    }


def _run_episode(runtime, row: dict, steps: int, arm: str, steerer, audit: bool, task: str) -> dict:
    from lerobot.scripts.lerobot_eval import rollout as lerobot_rollout

    from eval_cross_task_smoothness import _silence_rollout_progress
    from eval_kv_steering import _rollout
    from robot_memory.flow_probe import FlowProbe

    _silence_rollout_progress()
    policy = runtime["policy"]
    policy.config.num_steps = int(steps)
    policy.model.config.num_steps = int(steps)
    policy.config.n_action_steps = EXECUTE
    if int(policy.model.config.num_steps) != steps or int(policy.config.n_action_steps) != EXECUTE:
        raise RuntimeError(f"flow budget did not stick: steps={policy.model.config.num_steps}")
    if policy.model._rtc_enabled():
        raise RuntimeError("real-time chunking is outside this protocol")
    if int(policy.config.chunk_size) != CHUNK:
        raise RuntimeError(f"chunk size is {policy.config.chunk_size}")
    timer = (lambda: float(getattr(steerer, "_retrieval_s", 0.0))) if steerer is not None else None
    probe = FlowProbe(runtime, steps, audit=audit, retrieval_timer=timer)
    if steerer is not None:
        steerer.retrieval_log.clear()
    with probe.observe(lerobot_rollout):
        outcome = _rollout(
            runtime,
            int(row["seed"]),
            int(row["seed"]),
            None,
            expected_fingerprint=row["config_fingerprint"],
            fingerprint_version=int(row["fingerprint_version"]),
            task=task,
        )
    logs = list(steerer.retrieval_log) if steerer is not None else []
    if steerer is not None and len(logs) != len(probe.plans):
        raise RuntimeError(
            f"retrieval log {len(logs)} does not match {len(probe.plans)} replans"
        )
    flow_plans = []
    for index, plan in enumerate(probe.plans):
        item = _slim_plan(plan, False)
        if steerer is not None:
            item.update(_memory_fields(logs[index]))
        else:
            item.update({"fallback": False, "selected_cosine": None, "selected_rank": None})
        flow_plans.append(item)
    n_steps = int(outcome["n_steps"])
    n_replans = len(flow_plans)
    if n_replans < 1 or n_steps < 1:
        raise RuntimeError("rollout produced no environment steps")
    if n_steps > n_replans * EXECUTE or n_steps <= (n_replans - 1) * EXECUTE:
        raise RuntimeError(f"executed {n_steps} steps across {n_replans} replans of {EXECUTE}")
    return {
        "episode_id": row["episode_id"],
        "seed": int(row["seed"]),
        "noise_seed": int(row["seed"]),
        "config_fingerprint": row["config_fingerprint"],
        "success": bool(outcome["success"]),
        "n_steps": n_steps,
        "n_replans": n_replans,
        "wall_seconds": float(outcome["wall_seconds"]),
        "flow_plans": flow_plans,
    }


def _freeze_runtime(root: Path, runtime: dict, policy_id: str) -> None:
    torch = runtime["torch"]
    payload = {
        "device": runtime["device"],
        "gpu": torch.cuda.get_device_name(0) if str(runtime["device"]).startswith("cuda") else "cpu",
        "policy_id": policy_id,
    }
    path = root / "runtime.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved != payload:
            raise SystemExit(f"{path} records {saved}, this process is {payload}")
        return
    path.write_text(json.dumps(payload, indent=2) + "\n")


def run_stage(root: Path, plan: dict, device: str) -> None:
    import yaml

    from eval_holdout10_representation_ablation import _key_transform, _make_projected_steerer
    from robot_memory.memory_bank import load_bank
    from robot_memory.policy_runtime import load_runtime

    config = yaml.safe_load((ROOT / "configs" / "general_task_benchmark.yaml").read_text())
    audit = plan["stage"] == "smoke"
    rates = {task: float(plan["calibration"][task]) for task in plan["tasks"]}
    transform = _key_transform("pca8", 0)
    by_task_episodes = {
        task: {row["episode_id"]: row for row in rows} for task, rows in plan["episodes"].items()
    }
    current_task = None
    runtime = None
    try:
        for task, steps, arm in plan["execution_order"]:
            if task != current_task:
                if runtime is not None:
                    runtime["env"].close()
                runtime = load_runtime(task, config["policy"], device)
                _freeze_runtime(root, runtime, config["policy"])
                current_task = task
            path = result_path(root, task, steps, arm)
            done = {row["episode_id"] for row in read_jsonl(path)}
            pending = [row for row in plan["episodes"][task] if row["episode_id"] not in done]
            if not pending:
                print(f"skip {task} flow{steps} {arm}", flush=True)
                continue
            steerer = None
            if arm == "pca8":
                bank = load_bank(ROOT / plan["banks"][task]["path"])
                steerer = _make_projected_steerer(
                    runtime, bank, rates[task], transform, exponent="adaptive"
                )
                steerer.install()
            warmup_left = WARMUP_REPLANS
            print(f"run {task} flow{steps} {arm} pending={len(pending)}", flush=True)
            try:
                for row in pending:
                    if row["episode_id"] not in by_task_episodes[task]:
                        raise SystemExit(f"unexpected episode {row['episode_id']}")
                    try:
                        stored = _run_episode(runtime, row, int(steps), arm, steerer, audit, task)
                    except KeyboardInterrupt:
                        raise
                    except BaseException as exc:
                        append_jsonl(
                            path.with_suffix(".failures.jsonl"),
                            {
                                "task": task,
                                "episode_id": row["episode_id"],
                                "arm": arm,
                                "flow_steps": int(steps),
                                "error": f"{type(exc).__name__}: {exc}",
                                "traceback": traceback.format_exc(),
                            },
                        )
                        raise
                    for item in stored["flow_plans"]:
                        if warmup_left > 0:
                            item["warmup"] = True
                            warmup_left -= 1
                    stored.update(
                        {
                            "task": task,
                            "arm": arm,
                            "flow_steps": int(steps),
                            "protocol": PROTOCOL,
                            "calibration": plan["calibration"][task],
                            "bank_sha256": plan["banks"][task]["sha256"],
                            "n_memory_windows": plan["banks"][task]["n_windows"],
                        }
                    )
                    append_jsonl(path, stored)
                    print(
                        f"{task} flow{steps} {arm} {row['episode_id']}: success={stored['success']} "
                        f"steps={stored['n_steps']} replans={stored['n_replans']}",
                        flush=True,
                    )
            finally:
                if steerer is not None:
                    steerer.uninstall()
    finally:
        if runtime is not None:
            runtime["env"].close()


def check_smoke(root: Path, plan: dict) -> None:
    grouped: dict[tuple[str, str, int], set[str]] = {}
    fingerprints = {}
    for task, steps, arm in plan["execution_order"]:
        rows = read_jsonl(result_path(root, task, steps, arm))
        expected = [row["episode_id"] for row in plan["episodes"][task]]
        if [row["episode_id"] for row in rows] != expected:
            raise SystemExit(f"smoke log for {task} flow{steps} {arm} is incomplete or reordered")
        for row in rows:
            manifest_fp = next(
                item["config_fingerprint"]
                for item in plan["episodes"][task]
                if item["episode_id"] == row["episode_id"]
            )
            if row["config_fingerprint"] != manifest_fp:
                raise SystemExit(f"{task} {row['episode_id']} fingerprint drifted")
            fingerprints.setdefault((task, row["episode_id"]), set()).add(row["config_fingerprint"])
            for index, flow in enumerate(row["flow_plans"]):
                if flow["denoiser_calls"] != steps or flow["noise_draws"] != 1:
                    raise SystemExit(f"{task} {arm} flow{steps} broke the flow budget")
                if "times" in flow:
                    expected_grid = [1 - i / steps for i in range(steps)]
                    if any(abs(a - b) > 1e-6 for a, b in zip(flow["times"], expected_grid)):
                        raise SystemExit(f"{task} {arm} flow{steps} time grid drifted")
                if "noise_sha256" not in flow:
                    raise SystemExit("smoke audit did not record the noise hash")
                grouped.setdefault((task, row["episode_id"], index), set()).add(flow["noise_sha256"])
            if arm == "pca8":
                for flow in row["flow_plans"]:
                    if "fallback" not in flow:
                        raise SystemExit("memory arm did not record fallback")
    for key, hashes in grouped.items():
        if len(hashes) != 1:
            raise SystemExit(f"noise hash mismatch at {key}: {hashes}")
    for key, prints in fingerprints.items():
        if len(prints) != 1:
            raise SystemExit(f"fingerprint mismatch at {key}")
    print(f"PCA8_REDUCED_STEP_SMOKE_OK rollouts={plan['planned_episodes']}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "sweep"), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    apply_default_env()
    if not args.report_only and str(args.device).startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            raise SystemExit("CUDA was requested and torch.cuda.is_available() is false")
        if torch.cuda.device_count() != 1:
            raise SystemExit(f"this experiment uses one GPU, found {torch.cuda.device_count()}")
        print(f"gpu {torch.cuda.get_device_name(0)}", flush=True)
    root, plan = prepare(args.stage)
    if args.report_only:
        from report_pca8_reduced_steps import write_report

        write_report(root)
        return 0
    _publish_plan(root, plan, args.resume)
    if plan["planned_episodes"] == 24 and args.stage != "smoke":
        raise SystemExit("refusing to treat the smoke plan as the sweep")
    if args.stage == "sweep" and plan["planned_episodes"] != 8000:
        raise SystemExit(f"sweep plans {plan['planned_episodes']} rollouts, expected 8000")
    run_stage(root, plan, args.device)
    if args.stage == "smoke":
        check_smoke(root, plan)
    else:
        from report_pca8_reduced_steps import write_report

        write_report(root)
        print("PCA8_REDUCED_STEP_SWEEP_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
