#!/usr/bin/env python3
"""One-memory vs all-other-memory on the holdout10 EMA compressor.

Run only after ``ema_compressor_holdout10`` finishes and the holdout gain is
consistent. Three arms, same 10 seed-42 holdout tasks, frozen SmolVLA:

  1. top-1 cosine, all other memory (condition C: shared 50-ep bank minus target)
  2. top-1 cosine, target-task one-memory (condition T, size 1, seed 0)
  3. top-3 intention rerank, all other memory (same C bank)

Replan 20 for every arm, matching the few-shot / original_ema convention.
Top-1 arms use the historical full-chunk weight-1 cosine-scaled exponent.
The intention arm matches ``eval_ema_intention_m50``: cosine top 3, five-step
direction, steer 25, weight 1. Do not pass --path-invariant-scale.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.adaptive_steering import gamma_schedule, steering_exponent  # noqa: E402
from robot_memory.continual import (  # noqa: E402
    REPLAN_INTERVAL,
    assert_episode_roles_disjoint,
    condition_episodes,
    materialize_condition,
)
from robot_memory.general_benchmark import append_unique_jsonl, read_jsonl  # noqa: E402
from robot_memory.manifest import file_sha256, load_manifest  # noqa: E402
from robot_memory.memory_bank import load_bank, reembed_bank, save_bank  # noqa: E402
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.policy_runtime import action_norm_signature, load_runtime  # noqa: E402
from robot_memory.shared_memory import SHARED_EPISODES_PER_TASK, shared_bank_path  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS, tier_of  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from eval_ema_intention_m50 import (  # noqa: E402
    CANDIDATES,
    CHUNK,
    DIRECTION_STATS,
    HORIZON,
    MEMORY_SCALE,
    STEER_STEPS,
    _make_steerer as _make_intention_steerer,
    _plans,
)
from eval_kv_steering import _load_encoder, _rollout  # noqa: E402
from eval_low_success_memory import _mean  # noqa: E402
from eval_schedule_grid import _complete  # noqa: E402
from run_compressor_task_holdout import choose_holdout  # noqa: E402
from run_ema_compressor_task_holdout import CHECKPOINT_NAME, holdout_root  # noqa: E402

PROTOCOL = "ema-holdout10-one-memory"
EPISODES = 100
ACQUISITION_SEED = 0
ARMS = (
    ("top1_all_other", "C", 0, "top1"),
    ("top1_target_one", "T", 1, "top1"),
    ("k3_all_other", "C", 0, "intention_k3"),
    ("k3_target_one", "T", 1, "intention_k3"),
)


def _held_out() -> list[str]:
    selection = json.loads((holdout_root() / "selection.json").read_text())
    held_out = list(selection["held_out"])
    if held_out != choose_holdout():
        raise SystemExit(f"holdout selection {held_out} does not match seed-42")
    return held_out


def _build_shared_bank(checkpoint_path: Path, device: str) -> Path:
    import torch

    from robot_memory.compressors import build_compressor, mlp_hidden_layers_from_checkpoint
    from robot_memory.features import load_episode_arrays
    from robot_memory.kv_cache import freeze_module
    from robot_memory.memory_bank import assert_same_memory_contents
    from robot_memory.tasks import episode_task

    out_path = holdout_root() / "banks" / "shared_m50.npz"
    if out_path.exists():
        print(f"reuse {out_path}", flush=True)
        return out_path
    reference_path = shared_bank_path()
    if not reference_path.exists():
        raise SystemExit(f"missing published shared bank {reference_path}")
    reference = load_bank(reference_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not checkpoint.get("ema_centered") or not checkpoint.get("ema_mean"):
        raise SystemExit(f"{checkpoint_path} is not an EMA-centered checkpoint")
    module = build_compressor(
        checkpoint["encoder"],
        n_layers=checkpoint["n_layers"],
        layer_dim=checkpoint["layer_dim"],
        embedding_dim=checkpoint["embedding_dim"],
        mlp_hidden_layers=mlp_hidden_layers_from_checkpoint(checkpoint),
    )
    module.load_state_dict(checkpoint["state_dict"])
    freeze_module(module)
    module.to(device)
    unique = list(dict.fromkeys(reference["episode_id"]))
    expected = SHARED_EPISODES_PER_TASK * len(EVAL_TASKS)
    if len(unique) != expected:
        raise SystemExit(f"shared bank has {len(unique)} episodes, expected {expected}")
    episode_task_id = {}
    for episode_id, task_id in zip(reference["episode_id"], reference["task_id"], strict=True):
        episode_task_id[str(episode_id)] = str(task_id)
    manifests = {task: load_manifest(dataset_dir_for(task) / "manifest.json") for task in EVAL_TASKS}
    episodes = {}
    for episode_id in unique:
        task = episode_task_id[episode_id]
        episode = load_episode_arrays(dataset_dir_for(task), episode_id, "features_last_h")
        episode["task"] = episode_task(manifests[task], episode_id)
        episodes[episode_id] = episode
    arrays = reembed_bank(module, checkpoint["encoder"], reference, episodes, device=device)
    arrays["task_id"] = list(reference["task_id"])
    assert_same_memory_contents(reference, arrays)
    digest = file_sha256(checkpoint_path)
    save_bank(
        out_path,
        arrays,
        {
            "name": "shared_m50_ema_holdout10",
            "episodes_per_task": SHARED_EPISODES_PER_TASK,
            "source_tasks": len(EVAL_TASKS),
            "reference_bank": str(reference_path),
            "compressor_sha256": digest,
            "encoder": checkpoint["encoder"],
            "task_filter": False,
            "ema_centered": True,
            "ema_momentum": checkpoint.get("ema_momentum"),
            "ema_mean": checkpoint.get("ema_mean"),
            "nested_prefix": True,
            "chunk_size": 50,
        },
        manifests_by_task=manifests,
    )
    print(f"wrote {out_path}: {len(unique)} episodes, {len(arrays['episode_id'])} windows", flush=True)
    return out_path


def _memory_bank(shared: dict, task: str, condition: str, size: int, evaluation_ids: list[str]) -> tuple[dict, list[str]]:
    episode_ids = condition_episodes(
        shared,
        condition=condition,
        target_task=task,
        size=size,
        seed=ACQUISITION_SEED,
    )
    assert_episode_roles_disjoint(episode_ids, evaluation_ids)
    sliced = materialize_condition(shared, episode_ids)
    if condition == "C":
        if task in set(sliced.get("task_id") or []):
            raise SystemExit(f"{task} leaked into all-other memory")
        if len(set(episode_ids)) != SHARED_EPISODES_PER_TASK * (len(EVAL_TASKS) - 1):
            raise SystemExit(f"{task} C bank has {len(set(episode_ids))} episodes")
    elif condition == "T":
        if set(sliced.get("task_id") or []) != {task} or len(set(episode_ids)) != int(size):
            raise SystemExit(f"{task} T bank is {sorted(set(sliced.get('task_id') or []))} n={len(set(episode_ids))}")
    return sliced, episode_ids


def _make_top1_steerer(runtime, bank, module, rate: float):
    import torch

    from robot_memory.retrieved_steering import CosineRetriever, RetrievedActionSteerer

    mean_std = action_norm_signature(runtime["normalizer"])
    mean = torch.tensor(mean_std["mean"][:4], dtype=torch.float32)
    std = torch.tensor(mean_std["std"][:4], dtype=torch.float32)
    retriever = CosineRetriever(
        bank["z"],
        bank["action_chunk"],
        episode_ids=list(bank["episode_id"]),
        task_ids=list(bank.get("task_id") or []),
        timesteps=[int(value) for value in bank["timestep"].tolist()],
        allowed_tasks=None,
        center_mean=module.center_mean,
        top_k=1,
        mode="top1",
    )
    return RetrievedActionSteerer(
        runtime["policy"],
        module,
        "last_h",
        retriever,
        beta=1.0,
        schedule=gamma_schedule(rate),
        schedule_from_cosine=lambda cosine, success_rate=rate: steering_exponent(success_rate, cosine),
        representation=getattr(module, "feature_representation", "vlm_prefix_output"),
        memory_scale=1.0,
        action_mean=mean,
        action_std=std,
    )


def _rate(rows: list[dict]) -> dict:
    n = len(rows)
    successes = sum(bool(row["success"]) for row in rows)
    return {"n_success": successes, "n_episodes": n, "success_rate": successes / n if n else None}


def write_report(output: Path, held_out: list[str]) -> Path:
    lines = [
        "# Holdout EMA one-memory vs all-other-memory",
        "",
        "Same 10 seed-42 holdout tasks. Compressor is the 40-task EMA Last-H from `ema_compressor_holdout10`.",
        "Shared bank: published 50 episodes × 35 evaluation tasks, re-embedded, EMA-centered.",
        "All other memory is condition C (target task dropped). One-memory is condition T, size 1, seed 0.",
        "Replan 20. Top-1 arms are full-chunk weight-1 cosine-scaled exponents. K3 uses five-step direction reranking, steer 25.",
        "",
        "| Task | Tier | Top-1 all other | Top-1 one-memory | K3 all other | K3 one-memory | T − C | K3T − T |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    summary_rows = []
    for task in held_out:
        cells = {}
        for name, _condition, _size, _kind in ARMS:
            path = output / name / f"{task}.jsonl"
            rows = read_jsonl(path) if path.exists() else []
            cells[name] = _rate(rows)
        summary_rows.append({"task": task, "tier": tier_of(task), **cells})
        def _cell(name: str) -> str:
            item = cells[name]
            if not item["n_episodes"]:
                return "—"
            return f"{item['n_success']}/{item['n_episodes']}"

        t_minus_c = ""
        k3t_minus_t = ""
        if cells["top1_all_other"]["n_episodes"] and cells["top1_target_one"]["n_episodes"]:
            t_minus_c = f"{cells['top1_target_one']['success_rate'] - cells['top1_all_other']['success_rate']:+.2f}"
        if cells["k3_target_one"]["n_episodes"] and cells["top1_target_one"]["n_episodes"]:
            k3t_minus_t = f"{cells['k3_target_one']['success_rate'] - cells['top1_target_one']['success_rate']:+.2f}"
        lines.append(
            f"| `{task}` | {tier_of(task)} | {_cell('top1_all_other')} | {_cell('top1_target_one')} | {_cell('k3_all_other')} | {_cell('k3_target_one')} | {t_minus_c} | {k3t_minus_t} |"
        )
    complete = all(
        row[name]["n_episodes"] == EPISODES for row in summary_rows for name, *_rest in ARMS
    )
    if complete:
        macros = {
            name: sum(row[name]["success_rate"] for row in summary_rows) / len(summary_rows)
            for name, *_rest in ARMS
        }
        lines.append("")
        lines.append(
            f"Macro top-1 all other (C): {macros['top1_all_other']:.3f}. "
            f"Top-1 one-memory (T): {macros['top1_target_one']:.3f}. "
            f"K3 all other (C): {macros['k3_all_other']:.3f}. "
            f"K3 one-memory (T): {macros['k3_target_one']:.3f}."
        )
        lines.append(
            f"One target-task memory beats all-other top-1 by "
            f"{macros['top1_target_one'] - macros['top1_all_other']:+.3f}. "
            f"K3 one-memory vs top-1 one-memory: "
            f"{macros['k3_target_one'] - macros['top1_target_one']:+.3f}."
        )
        winner = max(("top1_target_one", "k3_target_one"), key=lambda name: macros[name])
        lines.append(f"Best one-memory method: `{winner}` at {macros[winner]:.3f}.")
        lines.append("")
    report = reports_dir() / "general_task_benchmark" / "ema_holdout10_one_memory.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n")
    (output / "summary.json").write_text(
        json.dumps({"protocol": PROTOCOL, "complete": complete, "tasks": summary_rows}, indent=2) + "\n"
    )
    print(report.read_text(), flush=True)
    return report


def main() -> int:
    from eval_cross_task_smoothness import _silence_rollout_progress

    _silence_rollout_progress()
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    apply_default_env()
    output = holdout_root() / "one_memory"
    output.mkdir(parents=True, exist_ok=True)
    held_out = _held_out()
    if args.report_only:
        write_report(output, held_out)
        return 0

    import yaml

    from robot_memory.retrieved_steering import RetrievedActionSteerer

    checkpoint = holdout_root() / "compressor" / "checkpoints" / f"{CHECKPOINT_NAME}.pt"
    if not checkpoint.exists():
        raise SystemExit(f"missing holdout EMA checkpoint {checkpoint}")
    bank_path = _build_shared_bank(checkpoint, args.device)
    shared = load_bank(bank_path)
    module = _load_encoder(holdout_root() / "compressor", "last_h", args.device, checkpoint_path=checkpoint)
    if not getattr(module, "ema_centered", False) or getattr(module, "center_mean", None) is None:
        raise SystemExit("holdout EMA checkpoint did not load ema_mean")
    rates = {
        row["task"]: float(row["p_calibration"])
        for row in json.loads((results_dir() / "general_task_benchmark" / "steering_manifest.json").read_text())["tasks"]
    }
    config = yaml.safe_load((ROOT / "configs" / "general_task_benchmark.yaml").read_text())
    (output / "config.json").write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "held_out": held_out,
                "replan": REPLAN_INTERVAL,
                "chunk_size": CHUNK,
                "steer_steps_top1": None,
                "steer_steps_k3": STEER_STEPS,
                "candidates": CANDIDATES,
                "intention_horizon": HORIZON,
                "memory_scale_k3": MEMORY_SCALE,
                "acquisition_seed": ACQUISITION_SEED,
                "episodes_per_task": EPISODES,
                "path_invariant_scale": False,
                "checkpoint": str(checkpoint),
                "shared_bank": str(bank_path),
            },
            indent=2,
        )
        + "\n"
    )
    for task in held_out:
        dataset = dataset_dir_for(task)
        manifest = load_manifest(dataset / "manifest.json")
        online_ids = list(manifest["roles"]["online_eval"])[:EPISODES]
        if len(online_ids) != EPISODES:
            raise SystemExit(f"{task} has {len(online_ids)} online_eval episodes")
        pending = []
        banks = {}
        for name, condition, size, kind in ARMS:
            log_path = output / name / f"{task}.jsonl"
            if _complete(log_path, online_ids) is not None:
                print(f"skip {name} {task}", flush=True)
                continue
            bank, memory_ids = _memory_bank(shared, task, condition, size, online_ids)
            banks[name] = (bank, memory_ids, kind, log_path)
            pending.append(name)
        if not pending:
            continue
        runtime = load_runtime(task, config["policy"], args.device)
        policy = runtime["policy"]
        if int(policy.config.chunk_size) != CHUNK:
            raise SystemExit(f"{task} chunk size is {policy.config.chunk_size}")
        policy.config.n_action_steps = REPLAN_INTERVAL
        policy.reset()
        try:
            for name in pending:
                bank, memory_ids, kind, log_path = banks[name]
                log_path.parent.mkdir(parents=True, exist_ok=True)
                done = {row["episode_id"] for row in (read_jsonl(log_path) if log_path.exists() else [])}
                for episode_id in online_ids:
                    if episode_id in done:
                        continue
                    record = manifest["episodes"][episode_id]
                    seed = int(record["seed"])
                    rate = rates[task]
                    if kind == "intention_k3":
                        steerer = _make_intention_steerer(runtime, bank, module, rate)
                    else:
                        steerer = _make_top1_steerer(runtime, bank, module, rate)
                    if not isinstance(steerer, RetrievedActionSteerer):
                        raise SystemExit(f"{name} did not build a retrieved steerer")
                    steerer.install()
                    try:
                        episode = _rollout(
                            runtime,
                            seed,
                            seed,
                            None,
                            expected_fingerprint=str(record["config_fingerprint"]),
                            fingerprint_version=int(record.get("fingerprint_version") or manifest.get("fingerprint_version") or 1),
                            task=task,
                        )
                        plans = _plans(steerer) if kind == "intention_k3" else []
                    finally:
                        steerer.uninstall()
                    stored = {
                        "protocol": PROTOCOL,
                        "arm": name,
                        "task": task,
                        "episode_id": episode_id,
                        "seed": seed,
                        "success": bool(episode["success"]),
                        "n_steps": int(episode["n_steps"]),
                        "n_memory_episodes": len(dict.fromkeys(memory_ids)),
                        "n_memory_windows": len(bank["episode_id"]),
                        "memory_tasks": sorted(set(bank.get("task_id") or [])),
                        "n_steered_chunks": steerer.n_chunks,
                        "mean_selected_cosine": _mean(
                            [float(row["selected_cosine"]) for row in plans if row.get("selected_cosine") is not None]
                        ),
                    }
                    append_unique_jsonl(log_path, stored, "episode_id")
                    print(
                        f"{name} {task} {episode_id}: success={stored['success']} steps={stored['n_steps']}",
                        flush=True,
                    )
                finished = _complete(log_path, online_ids)
                if finished is None:
                    raise SystemExit(f"{log_path} is still incomplete")
                print(f"{name} {task}: {sum(bool(row['success']) for row in finished)}/{len(finished)}", flush=True)
        finally:
            runtime["env"].close()
        write_report(output, held_out)
    write_report(output, held_out)
    print("EMA_HOLDOUT10_ONE_MEMORY_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
