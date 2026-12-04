#!/usr/bin/env python3
"""E50 replan-20: EMA compressor vs raw last-H (no compressor).

Same 10 seed-42 holdout tasks, same nested expert-50 episode ids (seed 0)
as ``eval_ema_holdout10_memory_sizes``. Default retrieval is intention_k3
(cosine top-3, five-step direction, steer 25, weight 1.0, exponent
``clip(r / selected_cosine, 0.05, 4)``). The compressor arm is reused from
the size sweep. This run replaces the 64-D EMA embedding with L2-normalized
pooled last-H. Frozen SmolVLA. Do not pass --path-invariant-scale.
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
    materialize_condition,
    nested_memory_episodes,
)
from robot_memory.features import load_episode_arrays  # noqa: E402
from robot_memory.general_benchmark import append_unique_jsonl, read_jsonl  # noqa: E402
from robot_memory.intent_steering import IntentionReranker  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.memory_bank import load_bank, raw_hidden_bank, save_bank  # noqa: E402
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.policy_runtime import action_norm_signature, load_runtime  # noqa: E402
from robot_memory.retrieved_steering import CosineRetriever, RetrievedActionSteerer  # noqa: E402
from robot_memory.task_roster import tier_of  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from eval_cross_task_smoothness import _silence_rollout_progress  # noqa: E402
from eval_ema_holdout10_one_memory import ACQUISITION_SEED, EPISODES, _held_out, _mean, _rate  # noqa: E402
from eval_ema_intention_m50 import (  # noqa: E402
    CANDIDATES,
    CHUNK,
    DIRECTION_STATS,
    HORIZON,
    MEMORY_SCALE,
    STEER_STEPS,
    _plans,
)
from eval_kv_steering import _rollout  # noqa: E402
from eval_schedule_grid import _complete  # noqa: E402
from run_ema_compressor_task_holdout import holdout_root  # noqa: E402

PROTOCOL = "ema-holdout10-e50-full-h"
EXPERT_SIZE = 50


def _output() -> Path:
    return holdout_root() / "e50_full_h"


def _e50_compressor_path(task: str) -> Path:
    return holdout_root() / "memory_sizes" / "intention_k3" / "n50" / f"{task}.jsonl"


def _base_a20(task: str) -> dict:
    return _rate(read_jsonl(results_dir() / "general_task_benchmark" / "sync20_mask25" / task / "base_a20.jsonl"))


def _make_full_h_steerer(runtime, bank, rate: float):
    import torch

    policy = runtime["policy"]
    mean_std = action_norm_signature(runtime["normalizer"])
    mean = torch.tensor(mean_std["mean"][:4], dtype=torch.float32)
    std = torch.tensor(mean_std["std"][:4], dtype=torch.float32)
    retriever = CosineRetriever(
        bank["z"],
        bank["action_chunk"],
        episode_ids=list(bank["episode_id"]),
        task_ids=list(bank["task_id"]),
        timesteps=[int(value) for value in bank["timestep"].tolist()],
        allowed_tasks=None,
        center_mean=None,
        top_k=1,
        mode="top1",
    )
    reranker = IntentionReranker(
        retriever,
        signal="direction",
        stats=DIRECTION_STATS,
        mean=mean,
        std=std,
        horizon=HORIZON,
        candidate_m=CANDIDATES,
        blend="top1",
        abstain=False,
    )
    return RetrievedActionSteerer(
        policy,
        None,
        "full_h",
        reranker,
        beta=1.0,
        schedule=gamma_schedule(rate),
        schedule_from_cosine=lambda cosine, success_rate=rate: steering_exponent(success_rate, cosine),
        steer_steps=STEER_STEPS,
        record_plans=True,
        memory_scale=MEMORY_SCALE,
        action_mean=mean,
        action_std=std,
    )


def _expert_ids(pool: dict) -> list[str]:
    unique = list(dict.fromkeys(pool["episode_id"]))
    if len(unique) < EXPERT_SIZE:
        raise SystemExit(f"m300 bank has {len(unique)} episodes, need {EXPERT_SIZE}")
    ids = nested_memory_episodes(unique, [EXPERT_SIZE], ACQUISITION_SEED)[EXPERT_SIZE]
    if len(ids) != EXPERT_SIZE or len(set(ids)) != EXPERT_SIZE:
        raise SystemExit(f"E50 draw is not {EXPERT_SIZE} unique ids")
    return ids


def _full_h_bank(task: str, pool: dict, expert_ids: list[str], manifest: dict) -> dict:
    import torch

    path = _output() / "banks" / f"{task}_e50.npz"
    if path.exists():
        bank = load_bank(path)
        if set(bank["episode_id"]) != set(expert_ids) or len(set(bank["episode_id"])) != EXPERT_SIZE:
            raise SystemExit(f"{path} episode ids do not match nested E50")
        return bank
    reference = materialize_condition(pool, expert_ids)
    episodes = {}
    dataset = dataset_dir_for(task)
    for episode_id in expert_ids:
        episodes[episode_id] = load_episode_arrays(dataset, episode_id, "features_last_h")
    arrays = raw_hidden_bank(reference, episodes)
    arrays["task_id"] = list(reference["task_id"])
    if not torch.allclose(arrays["action_chunk"], reference["action_chunk"]):
        raise SystemExit(f"{task} full_h bank changed action chunks")
    if set(arrays["episode_id"]) != set(expert_ids) or len(set(arrays["episode_id"])) != EXPERT_SIZE:
        raise SystemExit(f"{task} full_h bank episode ids do not match nested E50")
    save_bank(
        path,
        arrays,
        {
            "name": f"{task}_e50_full_h",
            "encoder": "full_h",
            "compressor": None,
            "nested_size": EXPERT_SIZE,
            "acquisition_seed": ACQUISITION_SEED,
            "reference_bank": str(holdout_root() / "banks" / task / "m300.npz"),
        },
        manifest=manifest,
    )
    print(f"wrote {path}: {len(expert_ids)} episodes, {len(arrays['episode_id'])} windows, dim={int(arrays['z'].shape[-1])}", flush=True)
    return load_bank(path)


def write_report(held_out: list[str]) -> Path:
    output = _output()
    lines = [
        "# Holdout E50 replan 20: EMA compressor vs raw last-H",
        "",
        "Same nested expert-50 memories (seed 0) and the default `intention_k3` steering "
        "(cosine top-3, five-step direction, steer 25, weight 1.0, replan 20). "
        "`E50 compressor` is the holdout EMA Last-H 64-D bank from the memory-size sweep. "
        "`E50 last-H` retrieves with L2-normalized pooled last-H and no compressor.",
        "",
        "| Task | Tier | Base A20 | E50 compressor | E50 last-H | Δ vs compressor |",
        "|---|---|---:|---:|---:|---:|",
    ]
    summary_rows = []
    for task in held_out:
        base = _base_a20(task)
        compressor = _rate(read_jsonl(_e50_compressor_path(task)))
        full_h = _rate(read_jsonl(output / f"{task}.jsonl"))
        delta = None
        if compressor["success_rate"] is not None and full_h["success_rate"] is not None:
            delta = full_h["success_rate"] - compressor["success_rate"]
        summary_rows.append(
            {"task": task, "tier": tier_of(task), "base_a20": base, "e50_compressor": compressor, "e50_full_h": full_h, "delta": delta}
        )

        def cell(item: dict) -> str:
            if not item["n_episodes"]:
                return "—"
            return f"{item['n_success']}/{item['n_episodes']}"

        delta_cell = "—" if delta is None else f"{delta:+.3f}"
        lines.append(
            f"| `{task}` | {tier_of(task)} | {cell(base)} | {cell(compressor)} | {cell(full_h)} | {delta_cell} |"
        )
    complete = all(row["e50_full_h"]["n_episodes"] == EPISODES for row in summary_rows)
    if complete:
        n = len(summary_rows)

        def macro(key: str) -> float:
            return sum(row[key]["success_rate"] for row in summary_rows) / n

        lines.append("")
        lines.append(
            "Macro: "
            f"Base A20 {macro('base_a20'):.3f}, "
            f"E50 compressor {macro('e50_compressor'):.3f}, "
            f"E50 last-H {macro('e50_full_h'):.3f}, "
            f"Δ {macro('e50_full_h') - macro('e50_compressor'):+.3f}."
        )
        lines.append("")
    report = reports_dir() / "general_task_benchmark" / "ema_holdout10_e50_full_h.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n")
    (output / "summary.json").write_text(
        json.dumps({"protocol": PROTOCOL, "complete": complete, "tasks": summary_rows}, indent=2) + "\n"
    )
    print(report.read_text(), flush=True)
    return report


def main() -> int:
    _silence_rollout_progress()
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--tasks", nargs="*", default=None)
    args = parser.parse_args()
    apply_default_env()
    output = _output()
    output.mkdir(parents=True, exist_ok=True)
    held_out = _held_out()
    if args.report_only:
        write_report(held_out)
        return 0
    tasks = list(args.tasks) if args.tasks else list(held_out)
    for task in tasks:
        if task not in held_out:
            raise SystemExit(f"{task} is not a seed-42 holdout task")
        if not _e50_compressor_path(task).exists():
            raise SystemExit(f"missing compressor E50 eval {_e50_compressor_path(task)}")

    rates = {
        row["task"]: float(row["p_calibration"])
        for row in json.loads((results_dir() / "general_task_benchmark" / "steering_manifest.json").read_text())["tasks"]
    }
    import yaml

    config = yaml.safe_load((ROOT / "configs" / "general_task_benchmark.yaml").read_text())
    (output / "config.json").write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "held_out": held_out,
                "method": "intention_k3",
                "encoder": "full_h",
                "compressor": None,
                "expert_size": EXPERT_SIZE,
                "acquisition_seed": ACQUISITION_SEED,
                "replan": REPLAN_INTERVAL,
                "chunk_size": CHUNK,
                "steer_steps": STEER_STEPS,
                "candidates": CANDIDATES,
                "intention_horizon": HORIZON,
                "memory_scale": MEMORY_SCALE,
                "path_invariant_scale": False,
            },
            indent=2,
        )
        + "\n"
    )

    for task in tasks:
        dataset = dataset_dir_for(task)
        manifest = load_manifest(dataset / "manifest.json")
        online_ids = list(manifest["roles"]["online_eval"])[:EPISODES]
        if len(online_ids) != EPISODES:
            raise SystemExit(f"{task} has {len(online_ids)} online_eval episodes")
        log_path = output / f"{task}.jsonl"
        if _complete(log_path, online_ids) is not None:
            print(f"skip {task}", flush=True)
            write_report(held_out)
            continue
        pool = load_bank(holdout_root() / "banks" / task / "m300.npz")
        expert_ids = _expert_ids(pool)
        assert_episode_roles_disjoint(expert_ids, online_ids)
        bank = _full_h_bank(task, pool, expert_ids, manifest)
        runtime = load_runtime(task, config["policy"], args.device)
        policy = runtime["policy"]
        if int(policy.config.chunk_size) != CHUNK:
            raise SystemExit(f"{task} chunk size is {policy.config.chunk_size}")
        policy.config.n_action_steps = REPLAN_INTERVAL
        policy.reset()
        try:
            done = {row["episode_id"] for row in (read_jsonl(log_path) if log_path.exists() else [])}
            for episode_id in online_ids:
                if episode_id in done:
                    continue
                record = manifest["episodes"][episode_id]
                steerer = _make_full_h_steerer(runtime, bank, rates[task])
                if not isinstance(steerer, RetrievedActionSteerer):
                    raise SystemExit(f"{task} did not build a retrieved steerer")
                if steerer.encoder != "full_h" or steerer.compressor is not None:
                    raise SystemExit(f"{task} steerer is not full_h without a compressor")
                steerer.install()
                try:
                    episode = _rollout(
                        runtime,
                        int(record["seed"]),
                        int(record["seed"]),
                        None,
                        expected_fingerprint=str(record["config_fingerprint"]),
                        fingerprint_version=int(
                            record.get("fingerprint_version") or manifest.get("fingerprint_version") or 1
                        ),
                        task=task,
                    )
                    plans = _plans(steerer)
                finally:
                    steerer.uninstall()
                stored = {
                    "protocol": PROTOCOL,
                    "method": "intention_k3",
                    "encoder": "full_h",
                    "task": task,
                    "memory_size": EXPERT_SIZE,
                    "episode_id": episode_id,
                    "seed": int(record["seed"]),
                    "success": bool(episode["success"]),
                    "n_steps": int(episode["n_steps"]),
                    "n_memory_episodes": len(expert_ids),
                    "n_memory_windows": len(bank["episode_id"]),
                    "embedding_dim": int(bank["z"].shape[-1]),
                    "n_steered_chunks": steerer.n_chunks,
                    "mean_selected_cosine": _mean(
                        [float(row["selected_cosine"]) for row in plans if row.get("selected_cosine") is not None]
                    ),
                }
                append_unique_jsonl(log_path, stored, "episode_id")
                print(
                    f"full_h E50 {task} {episode_id}: success={stored['success']} steps={stored['n_steps']}",
                    flush=True,
                )
        finally:
            runtime["env"].close()
        if _complete(log_path, online_ids) is None:
            raise SystemExit(f"{log_path} is still incomplete")
        write_report(held_out)
    write_report(held_out)
    print("EMA_HOLDOUT10_E50_FULL_H_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
