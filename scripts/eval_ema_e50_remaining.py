#!/usr/bin/env python3
"""Holdout EMA compressor E50 intention_k3 on evaluation tasks outside holdout-10.

Frozen SmolVLA. Frozen 40-task holdout EMA Last-H compressor
(general_last_h_ema.pt). Nested same-task E50 (seed 0) from published m300
episode ids, re-embedded with that compressor. Replan 20, intention_k3.
The ten seed-42 holdout tasks reuse the published memory-size n50 jsonl
and are not re-run. Do not retrain the compressor.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.continual import (  # noqa: E402
    REPLAN_INTERVAL,
    assert_episode_roles_disjoint,
    materialize_condition,
    nested_memory_episodes,
)
from robot_memory.features import load_episode_arrays  # noqa: E402
from robot_memory.general_benchmark import append_unique_jsonl, read_jsonl  # noqa: E402
from robot_memory.manifest import file_sha256, load_manifest  # noqa: E402
from robot_memory.memory_bank import assert_same_memory_contents, load_bank, reembed_bank, save_bank  # noqa: E402
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.policy_runtime import load_runtime  # noqa: E402
from robot_memory.retrieved_steering import RetrievedActionSteerer  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS, tier_of  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from eval_cross_task_smoothness import _silence_rollout_progress  # noqa: E402
from eval_ema_holdout10_e50_full_h import _base_a20  # noqa: E402
from eval_ema_holdout10_one_memory import ACQUISITION_SEED, EPISODES, _held_out, _mean, _rate  # noqa: E402
from eval_ema_intention_m50 import CHUNK, _make_steerer as _make_intention_steerer, _plans  # noqa: E402
from eval_kv_steering import _load_encoder, _rollout  # noqa: E402
from eval_schedule_grid import _complete  # noqa: E402
from run_ema_compressor_task_holdout import CHECKPOINT_NAME, holdout_root  # noqa: E402

PROTOCOL = "ema-e50-remaining-eval"
METHOD = "intention_k3"
MEMORY_SIZE = 50
EXPECTED_COMPRESSOR_SHA = "f6cb93f628b958c566ad63ec6d1da4bf54e93052bd7c6cc4b6cf178a770913b9"


def remaining_eval_tasks(held_out: list[str] | None = None) -> list[str]:
    held = list(held_out if held_out is not None else _held_out())
    missing = [task for task in held if task not in EVAL_TASKS]
    if missing:
        raise ValueError(f"holdout tasks missing from EVAL_TASKS: {missing}")
    return [task for task in EVAL_TASKS if task not in set(held)]


def _output() -> Path:
    return results_dir() / "general_task_benchmark" / "ema_e50_remaining"


def _checkpoint() -> Path:
    return holdout_root() / "compressor" / "checkpoints" / f"{CHECKPOINT_NAME}.pt"


def _eval_path(task: str) -> Path:
    if task in set(_held_out()):
        return holdout_root() / "memory_sizes" / METHOD / f"n{MEMORY_SIZE}" / f"{task}.jsonl"
    return _output() / "eval" / METHOD / f"n{MEMORY_SIZE}" / f"{task}.jsonl"


def _published_m300(task: str) -> Path:
    path = results_dir() / "general_task_benchmark" / "banks" / task / "m300.npz"
    if not path.exists():
        raise SystemExit(f"missing published m300 bank {path}")
    return path


def _ema_bank_path(task: str) -> Path:
    return _output() / "banks" / task / "m300.npz"


def require_compressor_sha() -> str:
    path = _checkpoint()
    if not path.exists():
        raise SystemExit(f"missing holdout EMA checkpoint {path}")
    digest = file_sha256(path)
    if digest != EXPECTED_COMPRESSOR_SHA:
        raise SystemExit(f"compressor sha {digest} != {EXPECTED_COMPRESSOR_SHA}")
    print(f"COMPRESSOR_SHA_OK {digest} {path}", flush=True)
    return digest


def _ensure_ema_bank(task: str, module, checkpoint: dict, digest: str, device: str) -> dict:
    out_path = _ema_bank_path(task)
    if out_path.exists():
        bank = load_bank(out_path)
        print(f"reuse {out_path}", flush=True)
        return bank
    reference_path = _published_m300(task)
    reference = load_bank(reference_path)
    manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
    episodes = {
        episode_id: load_episode_arrays(dataset_dir_for(task), episode_id, "features_last_h")
        for episode_id in dict.fromkeys(reference["episode_id"])
    }
    arrays = reembed_bank(module, checkpoint["encoder"], reference, episodes, device=device)
    assert_same_memory_contents(reference, arrays)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_bank(
        out_path,
        arrays,
        {
            "name": f"{task}_m300_ema_e50_remaining",
            "reference_bank": str(reference_path),
            "compressor_sha256": digest,
            "encoder": checkpoint["encoder"],
            "ema_centered": True,
            "nested_prefix": True,
        },
        manifest=manifest,
    )
    print(f"wrote {out_path}: {len(set(arrays['episode_id']))} episodes", flush=True)
    return load_bank(out_path)


def write_report(held_out: list[str]) -> Path:
    remaining = remaining_eval_tasks(held_out)
    lines = [
        "# Holdout EMA compressor E50 on remaining evaluation tasks",
        "",
        "Frozen SmolVLA. Frozen 40-task holdout EMA Last-H compressor "
        f"`{CHECKPOINT_NAME}.pt` (SHA256 `{EXPECTED_COMPRESSOR_SHA}`). "
        f"Retrieval is `{METHOD}` on nested same-task E{MEMORY_SIZE} (seed 0), replan 20. "
        "The ten compressor holdout tasks reuse published memory-size n50 jsonl and are not re-run. "
        "Remaining evaluation tasks use published m300 episode ids re-embedded with this compressor. "
        "A 45-task combined macro is not defined: the frozen eval roster is 35 tasks.",
        "",
        "| Task | Split | Tier | Base A20 | EMA E50 |",
        "|---|---|---|---:|---:|",
    ]
    rows = []
    for task in EVAL_TASKS:
        split = "holdout-reuse" if task in set(held_out) else "remaining"
        base_path = results_dir() / "general_task_benchmark" / "sync20_mask25" / task / "base_a20.jsonl"
        base = _base_a20(task) if base_path.exists() else {
            "n_episodes": 0, "n_success": 0, "success_rate": 0.0
        }
        ours = _rate(read_jsonl(_eval_path(task))) if _eval_path(task).exists() else {
            "n_episodes": 0, "n_success": 0, "success_rate": 0.0
        }
        rows.append(
            {
                "task": task,
                "split": split,
                "tier": tier_of(task),
                "base_a20": base,
                "ours": ours,
            }
        )

        def cell(item: dict) -> str:
            if not item["n_episodes"]:
                return "—"
            return f"{item['n_success']}/{item['n_episodes']}"

        lines.append(
            f"| `{task}` | {split} | {tier_of(task)} | {cell(base)} | {cell(ours)} |"
        )

    def macro(subset: list[dict], key: str) -> float | None:
        rates = [row[key]["success_rate"] for row in subset if row[key]["n_episodes"] == EPISODES]
        if len(rates) != len(subset):
            return None
        return sum(rates) / len(rates)

    remaining_rows = [row for row in rows if row["task"] in remaining]
    holdout_rows = [row for row in rows if row["task"] in set(held_out)]
    lines.append("")
    for subset, label in (
        (remaining_rows, f"remaining {len(remaining)} evaluation tasks"),
        (holdout_rows, "holdout-10 (reused)"),
        (rows, "all 35 evaluation tasks"),
    ):
        parts = []
        for key, name in (("base_a20", "Base A20"), ("ours", "EMA E50")):
            value = macro(subset, key)
            if value is not None:
                parts.append(f"{name} {value:.3f}")
        if parts:
            lines.append(f"Macro over the {label}: " + ", ".join(parts) + ".")
    lines.append("")
    report = reports_dir() / "general_task_benchmark" / "ema_e50_remaining.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n")
    complete = bool(remaining_rows) and all(row["ours"]["n_episodes"] == EPISODES for row in remaining_rows)
    (_output() / "summary.json").write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "complete": complete,
                "method": METHOD,
                "memory_size": MEMORY_SIZE,
                "compressor_sha256": EXPECTED_COMPRESSOR_SHA,
                "held_out": held_out,
                "remaining_tasks": remaining,
                "tasks": rows,
            },
            indent=2,
        )
        + "\n"
    )
    print(report.read_text(), flush=True)
    return report


def evaluate(args) -> None:
    import yaml

    held_out = _held_out()
    remaining = remaining_eval_tasks(held_out)
    tasks = list(args.tasks) if args.tasks else list(remaining)
    for task in tasks:
        if task not in remaining:
            raise SystemExit(f"{task} is not a remaining evaluation task")
    digest = require_compressor_sha()
    checkpoint_path = _checkpoint()
    import torch

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not checkpoint.get("ema_centered") or not checkpoint.get("ema_mean"):
        raise SystemExit(f"{checkpoint_path} is not an EMA-centered checkpoint")
    module = _load_encoder(holdout_root() / "compressor", "last_h", args.device, checkpoint_path=checkpoint_path)
    if not getattr(module, "ema_centered", False) or getattr(module, "center_mean", None) is None:
        raise SystemExit("holdout EMA checkpoint did not load ema_mean")
    rates = {
        row["task"]: float(row["p_calibration"])
        for row in json.loads((results_dir() / "general_task_benchmark" / "steering_manifest.json").read_text())["tasks"]
    }
    config = yaml.safe_load((ROOT / "configs" / "general_task_benchmark.yaml").read_text())
    _output().mkdir(parents=True, exist_ok=True)
    (_output() / "config.json").write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "method": METHOD,
                "tasks": tasks,
                "memory": f"nested same-task E{MEMORY_SIZE} seed 0",
                "replan": REPLAN_INTERVAL,
                "checkpoint": str(checkpoint_path),
                "compressor_sha256": digest,
                "holdout_source": "ema_compressor_holdout10/memory_sizes/intention_k3/n50",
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
        path = _eval_path(task)
        if _complete(path, online_ids) is not None:
            print(f"skip {task}", flush=True)
            write_report(held_out)
            continue
        pool = _ensure_ema_bank(task, module, checkpoint, digest, args.device)
        unique = list(dict.fromkeys(pool["episode_id"]))
        nested = nested_memory_episodes(unique, (MEMORY_SIZE,), ACQUISITION_SEED)
        memory_ids = nested[MEMORY_SIZE]
        assert_episode_roles_disjoint(memory_ids, online_ids)
        bank = materialize_condition(pool, memory_ids)
        runtime = load_runtime(task, config["policy"], args.device)
        policy = runtime["policy"]
        if int(policy.config.chunk_size) != CHUNK:
            raise SystemExit(f"{task} chunk size is {policy.config.chunk_size}")
        policy.config.n_action_steps = REPLAN_INTERVAL
        policy.reset()
        path.parent.mkdir(parents=True, exist_ok=True)
        done = {row["episode_id"] for row in (read_jsonl(path) if path.exists() else [])}
        try:
            for episode_id in online_ids:
                if episode_id in done:
                    continue
                record = manifest["episodes"][episode_id]
                steerer = _make_intention_steerer(runtime, bank, module, rates[task])
                if not isinstance(steerer, RetrievedActionSteerer):
                    raise SystemExit(f"{task} did not build a retrieved steerer")
                if steerer.encoder != "last_h" or steerer.compressor is None:
                    raise SystemExit(f"{task} is not last_h with a compressor")
                inner = getattr(steerer.retriever, "retriever", steerer.retriever)
                if getattr(inner, "center_mean", None) is None:
                    raise SystemExit(f"{task} dropped the EMA mean")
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
                    "method": METHOD,
                    "task": task,
                    "memory_size": MEMORY_SIZE,
                    "episode_id": episode_id,
                    "seed": int(record["seed"]),
                    "success": bool(episode["success"]),
                    "n_steps": int(episode["n_steps"]),
                    "n_memory_episodes": len(memory_ids),
                    "n_memory_windows": len(bank["episode_id"]),
                    "n_steered_chunks": steerer.n_chunks,
                    "compressor_sha256": digest,
                    "mean_selected_cosine": _mean(
                        [float(row["selected_cosine"]) for row in plans if row.get("selected_cosine") is not None]
                    ),
                }
                append_unique_jsonl(path, stored, "episode_id")
                print(
                    f"{METHOD} n={MEMORY_SIZE} {task} {episode_id}: success={stored['success']} steps={stored['n_steps']}",
                    flush=True,
                )
            if _complete(path, online_ids) is None:
                raise SystemExit(f"{path} is still incomplete")
            write_report(held_out)
        finally:
            runtime["env"].close()
    write_report(held_out)


def main() -> int:
    _silence_rollout_progress()
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mode", choices=("eval", "report"), default="eval")
    parser.add_argument("--tasks", nargs="*", default=None)
    args = parser.parse_args()
    apply_default_env()
    _output().mkdir(parents=True, exist_ok=True)
    if args.mode == "report":
        require_compressor_sha()
        write_report(_held_out())
        return 0
    evaluate(args)
    print("EMA_E50_REMAINING_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
