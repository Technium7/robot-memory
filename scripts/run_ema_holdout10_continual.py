#!/usr/bin/env python3
"""Closed-loop continual learning on the 10 compressor-held-out tasks.

Frozen SmolVLA. Frozen 40-task EMA Last-H compressor. Target-task memory only.
Starts from nested expert E10 (seed 0) and inserts successful autonomous
episodes until A50, then A100. Retrieval is intention_k3 from the holdout
memory-size sweep. Replan 20, chunk 50, steer 25, memory weight 1.0.
Do not pass --path-invariant-scale.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.autonomous_memory import diagnostic_candidates  # noqa: E402
from robot_memory.continual import (  # noqa: E402
    DynamicMemoryBank,
    REPLAN_INTERVAL,
    assert_episode_roles_disjoint,
    materialize_condition,
    nested_memory_episodes,
    normalization_signature,
    replan_span_windows,
)
from robot_memory.general_benchmark import append_unique_jsonl, read_jsonl  # noqa: E402
from robot_memory.manifest import file_sha256, load_manifest  # noqa: E402
from robot_memory.memory_bank import load_bank  # noqa: E402
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.policy_runtime import action_norm_signature, load_runtime  # noqa: E402
from robot_memory.retrieved_steering import RetrievedActionSteerer  # noqa: E402
from robot_memory.task_roster import tier_of  # noqa: E402
from robot_memory.tasks import dataset_dir_for, fingerprint_version_for  # noqa: E402
from eval_cross_task_smoothness import _silence_rollout_progress  # noqa: E402
from eval_ema_holdout10_one_memory import _held_out, _mean, _rate  # noqa: E402
from eval_ema_intention_m50 import (  # noqa: E402
    CANDIDATES,
    CHUNK,
    HORIZON,
    MEMORY_SCALE,
    STEER_STEPS,
    _make_steerer as _make_intention_steerer,
    _plans,
)
from eval_kv_steering import _load_encoder, _rollout  # noqa: E402
from eval_schedule_grid import _complete  # noqa: E402
from run_ema_compressor_task_holdout import CHECKPOINT_NAME, holdout_root  # noqa: E402

PROTOCOL = "ema-holdout10-continual"
EXPECTED_COMPRESSOR_SHA = "f6cb93f628b958c566ad63ec6d1da4bf54e93052bd7c6cc4b6cf178a770913b9"
ACQUISITION_SEED = 0
EXPERT_SIZE = 10
EVAL_EPISODES = 100
CHECKPOINT_AUTO = 50
TARGET_AUTO = 100
MAX_ATTEMPTS = 1000
SMOKE_TASKS = ("handle-pull-v3", "push-wall-v3")
SMOKE_SUCCESSES = 5
EVAL_CONDITIONS = (
    ("E10", 0),
    ("E10+A50", CHECKPOINT_AUTO),
    ("E10+A100", TARGET_AUTO),
)


class _QueryRecorder:
    """Keep compressor embeddings passed to intention retrieval."""

    def __init__(self, retriever) -> None:
        self.retriever = retriever
        self.embeddings: list[torch.Tensor] = []
        self._original = retriever.retrieve
        retriever.retrieve = self._retrieve

    def _retrieve(self, embedding):
        self.embeddings.append(embedding.detach().float().cpu().reshape(-1).clone())
        return self._original(embedding)

    def uninstall(self) -> None:
        self.retriever.retrieve = self._original

    def stacked(self) -> torch.Tensor:
        if not self.embeddings:
            raise RuntimeError("the rollout produced no retrieval embeddings")
        return torch.stack(self.embeddings, dim=0)


def _output() -> Path:
    return holdout_root() / "continual"


def _checkpoint() -> Path:
    return holdout_root() / "compressor" / "checkpoints" / f"{CHECKPOINT_NAME}.pt"


def _task_bank(task: str) -> dict:
    path = holdout_root() / "banks" / task / "m300.npz"
    if not path.exists():
        raise SystemExit(f"missing holdout m300 bank {path}")
    return load_bank(path)


def _expert_ids(pool: dict) -> list[str]:
    unique = list(dict.fromkeys(pool["episode_id"]))
    if len(unique) < EXPERT_SIZE:
        raise SystemExit(f"m300 bank has {len(unique)} episodes, need {EXPERT_SIZE}")
    ids = nested_memory_episodes(unique, [EXPERT_SIZE], ACQUISITION_SEED)[EXPERT_SIZE]
    if len(ids) != EXPERT_SIZE or len(set(ids)) != EXPERT_SIZE:
        raise SystemExit(f"E10 draw is not {EXPERT_SIZE} unique expert ids: {ids}")
    return ids


def _acquisition_ids(manifest: dict, expert_ids: list[str], online_ids: list[str], limit: int) -> list[str]:
    blocked = set(expert_ids) | set(online_ids)
    raw = diagnostic_candidates(manifest, int(limit) + len(blocked))
    remaining = [episode_id for episode_id in raw if episode_id not in blocked]
    if not remaining:
        return []
    import numpy as np

    order = np.random.default_rng(ACQUISITION_SEED).permutation(len(remaining))
    ranked = [remaining[int(index)] for index in order]
    return ranked[: int(limit)]


def _signature(runtime) -> str:
    stats = action_norm_signature(runtime["normalizer"])
    return normalization_signature(stats["mean"][:4], stats["std"][:4])


def _seed_expert_bank(task: str, expert: dict, signature: str, online_ids: list[str], ema_mean) -> DynamicMemoryBank:
    bank = DynamicMemoryBank(
        ema_mean=ema_mean,
        normalization_signature=signature,
        embedding_dim=int(expert["z"].shape[-1]),
        chunk_size=int(expert["action_chunk"].shape[1]),
    )
    bank.set_frontier((task,), stage=1)
    bank.forbid_episodes(online_ids)
    grouped: dict[str, list[int]] = {}
    for index, episode_id in enumerate(expert["episode_id"]):
        grouped.setdefault(str(episode_id), []).append(index)
    for episode_id, rows in grouped.items():
        windows = []
        for row in rows:
            stamp = int(expert["timestep"][row])
            windows.append(
                {
                    "timestep": stamp,
                    "observation_time": stamp,
                    "z": expert["z"][row],
                    "action_chunk": expert["action_chunk"][row],
                    "replan_boundary": True,
                }
            )
        bank.add_windows(
            windows,
            success=True,
            episode={
                "success": True,
                "source_task": task,
                "source_episode": episode_id,
                "acquisition_stage": 0,
                "acquisition_policy": "expert",
                "normalization_signature": signature,
                "action_representation": "raw_normalized",
                "parent_memory_ids": [],
            },
        )
    if len([item for item in bank.episodes() if item[1] in set(expert["episode_id"])]) != EXPERT_SIZE:
        raise SystemExit(f"{task} expert seed did not store {EXPERT_SIZE} episodes")
    return bank


def _autonomous_count(bank: DynamicMemoryBank) -> int:
    return sum(1 for _task, _episode, policy in _episode_policies(bank) if policy == "memory")


def _episode_policies(bank: DynamicMemoryBank) -> list[tuple[str, str, str]]:
    seen: dict[tuple[str, str], str] = {}
    for row in bank._rows:
        key = (row["source_task"], row["source_episode"])
        seen.setdefault(key, str(row["acquisition_policy"]))
    return [(task, episode, policy) for (task, episode), policy in seen.items()]


def _squeeze_plan(actions: torch.Tensor) -> torch.Tensor:
    tensor = actions.detach().float().cpu()
    if tensor.ndim == 3 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim != 2:
        raise RuntimeError(f"executed plan must be (time, dim), got {tuple(tensor.shape)}")
    return tensor


def _steerer_bank(view: dict) -> dict:
    return {
        "z": view["z"],
        "action_chunk": view["action_chunk"],
        "episode_id": list(view["episode_id"]),
        "task_id": list(view["task_id"]),
        "timestep": view["timestep"],
    }


def _copy_e10_eval(task: str, dest: Path, online_ids: list[str]) -> bool:
    source = holdout_root() / "memory_sizes" / "intention_k3" / "n10" / f"{task}.jsonl"
    finished = _complete(source, online_ids)
    if finished is None:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        existing = _complete(dest, online_ids)
        if existing is not None:
            return True
    shutil.copyfile(source, dest)
    if _complete(dest, online_ids) is None:
        raise SystemExit(f"copied E10 eval is incomplete: {dest}")
    return True


def _eval_path(condition: str, task: str) -> Path:
    return _output() / "eval" / condition.replace("+", "_") / f"{task}.jsonl"


def _bank_path(task: str) -> Path:
    return _output() / "banks" / f"{task}.npz"


def _acquisition_path(task: str) -> Path:
    return _output() / "acquisition" / f"{task}.jsonl"


def _base_a20(task: str) -> dict:
    rows = read_jsonl(results_dir() / "general_task_benchmark" / "sync20_mask25" / task / "base_a20.jsonl")
    return _rate(rows)


def _size_rate(task: str, size: int) -> dict:
    rows = read_jsonl(holdout_root() / "memory_sizes" / "intention_k3" / f"n{size}" / f"{task}.jsonl")
    return _rate(rows)


def write_report(held_out: list[str]) -> Path:
    output = _output()
    lines = [
        "# Holdout EMA closed-loop continual learning",
        "",
        "Frozen SmolVLA and frozen 40-task EMA Last-H compressor. Target-task memory only. "
        "Retrieval is `intention_k3` (cosine top-3, five-step direction, steer 25, weight 1.0, "
        "exponent `clip(r / selected_cosine, 0.05, 4)`). Replan 20. Starts from nested expert E10 "
        "(seed 0) and inserts successful autonomous 50-step replan-span windows. No eviction. "
        "Baseline is unsteered replan-20 (Base A20), not replan-50.",
        "",
        "| Task | Tier | Base A20 | E10 | E50 | E100 | E10+A50 | E10+A100 | Attempts to A50 | Attempts to A100 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    summary_rows = []
    for task in held_out:
        base = _base_a20(task)
        e10 = _rate(read_jsonl(_eval_path("E10", task)))
        e50 = _size_rate(task, 50)
        e100 = _size_rate(task, 100)
        a50 = _rate(read_jsonl(_eval_path("E10+A50", task)))
        a100 = _rate(read_jsonl(_eval_path("E10+A100", task)))
        acquisition = read_jsonl(_acquisition_path(task))
        successes = [index + 1 for index, row in enumerate(acquisition) if row.get("success")]
        to50 = successes[CHECKPOINT_AUTO - 1] if len(successes) >= CHECKPOINT_AUTO else None
        to100 = successes[TARGET_AUTO - 1] if len(successes) >= TARGET_AUTO else None
        summary_rows.append(
            {
                "task": task,
                "tier": tier_of(task),
                "base_a20": base,
                "E10": e10,
                "E50": e50,
                "E100": e100,
                "E10+A50": a50,
                "E10+A100": a100,
                "attempts_to_a50": to50,
                "attempts_to_a100": to100,
                "acquisition_attempts": len(acquisition),
                "acquisition_successes": sum(bool(row.get("success")) for row in acquisition),
            }
        )

        def cell(item: dict) -> str:
            if not item["n_episodes"]:
                return "—"
            return f"{item['n_success']}/{item['n_episodes']}"

        lines.append(
            f"| `{task}` | {tier_of(task)} | {cell(base)} | {cell(e10)} | {cell(e50)} | {cell(e100)} | "
            f"{cell(a50)} | {cell(a100)} | {to50 if to50 is not None else '—'} | {to100 if to100 is not None else '—'} |"
        )
    complete = all(
        row["E10+A50"]["n_episodes"] == EVAL_EPISODES and row["E10+A100"]["n_episodes"] == EVAL_EPISODES
        for row in summary_rows
    )
    if summary_rows and all(row["E10"]["n_episodes"] == EVAL_EPISODES for row in summary_rows):

        def macro(key: str) -> float | None:
            rates = [row[key]["success_rate"] for row in summary_rows if row[key]["n_episodes"]]
            if len(rates) != len(summary_rows):
                return None
            return sum(rates) / len(rates)

        lines.append("")
        parts = []
        for key, label in (
            ("base_a20", "Base A20"),
            ("E10", "E10"),
            ("E50", "E50"),
            ("E100", "E100"),
            ("E10+A50", "E10+A50"),
            ("E10+A100", "E10+A100"),
        ):
            value = macro(key)
            if value is not None:
                parts.append(f"{label} {value:.3f}")
        if parts:
            lines.append("Macro: " + ", ".join(parts) + ".")
            lines.append("")
    report = reports_dir() / "general_task_benchmark" / "ema_holdout10_continual.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n")
    (output / "summary.json").write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "complete": complete,
                "replan": REPLAN_INTERVAL,
                "chunk_size": CHUNK,
                "steer_steps": STEER_STEPS,
                "candidates": CANDIDATES,
                "memory_scale": MEMORY_SCALE,
                "acquisition_seed": ACQUISITION_SEED,
                "tasks": summary_rows,
            },
            indent=2,
        )
        + "\n"
    )
    print(report.read_text(), flush=True)
    return report


def _evaluate(
    task: str,
    condition: str,
    runtime,
    module,
    bank: DynamicMemoryBank,
    rates: dict[str, float],
    online_ids: list[str],
    manifest: dict,
) -> None:
    path = _eval_path(condition, task)
    if condition == "E10" and _copy_e10_eval(task, path, online_ids):
        print(f"reuse E10 eval {task}", flush=True)
        return
    finished = _complete(path, online_ids)
    if finished is not None:
        print(f"skip eval {condition} {task}", flush=True)
        return
    view = _steerer_bank(bank.as_bank())
    done = {row["episode_id"] for row in (read_jsonl(path) if path.exists() else [])}
    for episode_id in online_ids:
        if episode_id in done:
            continue
        record = manifest["episodes"][episode_id]
        steerer = _make_intention_steerer(runtime, view, module, rates[task])
        if not isinstance(steerer, RetrievedActionSteerer):
            raise SystemExit(f"{condition} {task} did not build a retrieved steerer")
        steerer.install()
        try:
            episode = _rollout(
                runtime,
                int(record["seed"]),
                int(record["seed"]),
                None,
                expected_fingerprint=str(record["config_fingerprint"]),
                fingerprint_version=int(
                    record.get("fingerprint_version") or manifest.get("fingerprint_version") or fingerprint_version_for(task)
                ),
                task=task,
            )
            plans = _plans(steerer)
        finally:
            steerer.uninstall()
        stored = {
            "protocol": PROTOCOL,
            "condition": condition,
            "task": task,
            "episode_id": episode_id,
            "seed": int(record["seed"]),
            "success": bool(episode["success"]),
            "n_steps": int(episode["n_steps"]),
            "n_memory_episodes": len(bank.episodes()),
            "n_memory_windows": len(bank),
            "n_steered_chunks": steerer.n_chunks,
            "mean_selected_cosine": _mean(
                [float(row["selected_cosine"]) for row in plans if row.get("selected_cosine") is not None]
            ),
        }
        append_unique_jsonl(path, stored, "episode_id")
        print(
            f"eval {condition} {task} {episode_id}: success={stored['success']} steps={stored['n_steps']}",
            flush=True,
        )
    if _complete(path, online_ids) is None:
        raise SystemExit(f"{path} is still incomplete")


def _acquire_one(
    task: str,
    runtime,
    module,
    bank: DynamicMemoryBank,
    rates: dict[str, float],
    candidate: str,
    manifest: dict,
    signature: str,
) -> dict:
    record = manifest["episodes"][candidate]
    view = _steerer_bank(bank.as_bank())
    steerer = _make_intention_steerer(runtime, view, module, rates[task])
    recorder = _QueryRecorder(steerer.retriever)
    steerer.install()
    try:
        episode = _rollout(
            runtime,
            int(record["seed"]),
            int(record["seed"]),
            None,
            expected_fingerprint=str(record["config_fingerprint"]),
            fingerprint_version=int(
                record.get("fingerprint_version") or manifest.get("fingerprint_version") or fingerprint_version_for(task)
            ),
            task=task,
        )
        plan_actions = [_squeeze_plan(plan["actions"]) for plan in steerer.plan_log]
        n_windows = 0
        if episode["success"]:
            windows = replan_span_windows(
                plan_actions,
                recorder.stacked(),
                int(episode["n_steps"]),
                chunk_size=CHUNK,
                replan=REPLAN_INTERVAL,
            )
            n_windows = bank.add_windows(
                windows,
                success=True,
                episode={
                    "success": True,
                    "source_task": task,
                    "source_episode": candidate,
                    "acquisition_stage": 1,
                    "acquisition_policy": "memory",
                    "normalization_signature": signature,
                    "action_representation": "raw_normalized",
                    "parent_memory_ids": [],
                },
            )
            bank.save(_bank_path(task))
    finally:
        recorder.uninstall()
        steerer.uninstall()
    return {
        "protocol": PROTOCOL,
        "task": task,
        "episode_id": candidate,
        "seed": int(record["seed"]),
        "success": bool(episode["success"]),
        "n_steps": int(episode["n_steps"]),
        "n_replans": len(plan_actions),
        "n_windows_added": n_windows,
        "n_autonomous": _autonomous_count(bank),
        "n_memory_episodes": len(bank.episodes()),
        "wall_seconds": float(episode["wall_seconds"]),
        "acquisition_seed": ACQUISITION_SEED,
    }


def _load_or_seed_bank(task: str, expert: dict, signature: str, online_ids: list[str], module) -> DynamicMemoryBank:
    path = _bank_path(task)
    if path.exists():
        bank = DynamicMemoryBank.load(path)
        bank.assert_ema_frozen()
        bank.assert_no_evaluation_episodes()
        return bank
    ema_mean = getattr(module, "center_mean", None)
    if ema_mean is None:
        raise SystemExit("holdout EMA checkpoint did not load ema_mean")
    bank = _seed_expert_bank(task, expert, signature, online_ids, ema_mean)
    bank.save(path)
    return bank


def run_task(
    task: str,
    *,
    runtime,
    module,
    rates: dict[str, float],
    max_attempts: int,
    target_successes: int,
    evaluate: bool,
    held_out: list[str],
) -> None:
    dataset = dataset_dir_for(task)
    manifest = load_manifest(dataset / "manifest.json")
    online_ids = list(manifest["roles"]["online_eval"])[:EVAL_EPISODES]
    if len(online_ids) != EVAL_EPISODES:
        raise SystemExit(f"{task} has {len(online_ids)} online_eval episodes")
    pool = _task_bank(task)
    expert_ids = _expert_ids(pool)
    assert_episode_roles_disjoint(expert_ids, online_ids)
    expert = materialize_condition(pool, expert_ids)
    if len(set(expert["episode_id"])) != EXPERT_SIZE:
        raise SystemExit(f"{task} expert bank has {len(set(expert['episode_id']))} ids")
    signature = _signature(runtime)
    bank = _load_or_seed_bank(task, expert, signature, online_ids, module)
    if evaluate:
        _evaluate(task, "E10", runtime, module, bank, rates, online_ids, manifest)
        write_report(held_out)

    candidates = _acquisition_ids(manifest, expert_ids, online_ids, max_attempts)
    log_path = _acquisition_path(task)
    recorded = read_jsonl(log_path)
    done = {row["episode_id"] for row in recorded}
    if len(done) != len(recorded):
        raise SystemExit(f"{log_path} repeats an episode")
    auto = _autonomous_count(bank)
    if auto != sum(bool(row.get("success")) for row in recorded):
        raise SystemExit(f"{task} bank autonomous count {auto} != acquisition successes")

    checkpoints = []
    if evaluate:
        checkpoints.append((CHECKPOINT_AUTO, "E10+A50"))
        checkpoints.append((TARGET_AUTO, "E10+A100"))
    for needed, condition in checkpoints:
        if auto >= needed:
            _evaluate(task, condition, runtime, module, bank, rates, online_ids, manifest)
            write_report(held_out)

    policy = runtime["policy"]
    if int(policy.config.chunk_size) != CHUNK:
        raise SystemExit(f"{task} chunk size is {policy.config.chunk_size}")
    policy.config.n_action_steps = REPLAN_INTERVAL
    policy.reset()

    for candidate in candidates:
        auto = _autonomous_count(bank)
        if auto >= target_successes or len(recorded) >= max_attempts:
            break
        if candidate in done:
            continue
        row = _acquire_one(task, runtime, module, bank, rates, candidate, manifest, signature)
        append_unique_jsonl(log_path, row, "episode_id")
        recorded.append(row)
        done.add(candidate)
        print(
            f"acq {task} {candidate}: success={row['success']} auto={row['n_autonomous']} "
            f"attempts={len(recorded)} steps={row['n_steps']}",
            flush=True,
        )
        auto = row["n_autonomous"]
        if evaluate:
            if auto == CHECKPOINT_AUTO:
                _evaluate(task, "E10+A50", runtime, module, bank, rates, online_ids, manifest)
                write_report(held_out)
            if auto == TARGET_AUTO:
                _evaluate(task, "E10+A100", runtime, module, bank, rates, online_ids, manifest)
                write_report(held_out)
    print(
        f"{task} autonomous={_autonomous_count(bank)} attempts={len(read_jsonl(log_path))}",
        flush=True,
    )


def main() -> int:
    _silence_rollout_progress()
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--skip-smoke", action="store_true")
    parser.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS)
    parser.add_argument("--tasks", nargs="*", default=None)
    args = parser.parse_args()
    apply_default_env()
    output = _output()
    output.mkdir(parents=True, exist_ok=True)
    held_out = _held_out()
    if args.report_only:
        write_report(held_out)
        return 0

    checkpoint = _checkpoint()
    if not checkpoint.exists():
        raise SystemExit(f"missing holdout EMA checkpoint {checkpoint}")
    digest = file_sha256(checkpoint)
    if digest != EXPECTED_COMPRESSOR_SHA:
        raise SystemExit(f"compressor sha {digest} != {EXPECTED_COMPRESSOR_SHA}")
    module = _load_encoder(holdout_root() / "compressor", "last_h", args.device, checkpoint_path=checkpoint)
    if not getattr(module, "ema_centered", False) or getattr(module, "center_mean", None) is None:
        raise SystemExit("holdout EMA checkpoint did not load ema_mean")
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
                "replan": REPLAN_INTERVAL,
                "chunk_size": CHUNK,
                "steer_steps": STEER_STEPS,
                "candidates": CANDIDATES,
                "intention_horizon": HORIZON,
                "memory_scale": MEMORY_SCALE,
                "expert_size": EXPERT_SIZE,
                "acquisition_seed": ACQUISITION_SEED,
                "checkpoint_autonomous": CHECKPOINT_AUTO,
                "target_autonomous": TARGET_AUTO,
                "max_attempts": int(args.max_attempts),
                "path_invariant_scale": False,
                "checkpoint": str(checkpoint),
                "compressor_sha256": digest,
            },
            indent=2,
        )
        + "\n"
    )

    smoke_tasks = list(SMOKE_TASKS)
    full_tasks = list(args.tasks) if args.tasks else list(held_out)
    for name in full_tasks:
        if name not in held_out:
            raise SystemExit(f"{name} is not a seed-42 holdout task")

    def _run(tasks: list[str], target: int, evaluate: bool, label: str) -> None:
        print(f"{label} tasks={tasks} target_successes={target} eval={evaluate}", flush=True)
        for task in tasks:
            runtime = load_runtime(task, config["policy"], args.device)
            try:
                run_task(
                    task,
                    runtime=runtime,
                    module=module,
                    rates=rates,
                    max_attempts=int(args.max_attempts),
                    target_successes=target,
                    evaluate=evaluate,
                    held_out=held_out,
                )
            finally:
                runtime["env"].close()
            write_report(held_out)

    if not args.skip_smoke:
        _run(smoke_tasks, SMOKE_SUCCESSES, False, "SMOKE")
        print("EMA_HOLDOUT10_CONTINUAL_SMOKE_DONE", flush=True)
        write_report(held_out)
    if args.smoke_only:
        return 0
    _run(full_tasks, TARGET_AUTO, True, "FULL")
    write_report(held_out)
    print("EMA_HOLDOUT10_CONTINUAL_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
