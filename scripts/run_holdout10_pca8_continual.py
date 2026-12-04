#!/usr/bin/env python3
"""Closed-loop continual learning with PCA-8 keys.

Frozen SmolVLA. Frozen 40-task PCA-8 projection (no compressor). Target-task
memory only. Starts from nested expert E10 (seed 0) and inserts successful
autonomous 50-step replan-span windows until A50, then A100. The steering
method is default intention_k3, intention t<=0.1-off, or RtS-adapted, chosen
by ``--method`` or by the best 10-task E50 macro among those three.
Replan 20, chunk 50, steer 25, memory weight 1.0.
Do not pass --path-invariant-scale.
"""

from __future__ import annotations

import argparse
import json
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
from robot_memory.linear_projections import DEFAULT_PROJECTION_WIDTH, load_pca  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.memory_bank import load_bank  # noqa: E402
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.policy_runtime import action_norm_signature, load_runtime  # noqa: E402
from robot_memory.retrieved_steering import RetrievedActionSteerer  # noqa: E402
from robot_memory.task_roster import tier_of  # noqa: E402
from robot_memory.tasks import dataset_dir_for, fingerprint_version_for  # noqa: E402
from eval_cross_task_smoothness import _silence_rollout_progress  # noqa: E402
from eval_ema_holdout10_e50_full_h import _base_a20  # noqa: E402
from eval_ema_holdout10_one_memory import _held_out, _mean, _rate  # noqa: E402
from eval_ema_intention_m50 import CANDIDATES, CHUNK, HORIZON, MEMORY_SCALE, STEER_STEPS, _plans  # noqa: E402
from eval_holdout10_diffusion_ablation import _make_steerer as _make_diffusion_steerer  # noqa: E402
from eval_holdout10_intention_t01 import (  # noqa: E402
    candidate_eval_path,
    load_steering_macros,
    select_best_steering,
)
from eval_holdout10_representation_ablation import (  # noqa: E402
    SIZES,
    _hidden_pool,
    _key_transform,
    _make_projected_steerer,
    _pca_path,
    _projected_bank,
)
from eval_kv_steering import _rollout  # noqa: E402
from eval_schedule_grid import _complete  # noqa: E402
from robot_memory.rts_steering import RetrieveThenSteerAdapter  # noqa: E402
from run_ema_compressor_task_holdout import holdout_root  # noqa: E402

PROTOCOL = "holdout10-pca8-continual"
ENCODER = f"pca{DEFAULT_PROJECTION_WIDTH}"
METHODS = ("ours", "t01", "rts")
METHOD = "ours"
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
    """Keep PCA-8 embeddings passed to intention retrieval."""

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
        stacked = torch.stack(self.embeddings, dim=0)
        if int(stacked.shape[-1]) != DEFAULT_PROJECTION_WIDTH:
            raise RuntimeError(f"query embeddings are {tuple(stacked.shape)}, not PCA-{DEFAULT_PROJECTION_WIDTH}")
        return stacked


def _output() -> Path:
    return results_dir() / "general_task_benchmark" / "holdout10_pca8_continual" / METHOD


def _transform():
    return _key_transform(ENCODER, 0)


def _expert_ids(pool: dict) -> list[str]:
    unique = list(dict.fromkeys(pool["episode_id"]))
    if len(unique) < EXPERT_SIZE:
        raise SystemExit(f"m300 bank has {len(unique)} episodes, need {EXPERT_SIZE}")
    ids = nested_memory_episodes(unique, [EXPERT_SIZE], ACQUISITION_SEED)[EXPERT_SIZE]
    if len(ids) != EXPERT_SIZE or len(set(ids)) != EXPERT_SIZE:
        raise SystemExit(f"E10 draw is not {EXPERT_SIZE} unique expert ids: {ids}")
    return ids


def _nested_ids(pool: dict) -> dict[int, list[str]]:
    unique = list(dict.fromkeys(pool["episode_id"]))
    return nested_memory_episodes(unique, SIZES, ACQUISITION_SEED)


def _expert_pca_bank(task: str, pool: dict, expert_ids: list[str], manifest: dict) -> dict:
    nested = _nested_ids(pool)
    if nested[EXPERT_SIZE] != expert_ids:
        raise SystemExit(f"{task} nested E10 does not match the continual expert draw")
    hidden = _hidden_pool(task, pool, nested[max(SIZES)], manifest)
    bank = _projected_bank(task, ENCODER, hidden, expert_ids, _transform(), manifest)
    if int(bank["z"].shape[-1]) != DEFAULT_PROJECTION_WIDTH:
        raise SystemExit(f"{task} expert PCA bank is {tuple(bank['z'].shape)}")
    if set(bank["episode_id"]) != set(expert_ids):
        raise SystemExit(f"{task} expert PCA-8 ids do not match nested E10")
    return bank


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


def _seed_expert_bank(task: str, expert: dict, signature: str, online_ids: list[str]) -> DynamicMemoryBank:
    bank = DynamicMemoryBank(
        ema_mean=None,
        normalization_signature=signature,
        embedding_dim=DEFAULT_PROJECTION_WIDTH,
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
    if bank.ema_mean is not None or bank.embedding_dim != DEFAULT_PROJECTION_WIDTH:
        raise SystemExit(f"{task} expert bank is not PCA-{DEFAULT_PROJECTION_WIDTH}")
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


def _steerer_bank(view: dict, *, expert_only: bool = False) -> dict:
    if expert_only:
        keep = [index for index, policy in enumerate(view.get("acquisition_policy") or []) if policy == "expert"]
        if not keep:
            raise SystemExit("E10 eval needs expert windows")
        index = torch.as_tensor(keep, dtype=torch.long)
        view = {
            "z": view["z"].index_select(0, index),
            "action_chunk": view["action_chunk"].index_select(0, index),
            "episode_id": [view["episode_id"][int(item)] for item in keep],
            "task_id": [view["task_id"][int(item)] for item in keep],
            "timestep": view["timestep"][keep] if hasattr(view["timestep"], "__getitem__") else view["timestep"],
        }
        if len(set(view["episode_id"])) != EXPERT_SIZE:
            raise SystemExit(f"expert-only view has {len(set(view['episode_id']))} episodes")
    return {
        "z": view["z"],
        "action_chunk": view["action_chunk"],
        "episode_id": list(view["episode_id"]),
        "task_id": list(view["task_id"]),
        "timestep": view["timestep"],
    }


def _timesteps(view: dict) -> list[int]:
    stamps = view["timestep"]
    if hasattr(stamps, "tolist"):
        stamps = stamps.tolist()
    return [int(value) for value in stamps]


def _numpy_bank(view: dict):
    z = view["z"]
    actions = view["action_chunk"]
    if hasattr(z, "detach"):
        z = z.detach().cpu().numpy()
        actions = actions.detach().cpu().numpy()
    return z, actions


def _make_steerer(runtime, view: dict, rate: float, method: str = METHOD):
    if int(view["z"].shape[-1]) != DEFAULT_PROJECTION_WIDTH:
        raise SystemExit(f"steerer bank is {tuple(view['z'].shape)}")
    if method == "rts":
        z, actions = _numpy_bank(view)
        adapter = RetrieveThenSteerAdapter(
            runtime["policy"],
            z,
            actions,
            key_transform=_transform(),
            episode_ids=list(view["episode_id"]),
            timesteps=_timesteps(view),
        )
        return adapter
    if method == "t01":
        steerer = _make_diffusion_steerer(runtime, view, rate, "intention_steer_t01")
    elif method == "ours":
        steerer = _make_projected_steerer(runtime, view, rate, _transform(), exponent="adaptive")
    else:
        raise SystemExit(method)
    if steerer.encoder != "projected_h" or steerer.compressor is not None:
        raise SystemExit("PCA-8 continual steerer is not projected_h")
    inner = getattr(steerer.retriever, "retriever", steerer.retriever)
    if getattr(inner, "center_mean", None) is not None:
        raise SystemExit("PCA-8 continual applied an embedding center")
    if method == "t01" and float(steerer.steer_time_min) != 0.1:
        raise SystemExit(f"t01 steer_time_min is {steerer.steer_time_min}")
    if method == "ours" and getattr(steerer, "steer_time_min", None) not in (None, 0.0):
        raise SystemExit("default PCA-8 should not cut off late steering")
    return steerer


def _mean_selected_cosine(steerer) -> float | None:
    if isinstance(steerer, RetrieveThenSteerAdapter):
        values = []
        for plan in steerer.plan_log:
            top = plan.get("top10_cosine") or []
            if top:
                values.append(float(top[0]))
        return _mean(values)
    plans = _plans(steerer)
    return _mean([float(row["selected_cosine"]) for row in plans if row.get("selected_cosine") is not None])


def _eval_path(condition: str, task: str) -> Path:
    return _output() / "eval" / condition.replace("+", "_") / f"{task}.jsonl"


def _bank_path(task: str) -> Path:
    return _output() / "banks" / f"{task}.npz"


def _acquisition_path(task: str) -> Path:
    return _output() / "acquisition" / f"{task}.jsonl"


def _reference_e50(task: str) -> dict:
    path = candidate_eval_path(METHOD, task)
    if not path.exists():
        return {"n_episodes": 0, "n_success": 0, "success_rate": 0.0}
    return _rate(read_jsonl(path))


def write_report(held_out: list[str]) -> Path:
    output = _output()
    lines = [
        "# Holdout PCA-8 closed-loop continual learning",
        "",
        f"Frozen SmolVLA and frozen 40-task PCA-{DEFAULT_PROJECTION_WIDTH} projection. "
        "No compressor. Target-task memory only. "
        f"Steering method `{METHOD}` "
        "(ours = default intention_k3 velocity mix; t01 = same with gamma=0 at t≤0.1; "
        "rts = cosine top-10 + DTW elite + t0=0.6, not a published VLAC reproduction). "
        "Replan 20. Starts from nested "
        f"expert E{EXPERT_SIZE} (seed 0) and inserts successful autonomous 50-step "
        "replan-span windows. No eviction. Baseline is unsteered replan-20 (Base A20). "
        f"E50 is that method's nested expert PCA-{DEFAULT_PROJECTION_WIDTH} eval (100 online_eval).",
        "",
        "| Task | Tier | Base A20 | E10 | E50 | E10+A50 | E10+A100 | Attempts to A50 | Attempts to A100 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    summary_rows = []
    for task in held_out:
        base = _base_a20(task)
        e10 = _rate(read_jsonl(_eval_path("E10", task))) if _eval_path("E10", task).exists() else {
            "n_episodes": 0,
            "n_success": 0,
            "success_rate": 0.0,
        }
        e50 = _reference_e50(task)
        a50 = _rate(read_jsonl(_eval_path("E10+A50", task))) if _eval_path("E10+A50", task).exists() else {
            "n_episodes": 0,
            "n_success": 0,
            "success_rate": 0.0,
        }
        a100 = _rate(read_jsonl(_eval_path("E10+A100", task))) if _eval_path("E10+A100", task).exists() else {
            "n_episodes": 0,
            "n_success": 0,
            "success_rate": 0.0,
        }
        acquisition = read_jsonl(_acquisition_path(task)) if _acquisition_path(task).exists() else []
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
            f"| `{task}` | {tier_of(task)} | {cell(base)} | {cell(e10)} | {cell(e50)} | "
            f"{cell(a50)} | {cell(a100)} | {to50 if to50 is not None else '—'} | {to100 if to100 is not None else '—'} |"
        )
    complete = bool(summary_rows) and all(
        row["E10"]["n_episodes"] == EVAL_EPISODES
        and row["E10+A50"]["n_episodes"] == EVAL_EPISODES
        and row["E10+A100"]["n_episodes"] == EVAL_EPISODES
        for row in summary_rows
    )

    def macro(key: str) -> float | None:
        rates = [row[key]["success_rate"] for row in summary_rows if row[key]["n_episodes"]]
        if len(rates) != len(summary_rows):
            return None
        return sum(rates) / len(rates)

    if summary_rows:
        lines.append("")
        parts = []
        for key, label in (
            ("base_a20", "Base A20"),
            ("E10", "E10"),
            ("E50", "E50"),
            ("E10+A50", "E10+A50"),
            ("E10+A100", "E10+A100"),
        ):
            value = macro(key)
            if value is not None:
                parts.append(f"{label} {value:.3f}")
        if parts:
            lines.append("Macro: " + ", ".join(parts) + ".")
            lines.append("")
    report = reports_dir() / "general_task_benchmark" / f"holdout10_pca8_continual_{METHOD}.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n")
    (output / "summary.json").write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "encoder": ENCODER,
                "method": METHOD,
                "complete": complete,
                "replan": REPLAN_INTERVAL,
                "chunk_size": CHUNK,
                "steer_steps": STEER_STEPS,
                "candidates": CANDIDATES,
                "memory_scale": MEMORY_SCALE,
                "acquisition_seed": ACQUISITION_SEED,
                "embedding_dim": DEFAULT_PROJECTION_WIDTH,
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
    bank: DynamicMemoryBank,
    rates: dict[str, float],
    online_ids: list[str],
    manifest: dict,
) -> None:
    path = _eval_path(condition, task)
    finished = _complete(path, online_ids)
    if finished is not None:
        print(f"skip eval {condition} {task}", flush=True)
        return
    view = _steerer_bank(bank.as_bank(), expert_only=condition == "E10")
    done = {row["episode_id"] for row in (read_jsonl(path) if path.exists() else [])}
    for episode_id in online_ids:
        if episode_id in done:
            continue
        record = manifest["episodes"][episode_id]
        steerer = _make_steerer(runtime, view, rates[task], METHOD)
        if not isinstance(steerer, (RetrievedActionSteerer, RetrieveThenSteerAdapter)):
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
            cosine = _mean_selected_cosine(steerer)
        finally:
            steerer.uninstall()
        stored = {
            "protocol": PROTOCOL,
            "condition": condition,
            "method": METHOD,
            "encoder": ENCODER,
            "task": task,
            "episode_id": episode_id,
            "seed": int(record["seed"]),
            "success": bool(episode["success"]),
            "n_steps": int(episode["n_steps"]),
            "n_memory_episodes": len(set(view["episode_id"])),
            "n_memory_windows": len(view["episode_id"]),
            "embedding_dim": DEFAULT_PROJECTION_WIDTH,
            "n_steered_chunks": steerer.n_chunks,
            "mean_selected_cosine": cosine,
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
    bank: DynamicMemoryBank,
    rates: dict[str, float],
    candidate: str,
    manifest: dict,
    signature: str,
) -> dict:
    record = manifest["episodes"][candidate]
    view = _steerer_bank(bank.as_bank())
    steerer = _make_steerer(runtime, view, rates[task], METHOD)
    recorder = None
    if not isinstance(steerer, RetrieveThenSteerAdapter):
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
        if isinstance(steerer, RetrieveThenSteerAdapter):
            plan_actions = [_squeeze_plan(chunk) for chunk in steerer.executed_actions]
            queries = torch.stack(steerer.query_embeddings, dim=0)
        else:
            plan_actions = [_squeeze_plan(plan["actions"]) for plan in steerer.plan_log]
            queries = recorder.stacked()
        n_windows = 0
        if episode["success"]:
            windows = replan_span_windows(
                plan_actions,
                queries,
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
        if recorder is not None:
            recorder.uninstall()
        steerer.uninstall()
    return {
        "protocol": PROTOCOL,
        "method": METHOD,
        "encoder": ENCODER,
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
        "embedding_dim": DEFAULT_PROJECTION_WIDTH,
    }


def _load_or_seed_bank(task: str, expert: dict, signature: str, online_ids: list[str]) -> DynamicMemoryBank:
    path = _bank_path(task)
    if path.exists():
        bank = DynamicMemoryBank.load(path)
        bank.assert_ema_frozen()
        bank.assert_no_evaluation_episodes()
        if bank.ema_mean is not None:
            raise SystemExit(f"{task} loaded a compressor-centered bank")
        if bank.embedding_dim != DEFAULT_PROJECTION_WIDTH:
            raise SystemExit(f"{task} bank dim {bank.embedding_dim} != {DEFAULT_PROJECTION_WIDTH}")
        return bank
    bank = _seed_expert_bank(task, expert, signature, online_ids)
    bank.save(path)
    return bank


def run_task(
    task: str,
    *,
    runtime,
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
    pool = load_bank(holdout_root() / "banks" / task / "m300.npz")
    expert_ids = _expert_ids(pool)
    assert_episode_roles_disjoint(expert_ids, online_ids)
    expert = _expert_pca_bank(task, pool, expert_ids, manifest)
    if len(set(expert["episode_id"])) != EXPERT_SIZE:
        raise SystemExit(f"{task} expert bank has {len(set(expert['episode_id']))} ids")
    signature = _signature(runtime)
    bank = _load_or_seed_bank(task, expert, signature, online_ids)
    if evaluate:
        _evaluate(task, "E10", runtime, bank, rates, online_ids, manifest)
        write_report(held_out)

    candidates = _acquisition_ids(manifest, expert_ids, online_ids, max_attempts)
    log_path = _acquisition_path(task)
    recorded = read_jsonl(log_path) if log_path.exists() else []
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
            _evaluate(task, condition, runtime, bank, rates, online_ids, manifest)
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
        row = _acquire_one(task, runtime, bank, rates, candidate, manifest, signature)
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
                _evaluate(task, "E10+A50", runtime, bank, rates, online_ids, manifest)
                write_report(held_out)
            if auto == TARGET_AUTO:
                _evaluate(task, "E10+A100", runtime, bank, rates, online_ids, manifest)
                write_report(held_out)
    print(
        f"{task} autonomous={_autonomous_count(bank)} attempts={len(read_jsonl(log_path) if log_path.exists() else [])}",
        flush=True,
    )


def validate_projection() -> None:
    path = _pca_path(DEFAULT_PROJECTION_WIDTH)
    if not path.exists():
        raise SystemExit(f"missing PCA-{DEFAULT_PROJECTION_WIDTH} fit {path}")
    projection = load_pca(path)
    if int(projection["n_components"]) != DEFAULT_PROJECTION_WIDTH or bool(projection.get("whiten")):
        raise SystemExit(f"{path} is not an unwhitened {DEFAULT_PROJECTION_WIDTH}-D PCA")
    if DEFAULT_PROJECTION_WIDTH != 8:
        raise SystemExit("default projection is not PCA-8")
    print(f"HOLDOUT10_PCA8_CONTINUAL_VALIDATE_OK {path}", flush=True)


def main() -> int:
    _silence_rollout_progress()
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--skip-smoke", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS)
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--method", choices=METHODS, default=None)
    parser.add_argument("--select-best", action="store_true")
    args = parser.parse_args()
    apply_default_env()
    global METHOD
    held_out = _held_out()
    macros = None
    if args.select_best and args.method:
        raise SystemExit("pass --select-best or --method, not both")
    if args.select_best:
        macros = load_steering_macros(held_out)
        METHOD = select_best_steering(macros)
        print(f"SELECT_BEST method={METHOD} macros={macros}", flush=True)
    elif args.method:
        METHOD = args.method
    output = _output()
    output.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        write_report(held_out)
        return 0
    validate_projection()
    if args.validate_only:
        return 0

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
                "method": METHOD,
                "e50_macros": macros,
                "encoder": ENCODER,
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
                "pca": str(_pca_path(DEFAULT_PROJECTION_WIDTH)),
                "compressor": None,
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
        print("HOLDOUT10_PCA8_CONTINUAL_SMOKE_DONE", flush=True)
        write_report(held_out)
    if args.smoke_only:
        return 0
    _run(full_tasks, TARGET_AUTO, True, "FULL")
    write_report(held_out)
    print("HOLDOUT10_PCA8_CONTINUAL_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
