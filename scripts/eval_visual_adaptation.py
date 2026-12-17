#!/usr/bin/env python3
"""Online adaptation under the three unseen object colors.

Tasks, colors, checkpoints, and seeds come from
``robot_memory.visual_adaptation``. The five tasks were fixed from the frozen
roster before the robustness screen. Push-wall is not included, and screen
success is not used to drop or reorder anything.

PCA-8 is the default for our method. The one 960-dimensional repeat is
Ours-Continual. RTS stays the frozen calibrated 960-D configuration. RTS
admits a target episode only after a verified success, the same rule as our
method. The frozen gate is not retuned.

Checkpoints are attempted episodes: 0, 5, 10, 25, 50, and 100. Evaluation
uses the same 30 ``online_eval`` episodes as the screen, frozen memory, and
never writes those trajectories into the bank. Checkpoint 0 at seed 0 is
copied from the screen. The success threshold for "attempts required" is 0.5,
fixed before these rollouts.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.continual import (  # noqa: E402
    REPLAN_INTERVAL,
    DynamicMemoryBank,
    assert_episode_roles_disjoint,
    materialize_condition,
    normalization_signature,
    replan_span_windows,
)
from robot_memory.features import load_episode_arrays  # noqa: E402
from robot_memory.general_benchmark import append_unique_jsonl, read_jsonl  # noqa: E402
from robot_memory.linear_projections import apply_pca, load_pca  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.memory_bank import load_bank, pooled_last_h_matrix, projected_hidden_bank, save_bank  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.policy_runtime import action_norm_signature, load_runtime  # noqa: E402
from robot_memory.rts_steering import RetrieveThenSteerAdapter  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from robot_memory.visual_adaptation import (  # noqa: E402
    ADAPTING,
    ATTEMPTS,
    CAPACITY,
    CHECKPOINTS,
    EVICTION,
    EVAL_EPISODES,
    FROZEN,
    METHODS,
    OBJECT_COLORS,
    PCA_METHODS,
    REPEAT_960,
    SEEDS,
    SUCCESS_THRESHOLD,
    TASKS,
    acquisition_sequence,
    adapting,
    attempts_to_threshold,
    learning_curve_auc,
    memory_occupancy,
    representation,
    seeded_source_ids,
    source_ids_removed,
)
from robot_memory.visual_shift import (  # noqa: E402
    PersistentAppearance,
    image_change,
    refresh_renderer,
    visual_conditions,
)
from eval_cross_task_smoothness import _silence_rollout_progress  # noqa: E402
from eval_ema_holdout10_e50_full_h import _make_full_h_steerer  # noqa: E402
from eval_ema_intention_m50 import CHUNK  # noqa: E402
from eval_holdout10_fixed_memory import (  # noqa: E402
    PRIMARY_SIZE,
    _as_numpy,
    _assert_seed0_matches_published,
    _l2_key,
    _nested,
    _rates,
    load_frozen_config,
)
from eval_holdout10_representation_ablation import _make_projected_steerer  # noqa: E402
from eval_kv_steering import _rollout  # noqa: E402
from eval_schedule_grid import _complete  # noqa: E402
from eval_visual_robustness import _bind, _log_path as _screen_log, _online_ids as _screen_online  # noqa: E402
from run_ema_compressor_task_holdout import holdout_root  # noqa: E402

PROTOCOL = "visual-adaptation-object-color"
EXPERT_SIZE = 50
SCREEN_REUSE = {
    "base": "base",
    "ours_frozen": "ours_pca8",
    "ours_continual": "ours_pca8",
    "ours_target_only": "base",
    "rts_frozen": "rts_calibrated",
    "rts_continual": "rts_calibrated",
    REPEAT_960: "ours_960d",
}
LABELS = {
    "base": "Base",
    "ours_frozen": "Ours-Frozen",
    "ours_continual": "Ours-Continual",
    "ours_target_only": "Ours-TargetOnly",
    "rts_frozen": "RTS-Frozen",
    "rts_continual": "RTS-Continual",
    REPEAT_960: "Ours-Continual-960D",
}
SELECTION = {
    "plate-slide-v3": "medium, slide; first holdout task in the frozen medium roster",
    "handle-pull-v3": "hard, pull; first holdout task in the frozen hard roster",
    "reach-v3": "very hard, reach; the only holdout task in the frozen very-hard roster",
    "sweep-into-v3": "medium, sweep; next holdout task with a new manipulation family",
    "drawer-open-v3": "medium, drawer; next holdout task with a new manipulation family",
}


def _output() -> Path:
    return results_dir() / "general_task_benchmark" / "visual_adaptation"


def _attempt_path(condition: str, method: str, seed: int, task: str) -> Path:
    return _output() / "logs" / "attempts" / condition / method / f"s{seed}" / f"{task}.jsonl"


def _eval_path(condition: str, method: str, seed: int, checkpoint: int, task: str) -> Path:
    return _output() / "logs" / "eval" / condition / method / f"s{seed}" / f"a{checkpoint}" / f"{task}.jsonl"


def _dynamic_bank_path(condition: str, method: str, seed: int, task: str) -> Path:
    return _output() / "banks" / "dynamic" / condition / method / f"s{seed}" / f"{task}.npz"


def _source_bank_path(task: str, seed: int, kind: str) -> Path:
    return _output() / "banks" / "source" / f"{task}_s{seed}_{kind}.npz"


def _sequence_path(task: str, seed: int) -> Path:
    return _output() / "sequences" / f"{task}_s{seed}.json"


def _published_source(task: str, kind: str) -> Path:
    if kind == "pca8":
        return (
            results_dir()
            / "general_task_benchmark"
            / "holdout10_representation_ablation"
            / "banks"
            / "pca8"
            / f"{task}_e50.npz"
        )
    if kind == "full_h":
        return holdout_root() / "e50_full_h" / "banks" / f"{task}_e50.npz"
    raise ValueError(kind)


def _acquire_lock() -> None:
    lock = _output() / "run.lock"
    _output().mkdir(parents=True, exist_ok=True)
    if lock.exists():
        text = lock.read_text().strip()
        pid = int(text) if text.isdigit() else None
        if pid is not None:
            try:
                os.kill(pid, 0)
            except OSError:
                pid = None
            else:
                raise SystemExit(f"visual adaptation is already running as pid {pid}")
    lock.write_text(str(os.getpid()))


def _release_lock() -> None:
    lock = _output() / "run.lock"
    if lock.exists() and lock.read_text().strip() == str(os.getpid()):
        lock.unlink()


def _conditions_for_task(task: str) -> list[str]:
    from lerobot.envs.metaworld import MetaworldEnv

    env = MetaworldEnv(task=task, obs_type="pixels_agent_pos", render_mode="rgb_array")
    try:
        env.reset(seed=0)
        return visual_conditions(env._env.model)
    finally:
        env.close()


def _object_colors(task: str) -> list[str]:
    available = _conditions_for_task(task)
    colors = [condition for condition in available if condition.startswith("object_")]
    if len(colors) != 3:
        raise SystemExit(f"{task} object colors are {colors}, expected three unseen colors")
    if tuple(colors) != OBJECT_COLORS:
        print(f"{task} unseen object colors are {colors}", flush=True)
    return colors


def _assert_camera(runtime, edit: PersistentAppearance, task: str, condition: str) -> None:
    from lerobot.envs.utils import NEW_ROLLOUT_OPTION

    runtime["env"]._visual_original_reset(seed=[0], options={NEW_ROLLOUT_OPTION: True})
    refresh_renderer(runtime["env"])
    edit.condition = "original"
    clean = edit.apply(runtime["env"])
    edit.condition = condition
    painted = edit.apply(runtime["env"])
    change = image_change(clean, painted)
    if change["mean_abs"] < 0.001:
        runtime["env"]._visual_original_reset(seed=[0], options={NEW_ROLLOUT_OPTION: True})
        refresh_renderer(runtime["env"])
        edit.condition = "original"
        clean = edit.apply(runtime["env"])
        edit.condition = condition
        painted = edit.apply(runtime["env"])
        change = image_change(clean, painted)
    if change["mean_abs"] < 0.001:
        raise SystemExit(f"{task} {condition} is not on the policy camera: {change}")
    print(f"{task} {condition} camera mean_abs={change['mean_abs']:.3f}", flush=True)


def _fingerprint_version(record: dict, manifest: dict) -> int:
    return int(record.get("fingerprint_version") or manifest.get("fingerprint_version") or 1)


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _aligned_max(built: torch.Tensor, bank: dict, reference: dict) -> float:
    stamps = reference["timestep"]
    if hasattr(stamps, "tolist"):
        stamps = stamps.tolist()
    bank_stamps = bank["timestep"]
    if hasattr(bank_stamps, "tolist"):
        bank_stamps = bank_stamps.tolist()
    index = {(str(episode), int(stamp)): row for row, (episode, stamp) in enumerate(zip(bank["episode_id"], bank_stamps))}
    order = [index[(str(episode), int(stamp))] for episode, stamp in zip(reference["episode_id"], stamps)]
    stored = bank["z"].float()[order]
    return float((built.float() - stored).abs().max())


def _check_seed0_builder(task: str, pool: dict, expert_ids: list[str], projection: dict) -> None:
    reference = materialize_condition(pool, expert_ids)
    episodes = {
        episode_id: load_episode_arrays(dataset_dir_for(task), episode_id, "features_last_h")
        for episode_id in expert_ids
    }
    hidden = pooled_last_h_matrix(reference, episodes)
    full = torch.nn.functional.normalize(hidden, dim=-1)
    pca = apply_pca(hidden, projection)
    pca_bank = load_bank(_published_source(task, "pca8"))
    full_bank = load_bank(_published_source(task, "full_h"))
    pca_error = _aligned_max(pca, pca_bank, reference)
    full_error = _aligned_max(full, full_bank, reference)
    if pca_error > 1e-3 or full_error > 1e-3:
        raise SystemExit(f"{task} seed-0 rebuild differs from the published banks: pca {pca_error} full {full_error}")
    print(f"{task} seed-0 keys match published banks (pca {pca_error:.3e}, full {full_error:.3e})", flush=True)


def _source_arrays(task: str, pool: dict, expert_ids: list[str], manifest: dict, projection: dict, seed: int, kind: str) -> dict:
    if seed == 0:
        bank = load_bank(_published_source(task, kind))
    else:
        path = _source_bank_path(task, seed, kind)
        if path.exists():
            bank = load_bank(path)
        else:
            reference = materialize_condition(pool, expert_ids)
            episodes = {
                episode_id: load_episode_arrays(dataset_dir_for(task), episode_id, "features_last_h")
                for episode_id in expert_ids
            }
            hidden = pooled_last_h_matrix(reference, episodes)
            encoded = torch.nn.functional.normalize(hidden, dim=-1) if kind == "full_h" else apply_pca(hidden, projection)
            arrays = projected_hidden_bank(reference, encoded)
            arrays["task_id"] = list(reference.get("task_id") or [task] * len(arrays["episode_id"]))
            save_bank(
                path,
                arrays,
                {"name": f"{task}_s{seed}_{kind}", "encoder": kind, "acquisition_seed": seed, "built_from": "frozen projection"},
                manifest=manifest,
            )
            bank = load_bank(path)
            print(f"wrote {path}", flush=True)
    width = 8 if kind == "pca8" else 960
    if set(bank["episode_id"]) != set(expert_ids) or int(bank["z"].shape[-1]) != width:
        raise SystemExit(f"{task} seed {seed} {kind} bank is not {EXPERT_SIZE} episodes of width {width}")
    if not bank.get("task_id"):
        bank["task_id"] = [task] * len(bank["episode_id"])
    return bank


def _shared_sequence(task: str, manifest: dict, expert_ids: list[str], online_ids: list[str], seed: int) -> list[str]:
    pool_ids = [str(episode_id) for episode_id in manifest["roles"]["memory_pool"]]
    if not set(expert_ids) <= set(pool_ids):
        raise SystemExit(f"{task} seed {seed} expert episodes are outside memory_pool")
    blocked = set(expert_ids) | set(online_ids)
    sequence = acquisition_sequence(pool_ids, blocked, seed, ATTEMPTS)
    path = _sequence_path(task, seed)
    payload = {
        "task": task,
        "acquisition_seed": seed,
        "episode_ids": sequence,
        "n_blocked_expert": len(set(expert_ids)),
        "n_blocked_eval": len(set(online_ids)),
    }
    if path.exists():
        stored = json.loads(path.read_text())
        if stored.get("episode_ids") != sequence:
            raise SystemExit(f"{path} does not match the seeded acquisition sequence")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + "\n")
    assert_episode_roles_disjoint(expert_ids, online_ids)
    assert_episode_roles_disjoint(sequence, online_ids)
    if set(sequence) & set(expert_ids):
        raise SystemExit(f"{task} seed {seed} acquisition sequence includes an expert episode")
    return sequence


def _signature(runtime) -> str:
    stats = action_norm_signature(runtime["normalizer"])
    return normalization_signature(stats["mean"][:4], stats["std"][:4])


def _occupancy(bank: DynamicMemoryBank, source_ids: set[str]) -> dict[str, int]:
    rows = []
    seen: set[str] = set()
    for row in bank._rows:
        episode_id = str(row["source_episode"])
        if episode_id in seen:
            continue
        seen.add(episode_id)
        rows.append((episode_id, str(row["acquisition_policy"])))
    return memory_occupancy(rows, source_ids)


def _seed_dynamic_bank(task: str, arrays: dict | None, signature: str, online_ids: list[str], width: int) -> DynamicMemoryBank:
    bank = DynamicMemoryBank(
        ema_mean=None,
        normalization_signature=signature,
        embedding_dim=width,
        chunk_size=CHUNK,
    )
    bank.set_frontier((task,), stage=1)
    bank.forbid_episodes(online_ids)
    if arrays is None:
        return bank
    grouped: dict[str, list[int]] = {}
    for index, episode_id in enumerate(arrays["episode_id"]):
        grouped.setdefault(str(episode_id), []).append(index)
    stamps = arrays["timestep"]
    if hasattr(stamps, "tolist"):
        stamps = stamps.tolist()
    for episode_id, rows in grouped.items():
        windows = []
        for row in rows:
            stamp = int(stamps[row])
            windows.append(
                {
                    "timestep": stamp,
                    "observation_time": stamp,
                    "z": arrays["z"][row],
                    "action_chunk": arrays["action_chunk"][row],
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
    if len(bank.episodes()) != EXPERT_SIZE:
        raise SystemExit(f"{task} expert seed stored {len(bank.episodes())} episodes")
    return bank


def _load_dynamic_bank(
    path: Path,
    task: str,
    arrays: dict | None,
    signature: str,
    online_ids: list[str],
    width: int,
    attempts: list[dict],
) -> DynamicMemoryBank:
    if not path.exists():
        if attempts:
            raise SystemExit(f"{path} is missing but the attempt log already has {len(attempts)} rows")
        bank = _seed_dynamic_bank(task, arrays, signature, online_ids, width)
        bank.save(path)
        return bank
    bank = DynamicMemoryBank.load(path)
    bank.forbid_episodes(online_ids)
    if bank.normalization_signature != signature:
        raise SystemExit(f"{path} action normalization does not match the runtime")
    if bank.embedding_dim != width or bank.ema_mean is not None:
        raise SystemExit(f"{path} is not a {width}-D bank without a compressor mean")
    stored_target = [episode for _task, episode, policy in _policies(bank) if policy == "memory"]
    successes = [row["episode_id"] for row in attempts if row["success"]]
    if set(stored_target) != set(successes) or len(stored_target) != len(successes):
        raise SystemExit(f"{path} target episodes do not match the attempt log")
    stored_source = {episode for _task, episode, policy in _policies(bank) if policy == "expert"}
    seeded = seeded_source_ids(None if arrays is None else arrays["episode_id"])
    if not stored_source <= seeded:
        raise SystemExit(f"{path} has expert episodes that were not seeded")
    evicted = set(source_ids_removed(seeded, stored_source, seeded))
    logged = {episode for row in attempts for episode in row.get("source_episodes_evicted", [])}
    if evicted != logged:
        raise SystemExit(f"{path} source evictions do not match the attempt log")
    return bank


def _policies(bank: DynamicMemoryBank) -> list[tuple[str, str, str]]:
    seen: dict[tuple[str, str], str] = {}
    for row in bank._rows:
        key = (str(row["source_task"]), str(row["source_episode"]))
        seen.setdefault(key, str(row["acquisition_policy"]))
    return [(task, episode, policy) for (task, episode), policy in seen.items()]


def _squeeze_plan(actions: torch.Tensor) -> torch.Tensor:
    tensor = actions.detach().float().cpu()
    if tensor.ndim == 3 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim != 2:
        raise RuntimeError(f"executed plan must be (time, dim), got {tuple(tensor.shape)}")
    return tensor


class _QueryRecorder:
    def __init__(self, retriever, width: int) -> None:
        self.retriever = retriever
        self.width = int(width)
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
        if int(stacked.shape[-1]) != self.width:
            raise RuntimeError(f"query embeddings are {tuple(stacked.shape)}, expected width {self.width}")
        return stacked


def _empty_query_rollout(runtime, record, manifest, task: str, kind: str, transform):
    """Record retrieval keys while the unsteered policy acts.

    The extra prefix pass is used only while the bank is empty, and its
    random state is restored so the actions stay the base actions.
    """
    model = runtime["policy"].model
    original = model.sample_actions
    plans: list[torch.Tensor] = []
    queries: list[torch.Tensor] = []

    def sample(*args, **kwargs):
        actions = original(*args, **kwargs)
        cpu_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
        try:
            from robot_memory.kv_cache import pooled_prefix_output

            _cache, _mask, pooled = pooled_prefix_output(model, *args[:5])
            embedding = torch.nn.functional.normalize(pooled.float(), dim=-1) if kind == "full_h" else transform(pooled.float())
            queries.append(embedding[0].detach().float().cpu().reshape(-1).clone())
        finally:
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state(cuda_state)
        plans.append(_squeeze_plan(actions))
        return actions

    model.sample_actions = sample
    try:
        episode = _rollout(
            runtime,
            int(record["seed"]),
            int(record["seed"]),
            None,
            expected_fingerprint=str(record["config_fingerprint"]),
            fingerprint_version=_fingerprint_version(record, manifest),
            task=task,
        )
    finally:
        model.sample_actions = original
    width = 960 if kind == "full_h" else 8
    if queries and int(queries[0].numel()) != width:
        raise SystemExit(f"{task} empty-bank query width is {queries[0].numel()}, expected {width}")
    return episode, plans, queries


def _ours_retrieval(plan_log: list[dict], source_ids: set[str]) -> dict:
    source = 0
    target = 0
    cosines: list[float] = []
    interventions = 0
    for plan in plan_log:
        diagnostics = plan.get("diagnostics") or {}
        if plan.get("memory_active"):
            interventions += 1
        episode_id = diagnostics.get("selected_episode_id")
        if episode_id is not None:
            if str(episode_id) in source_ids:
                source += 1
            else:
                target += 1
        cosine = diagnostics.get("top1_cosine", diagnostics.get("selected_cosine"))
        if cosine is not None:
            cosines.append(float(cosine))
    if interventions and source + target == 0:
        raise SystemExit("intention retrieval did not name a source episode")
    return {
        "n_replans": len(plan_log),
        "n_injections": interventions,
        "n_fallbacks": len(plan_log) - interventions,
        "n_source_retrievals": source,
        "n_target_retrievals": target,
        "mean_top1_cosine": _mean(cosines),
    }


def _rts_retrieval(notes: list[dict], episode_ids: list[str], source_ids: set[str]) -> dict:
    source = 0
    target = 0
    cosines: list[float] = []
    injections = 0
    for note in notes:
        if note["top1_cosine"] is not None:
            cosines.append(float(note["top1_cosine"]))
        if not note["injected"]:
            continue
        injections += 1
        if not note["kept_index"]:
            raise SystemExit("an RTS injection has no retrieved window")
        for index in note["kept_index"]:
            episode_id = episode_ids[int(index)]
            if episode_id in source_ids:
                source += 1
            else:
                target += 1
    return {
        "n_replans": len(notes),
        "n_injections": injections,
        "n_fallbacks": len(notes) - injections,
        "n_source_retrievals": source,
        "n_target_retrievals": target,
        "mean_top1_cosine": _mean(cosines),
    }


def _rollout_rts(runtime, record, manifest, task: str, arrays: dict, frozen: dict, source_ids: set[str]):
    import robot_memory.rts_steering as rts_module

    notes: list[dict] = []
    original = rts_module.plan_gated_action

    def wrapped(query, keys, actions, *, config):
        prior, diagnostics = original(query, keys, actions, config=config)
        kept = diagnostics.get("kept_shortlist_index")
        notes.append(
            {
                "injected": not bool(diagnostics.get("rejected")),
                "top1_cosine": None if diagnostics.get("top1_cosine") is None else float(diagnostics["top1_cosine"]),
                "kept_index": [] if kept is None else [int(value) for value in np.asarray(kept).tolist()],
            }
        )
        return prior, diagnostics

    rts_module.plan_gated_action = wrapped
    adapter = RetrieveThenSteerAdapter(
        runtime["policy"],
        _as_numpy(arrays["z"]),
        _as_numpy(arrays["action_chunk"]),
        key_transform=_l2_key,
        episode_ids=list(arrays["episode_id"]),
        timesteps=[int(value) for value in _as_numpy(arrays["timestep"]).tolist()],
        t0=float(frozen["t0"]),
        num_steps=int(frozen["num_steps"]),
        config=dict(frozen),
        published_gate=True,
    )
    adapter.install()
    try:
        episode = _rollout(
            runtime,
            int(record["seed"]),
            int(record["seed"]),
            None,
            expected_fingerprint=str(record["config_fingerprint"]),
            fingerprint_version=_fingerprint_version(record, manifest),
            task=task,
        )
        plans = [_squeeze_plan(chunk) for chunk in adapter.executed_actions]
        queries = [embedding.detach().float().cpu().reshape(-1).clone() for embedding in adapter.query_embeddings]
    finally:
        adapter.uninstall()
        rts_module.plan_gated_action = original
    if len(notes) != len(queries):
        raise SystemExit(f"{task} RTS notes {len(notes)} do not match queries {len(queries)}")
    return episode, _rts_retrieval(notes, adapter.episode_ids, source_ids), plans, queries


def _rollout_ours(runtime, record, manifest, task: str, arrays: dict, rate: float, transform, kind: str, source_ids: set[str]):
    if kind == "full_h":
        steerer = _make_full_h_steerer(runtime, arrays, rate)
        if steerer.encoder != "full_h" or steerer.compressor is not None:
            raise SystemExit(f"{task} 960-D steerer changed")
        width = 960
    else:
        steerer = _make_projected_steerer(runtime, arrays, rate, transform, exponent="adaptive")
        if steerer.encoder != "projected_h" or steerer.compressor is not None:
            raise SystemExit(f"{task} PCA-8 steerer changed")
        width = 8
    recorder = _QueryRecorder(steerer.retriever, width)
    steerer.install()
    try:
        episode = _rollout(
            runtime,
            int(record["seed"]),
            int(record["seed"]),
            None,
            expected_fingerprint=str(record["config_fingerprint"]),
            fingerprint_version=_fingerprint_version(record, manifest),
            task=task,
        )
        plans = [_squeeze_plan(plan["actions"]) for plan in steerer.plan_log]
        queries = recorder.stacked()
        stats = _ours_retrieval(list(steerer.plan_log), source_ids)
    finally:
        recorder.uninstall()
        steerer.uninstall()
    return episode, stats, plans, [queries[index] for index in range(queries.shape[0])]


def _plain_rollout(runtime, record, manifest, task: str) -> dict:
    return _rollout(
        runtime,
        int(record["seed"]),
        int(record["seed"]),
        None,
        expected_fingerprint=str(record["config_fingerprint"]),
        fingerprint_version=_fingerprint_version(record, manifest),
        task=task,
    )


def _insert_success(bank: DynamicMemoryBank, task: str, episode_id: str, signature: str, plans, queries, n_steps: int, seed: int, source_ids: set[str]) -> tuple[list[str], int]:
    if len(plans) != len(queries):
        raise SystemExit(f"{episode_id} has {len(plans)} plans and {len(queries)} queries")
    windows = replan_span_windows(
        plans,
        torch.stack(queries, dim=0),
        int(n_steps),
        chunk_size=CHUNK,
        replan=REPLAN_INTERVAL,
    )
    before = {episode for _task, episode in bank.episodes()}
    added = bank.add_windows(
        windows,
        success=True,
        episode={
            "success": True,
            "source_task": task,
            "source_episode": episode_id,
            "acquisition_stage": 1,
            "acquisition_policy": "memory",
            "normalization_signature": signature,
            "action_representation": "raw_normalized",
            "parent_memory_ids": [],
        },
    )
    if added < 1:
        raise SystemExit(f"{episode_id} succeeded but stored no windows")
    bank.evict(CAPACITY, EVICTION, seed=seed)
    after = {episode for _task, episode in bank.episodes()}
    return source_ids_removed(before, after, source_ids), added


def _reuse_checkpoint0(condition: str, method: str, seed: int, task: str, online_ids: list[str], source_count: int) -> bool:
    if 0 not in CHECKPOINTS:
        return False
    if method not in SCREEN_REUSE:
        return False
    if method not in {"base", "ours_target_only"} and seed != 0:
        return False
    path = _eval_path(condition, method, seed, 0, task)
    if _complete(path, online_ids) is not None:
        return True
    screen = _screen_log(condition, SCREEN_REUSE[method], task)
    rows = _complete(screen, online_ids)
    if rows is None:
        raise SystemExit(f"missing screen log for checkpoint 0: {screen}")
    for row in rows:
        stored = {
            "protocol": PROTOCOL,
            "method": method,
            "condition": condition,
            "task": task,
            "acquisition_seed": seed,
            "checkpoint": 0,
            "episode_id": row["episode_id"],
            "env_seed": row["seed"],
            "success": bool(row["success"]),
            "n_steps": int(row["n_steps"]),
            "n_source": 0 if method in {"base", "ours_target_only"} else source_count,
            "n_target": 0,
            "n_replans": row.get("n_replans"),
            "n_source_retrievals": None,
            "n_target_retrievals": None,
            "mean_top1_cosine": row.get("mean_top1_cosine"),
            "n_injections": row.get("n_injections"),
            "n_fallbacks": row.get("n_fallbacks"),
            "embedding_dim": row.get("embedding_dim", 0 if method in {"base", "ours_target_only"} else None),
            "reused_from": str(screen),
            "wall_seconds": row.get("wall_seconds"),
        }
        append_unique_jsonl(path, stored, "episode_id")
    if _complete(path, online_ids) is None:
        raise SystemExit(f"{path} did not receive the screen rows")
    print(f"reused checkpoint 0 {condition} {method} s{seed} {task} from {screen}", flush=True)
    return True


def _eval_checkpoint(
    runtime,
    edit: PersistentAppearance,
    condition: str,
    method: str,
    seed: int,
    checkpoint: int,
    task: str,
    manifest: dict,
    online_ids: list[str],
    arrays: dict | None,
    source_ids: set[str],
    rates: dict,
    frozen: dict,
    transform,
    occupancy: dict[str, int],
) -> None:
    edit.condition = condition
    path = _eval_path(condition, method, seed, checkpoint, task)
    done = {row["episode_id"] for row in (read_jsonl(path) if path.exists() else [])}
    kind = representation(method)
    for episode_id in online_ids:
        if episode_id in done:
            continue
        record = manifest["episodes"][episode_id]
        started = time.perf_counter()
        if method == "base" or arrays is None or len(arrays["episode_id"]) == 0:
            episode = _plain_rollout(runtime, record, manifest, task)
            stats = {
                "n_replans": None,
                "n_injections": None,
                "n_fallbacks": None,
                "n_source_retrievals": 0,
                "n_target_retrievals": 0,
                "mean_top1_cosine": None,
            }
            width = 0
        elif method.startswith("rts_"):
            episode, stats, _plans_out, _queries = _rollout_rts(runtime, record, manifest, task, arrays, frozen, source_ids)
            width = 960
        else:
            episode, stats, _plans_out, _queries = _rollout_ours(
                runtime, record, manifest, task, arrays, rates[task], transform, kind or "pca8", source_ids
            )
            width = 960 if kind == "full_h" else 8
        stored = {
            "protocol": PROTOCOL,
            "method": method,
            "condition": condition,
            "task": task,
            "acquisition_seed": seed,
            "checkpoint": checkpoint,
            "episode_id": episode_id,
            "env_seed": int(record["seed"]),
            "success": bool(episode["success"]),
            "n_steps": int(episode["n_steps"]),
            "n_source": occupancy["n_source"],
            "n_target": occupancy["n_target"],
            "embedding_dim": width,
            "reused_from": None,
            "wall_seconds": time.perf_counter() - started,
        }
        stored.update(stats)
        append_unique_jsonl(path, stored, "episode_id")
        print(
            f"eval a{checkpoint} {condition} {method} s{seed} {task} {episode_id}: success={stored['success']}",
            flush=True,
        )
    if _complete(path, online_ids) is None:
        raise SystemExit(f"{path} is still incomplete")


def _read_attempts(path: Path, sequence: list[str]) -> list[dict]:
    if not path.exists():
        return []
    rows = read_jsonl(path)
    rows = sorted(rows, key=lambda row: int(row["attempt_index"]))
    for index, row in enumerate(rows):
        if int(row["attempt_index"]) != index or row["episode_id"] != sequence[index]:
            raise SystemExit(f"{path} attempt {index} is not the shared sequence")
    return rows


def _run_adapting(
    runtime,
    edit: PersistentAppearance,
    condition: str,
    method: str,
    seed: int,
    task: str,
    manifest: dict,
    online_ids: list[str],
    sequence: list[str],
    source: dict | None,
    source_ids: set[str],
    signature: str,
    rates: dict,
    frozen: dict,
    transform,
    max_attempts: int,
) -> None:
    kind = representation(method)
    width = 960 if kind == "full_h" else 8
    path = _attempt_path(condition, method, seed, task)
    attempts = _read_attempts(path, sequence)
    bank = _load_dynamic_bank(
        _dynamic_bank_path(condition, method, seed, task),
        task,
        None if method == "ours_target_only" else source,
        signature,
        online_ids,
        width,
        attempts,
    )
    limit = min(int(max_attempts), ATTEMPTS)
    edit.condition = condition

    def arrays_now() -> dict | None:
        view = bank.as_bank()
        if len(view["episode_id"]) == 0:
            return None
        return view

    def eval_if_needed(done: int) -> None:
        if done not in CHECKPOINTS or done > limit:
            return
        if done == 0 and _reuse_checkpoint0(condition, method, seed, task, online_ids, len(source_ids)):
            return
        if _complete(_eval_path(condition, method, seed, done, task), online_ids) is not None:
            return
        _eval_checkpoint(
            runtime,
            edit,
            condition,
            method,
            seed,
            done,
            task,
            manifest,
            online_ids,
            arrays_now(),
            source_ids,
            rates,
            frozen,
            transform,
            _occupancy(bank, source_ids),
        )

    for index in range(limit):
        eval_if_needed(index)
        if index < len(attempts):
            continue
        episode_id = sequence[index]
        record = manifest["episodes"][episode_id]
        started = time.perf_counter()
        view = arrays_now()
        if view is None:
            episode, plans, queries = _empty_query_rollout(runtime, record, manifest, task, kind or "pca8", transform)
            stats = {
                "n_replans": len(plans),
                "n_injections": 0,
                "n_fallbacks": len(plans),
                "n_source_retrievals": 0,
                "n_target_retrievals": 0,
                "mean_top1_cosine": None,
            }
        elif method.startswith("rts_"):
            episode, stats, plans, queries = _rollout_rts(runtime, record, manifest, task, view, frozen, source_ids)
        else:
            episode, stats, plans, queries = _rollout_ours(
                runtime, record, manifest, task, view, rates[task], transform, kind or "pca8", source_ids
            )
        evicted: list[str] = []
        added = 0
        if episode["success"]:
            evicted, added = _insert_success(
                bank, task, episode_id, signature, plans, queries, int(episode["n_steps"]), seed, source_ids
            )
            bank.save(_dynamic_bank_path(condition, method, seed, task))
        occupancy = _occupancy(bank, source_ids)
        stored = {
            "protocol": PROTOCOL,
            "method": method,
            "condition": condition,
            "task": task,
            "acquisition_seed": seed,
            "attempt_index": index,
            "episode_id": episode_id,
            "env_seed": int(record["seed"]),
            "success": bool(episode["success"]),
            "n_steps": int(episode["n_steps"]),
            "n_windows_added": added,
            "n_source": occupancy["n_source"],
            "n_target": occupancy["n_target"],
            "source_episodes_evicted": evicted,
            "wall_seconds": time.perf_counter() - started,
        }
        stored.update(stats)
        append_unique_jsonl(path, stored, "episode_id")
        attempts.append(stored)
        print(
            f"attempt {index + 1}/{limit} {condition} {method} s{seed} {task} {episode_id}: "
            f"success={stored['success']} target={occupancy['n_target']} source={occupancy['n_source']}",
            flush=True,
        )
    eval_if_needed(limit)


def _run_frozen(
    runtime,
    edit: PersistentAppearance,
    condition: str,
    method: str,
    seed: int,
    task: str,
    manifest: dict,
    online_ids: list[str],
    source: dict | None,
    source_ids: set[str],
    rates: dict,
    frozen: dict,
    transform,
) -> None:
    if _reuse_checkpoint0(condition, method, seed, task, online_ids, 0 if method == "base" else len(source_ids)):
        return
    if _complete(_eval_path(condition, method, seed, 0, task), online_ids) is not None:
        return
    occupancy = {"n_source": 0 if method == "base" else len(source_ids), "n_target": 0, "n_episodes": 0}
    _eval_checkpoint(
        runtime,
        edit,
        condition,
        method,
        seed,
        0,
        task,
        manifest,
        online_ids,
        None if method == "base" else source,
        source_ids,
        rates,
        frozen,
        transform,
        occupancy,
    )


def _cell_complete(condition: str, method: str, seed: int, task: str, online_ids: list[str], max_attempts: int) -> bool:
    if method in FROZEN:
        return _complete(_eval_path(condition, method, seed, 0, task), online_ids) is not None
    path = _attempt_path(condition, method, seed, task)
    if not path.exists():
        return False
    rows = read_jsonl(path)
    if len(rows) < min(max_attempts, ATTEMPTS):
        return False
    needed = [checkpoint for checkpoint in CHECKPOINTS if checkpoint <= min(max_attempts, ATTEMPTS)]
    return all(_complete(_eval_path(condition, method, seed, checkpoint, task), online_ids) is not None for checkpoint in needed)


def evaluate(tasks: list[str], colors_requested: list[str] | None, methods: list[str], seeds: list[int], device: str, max_attempts: int) -> None:
    frozen = load_frozen_config()
    projection = load_pca(
        results_dir() / "general_task_benchmark" / "holdout10_representation_ablation" / "projections" / "pca8.npz"
    )
    if int(np.asarray(projection["components"]).shape[0]) != 8:
        raise SystemExit("PCA fit is not width 8")
    rates = _rates(results_dir() / "general_task_benchmark" / "steering_manifest.json")
    import yaml

    config = yaml.safe_load((ROOT / "configs" / "general_task_benchmark.yaml").read_text())
    transform = lambda hidden, projection=projection: apply_pca(hidden, projection)  # noqa: E731
    for task in tasks:
        manifest, online_ids = _screen_online(task)
        if len(online_ids) != EVAL_EPISODES:
            raise SystemExit(f"{task} screen is {len(online_ids)} episodes, expected {EVAL_EPISODES}")
        discovered = _object_colors(task)
        colors = list(discovered if colors_requested is None else colors_requested)
        unknown = [color for color in colors if color not in discovered]
        if unknown:
            raise SystemExit(f"{task} colors {unknown} are not its unseen object colors {discovered}")
        pool = load_bank(holdout_root() / "banks" / task / "m300.npz")
        experts = {seed: _nested(pool, seed)[PRIMARY_SIZE] for seed in seeds}
        if 0 in experts:
            _assert_seed0_matches_published(task, experts[0])
            _check_seed0_builder(task, pool, experts[0], projection)
        sequences = {seed: _shared_sequence(task, manifest, experts[seed], online_ids, seed) for seed in seeds}
        if all(
            _cell_complete(color, method, seed, task, online_ids, max_attempts)
            for color in colors
            for method in methods
            for seed in seeds
        ):
            print(f"skip {task}", flush=True)
            write_report(list(TASKS))
            continue
        runtime = load_runtime(task, config["policy"], device)
        policy = runtime["policy"]
        if int(policy.config.chunk_size) != CHUNK:
            raise SystemExit(f"{task} chunk size is {policy.config.chunk_size}")
        policy.config.n_action_steps = REPLAN_INTERVAL
        policy.eval()
        signature = _signature(runtime)
        edit = PersistentAppearance(colors[0])
        _bind(runtime, edit)
        try:
            for color in colors:
                _assert_camera(runtime, edit, task, color)
                for seed in seeds:
                    source_ids = set(experts[seed])
                    pca = None
                    full = None
                    if any(representation(method) == "pca8" and method != "ours_target_only" for method in methods) or any(
                        method == "ours_target_only" for method in methods
                    ):
                        pca = _source_arrays(task, pool, experts[seed], manifest, projection, seed, "pca8") if any(
                            method in {"ours_frozen", "ours_continual"} for method in methods
                        ) else None
                    if any(representation(method) == "full_h" for method in methods):
                        full = _source_arrays(task, pool, experts[seed], manifest, projection, seed, "full_h")
                    for method in methods:
                        if _cell_complete(color, method, seed, task, online_ids, max_attempts):
                            print(f"skip {color} {method} s{seed} {task}", flush=True)
                            continue
                        kind_source = full if representation(method) == "full_h" else pca
                        if adapting(method):
                            _run_adapting(
                                runtime,
                                edit,
                                color,
                                method,
                                seed,
                                task,
                                manifest,
                                online_ids,
                                sequences[seed],
                                kind_source,
                                source_ids,
                                signature,
                                rates,
                                frozen,
                                transform,
                                max_attempts,
                            )
                        else:
                            _run_frozen(
                                runtime,
                                edit,
                                color,
                                method,
                                seed,
                                task,
                                manifest,
                                online_ids,
                                None if method == "base" else kind_source,
                                source_ids,
                                rates,
                                frozen,
                                transform,
                            )
        finally:
            runtime["env"].close()
        write_report(list(TASKS))


def _rate(rows: list[dict] | None) -> float | None:
    if not rows:
        return None
    return sum(bool(row["success"]) for row in rows) / len(rows)


def _fmt(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.3f}"


def _curve(condition: str, method: str, seed: int, task: str, online_ids: list[str]) -> list[float | None]:
    if method in FROZEN:
        rate = _rate(_complete(_eval_path(condition, method, seed, 0, task), online_ids))
        return [rate for _checkpoint in CHECKPOINTS]
    return [
        _rate(_complete(_eval_path(condition, method, seed, checkpoint, task), online_ids))
        for checkpoint in CHECKPOINTS
    ]


def _attempt_rows(condition: str, method: str, seed: int, task: str) -> list[dict]:
    path = _attempt_path(condition, method, seed, task)
    if not path.exists():
        return []
    return sorted(read_jsonl(path), key=lambda row: int(row["attempt_index"]))


def write_report(tasks: list[str]) -> None:
    lines = [
        "# Online adaptation under object-color shift",
        "",
        "Attempt checkpoints are 0, 5, 10, 25, 50, and 100. Evaluation at each "
        "checkpoint is the same 30 `online_eval` episodes as the robustness screen. "
        "Memory is frozen during evaluation, and evaluation trajectories are not stored. "
        "Checkpoint 0 at acquisition seed 0 is the screen result for that method. "
        "The success threshold used for attempts-required is 0.5, fixed before these rollouts.",
        "",
        "The five tasks are the frozen-roster holdouts used for the screen, without "
        "push-wall. Screen success did not add, drop, or reorder a task or a color. "
        "Colors are the three unseen object colors. Background and lighting are not in this step.",
        "",
        "PCA-8 is the default representation. The 960-dimensional repeat is Ours-Continual only. "
        "RTS uses the frozen calibrated configuration and 960-D keys. RTS-Continual admits a "
        "target episode only after a verified success. The gate was not retuned. "
        f"The shared memory ceiling is {CAPACITY} episodes, fifo. "
        "That ceiling is 50 source demonstrations plus at most 100 target successes.",
        "",
        "| Task | Why it is in the experiment |",
        "|---|---|",
    ]
    for task, reason in SELECTION.items():
        lines.append(f"| `{task}` | {reason} |")
    lines.extend(
        [
            "",
            "A blank cell is not finished. Frozen methods are evaluated once and the same "
            "rate is shown at every checkpoint because their memory does not change. "
            "No finished cell was dropped.",
            "",
        ]
    )
    for method in METHODS:
        lines.extend(
            [
                f"## {LABELS[method]}",
                "",
                "| Task | Color | Seed | a0 | a5 | a10 | a25 | a50 | a100 | AUC | Attempts to 0.5 | Successes at 100 | Source left | Target stored | Source fraction | Intervention |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for task in tasks:
            _manifest, online_ids = _screen_online(task)
            for condition in OBJECT_COLORS:
                for seed in SEEDS:
                    curve = _curve(condition, method, seed, task, online_ids)
                    auc = None
                    needed = None
                    if all(value is not None for value in curve):
                        auc = learning_curve_auc([float(value) for value in curve])
                        needed = attempts_to_threshold([float(value) for value in curve])
                    attempts = _attempt_rows(condition, method, seed, task)
                    successes = (
                        sum(bool(row["success"]) for row in attempts[:ATTEMPTS]) if len(attempts) >= ATTEMPTS else None
                    )
                    last = attempts[-1] if attempts else None
                    source_left = None if last is None else last.get("n_source")
                    target_stored = None if last is None else last.get("n_target")
                    if method in FROZEN and curve[0] is not None:
                        source_left = 0 if method == "base" else EXPERT_SIZE
                        target_stored = 0
                        successes = 0
                    needed_cell = ""
                    if all(value is not None for value in curve):
                        needed_cell = "not reached" if needed is None else str(needed)
                    eval_rows = []
                    for checkpoint in CHECKPOINTS:
                        if method in FROZEN and checkpoint != 0:
                            break
                        rows = _complete(_eval_path(condition, method, seed, checkpoint, task), online_ids)
                        if rows:
                            eval_rows.extend(rows)
                    retrieved = [
                        int(row["n_source_retrievals"]) + int(row["n_target_retrievals"])
                        for row in eval_rows
                        if row.get("n_source_retrievals") is not None and row.get("n_target_retrievals") is not None
                    ]
                    source_hits = [
                        int(row["n_source_retrievals"])
                        for row in eval_rows
                        if row.get("n_source_retrievals") is not None and row.get("n_target_retrievals") is not None
                    ]
                    source_fraction = None
                    if retrieved and sum(retrieved) > 0:
                        source_fraction = sum(source_hits) / sum(retrieved)
                    elif method not in {"base", "ours_target_only"} and curve[0] is not None and not attempts:
                        source_fraction = 1.0
                    injections = [int(row["n_injections"]) for row in eval_rows if row.get("n_injections") is not None and row.get("n_replans")]
                    replans = [int(row["n_replans"]) for row in eval_rows if row.get("n_injections") is not None and row.get("n_replans")]
                    intervention = None if not replans or sum(replans) == 0 else sum(injections) / sum(replans)
                    lines.append(
                        "| "
                        + " | ".join(
                            [
                                f"`{task}`",
                                condition,
                                str(seed),
                                *[_fmt(value) for value in curve],
                                _fmt(auc),
                                needed_cell,
                                "" if successes is None else str(successes),
                                "" if source_left is None else str(source_left),
                                "" if target_stored is None else str(target_stored),
                                _fmt(source_fraction),
                                _fmt(intervention),
                            ]
                        )
                        + " |"
                    )
        lines.append("")
    text = "\n".join(lines) + "\n"
    _output().mkdir(parents=True, exist_ok=True)
    (_output() / "report.md").write_text(text)
    (ROOT / "experiments" / "VISUAL_ADAPTATION.md").write_text(text)


def _write_config() -> None:
    _output().mkdir(parents=True, exist_ok=True)
    (_output() / "config.json").write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "tasks": list(TASKS),
                "selection": SELECTION,
                "colors": list(OBJECT_COLORS),
                "checkpoints": list(CHECKPOINTS),
                "checkpoint_unit": "attempted episodes",
                "attempts": ATTEMPTS,
                "eval_episodes": EVAL_EPISODES,
                "seeds": list(SEEDS),
                "methods": list(METHODS),
                "pca_methods": list(PCA_METHODS),
                "repeat_960": REPEAT_960,
                "adapting": list(ADAPTING),
                "frozen": list(FROZEN),
                "capacity": CAPACITY,
                "eviction": EVICTION,
                "success_threshold": SUCCESS_THRESHOLD,
                "rts": "frozen validation winner, verified-success admission, gate not retuned",
                "pca": "published pca8.npz, not refit",
                "checkpoint0_seed0": "copied from the visual robustness screen",
            },
            indent=2,
        )
        + "\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tasks", nargs="*")
    parser.add_argument("--conditions", nargs="*")
    parser.add_argument("--methods", nargs="*")
    parser.add_argument("--seeds", nargs="*", type=int)
    parser.add_argument("--max-attempts", type=int, default=ATTEMPTS)
    args = parser.parse_args()
    apply_default_env()
    _silence_rollout_progress()
    tasks = list(args.tasks) if args.tasks else list(TASKS)
    for task in tasks:
        if task not in TASKS:
            raise SystemExit(f"{task} is not one of the five prespecified tasks")
    methods = list(args.methods) if args.methods else list(METHODS)
    for method in methods:
        if method not in METHODS:
            raise SystemExit(f"{method} is not an adaptation method")
    seeds = list(args.seeds) if args.seeds is not None else list(SEEDS)
    for seed in seeds:
        if seed not in SEEDS:
            raise SystemExit(f"seed {seed} is not one of {SEEDS}")
    if args.conditions:
        for condition in args.conditions:
            if condition not in OBJECT_COLORS and not condition.startswith("object_"):
                raise SystemExit(f"{condition} is not an object-color condition")
    if int(args.max_attempts) < 1 or int(args.max_attempts) > ATTEMPTS:
        raise SystemExit(f"--max-attempts must be from 1 to {ATTEMPTS}")
    _write_config()
    _acquire_lock()
    try:
        evaluate(tasks, list(args.conditions) if args.conditions else None, methods, seeds, args.device, int(args.max_attempts))
        write_report(list(TASKS))
    finally:
        _release_lock()
    complete = int(args.max_attempts) == ATTEMPTS and tasks == list(TASKS) and methods == list(METHODS) and seeds == list(SEEDS) and not args.conditions
    print("VISUAL_ADAPTATION_DONE" if complete else "VISUAL_ADAPTATION_PARTIAL", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
