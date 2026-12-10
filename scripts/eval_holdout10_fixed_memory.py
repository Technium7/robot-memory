#!/usr/bin/env python3
"""Ten-task fixed-memory comparison.

Primary cell: 50 same-task expert demos, 100 eval episodes, one acquisition
seed, frozen memory, replan 20. Base and Ours-PCA8 E50 are the published
jsonl. Ours-960D at seed 0 (sizes 1, 5, 10, and 50) is the published
intention_k3 full-prefix jsonl. This runner does not rewrite those files.

New rollouts, on a new path:

- RTS-Published: released-json guidance, L2 960-D keys.
- RTS-Calibrated: frozen validation winner, L2 960-D keys.
- RTS-SharedKey: the same calibrated guidance with frozen PCA-8 keys.
- Ours-PCA8 at 1, 5, and 10 demos (the E50 jsonl is reused).
- Ours-960D and Ours-PCA8 at acquisition seeds 1 and 2 for sizes 1, 5, 10.

Size 50 is the primary seed-0 cell only. Sizes 1, 5, and 10 use seeds 0, 1,
and 2. Frozen SmolVLA and the frozen PCA-8 fit. Intention steering is the
existing steerer; this script does not change it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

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
from robot_memory.linear_projections import apply_pca, load_pca  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.memory_bank import load_bank, projected_hidden_bank, raw_hidden_bank, save_bank  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.policy_runtime import load_runtime  # noqa: E402
from robot_memory.retrieve_then_steer import PUBLISHED_RTS  # noqa: E402
from robot_memory.rts_steering import RetrieveThenSteerAdapter  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from robot_memory.transfer_stats import mcnemar_pvalue, paired_counts, task_bootstrap_macro  # noqa: E402
from eval_cross_task_smoothness import _silence_rollout_progress  # noqa: E402
from eval_ema_holdout10_e50_full_h import _make_full_h_steerer  # noqa: E402
from eval_ema_holdout10_one_memory import ACQUISITION_SEED, EPISODES, _held_out  # noqa: E402
from eval_ema_intention_m50 import CHUNK, _plans  # noqa: E402
from eval_holdout10_representation_ablation import _diagnostics, _make_projected_steerer  # noqa: E402
from eval_kv_steering import _rollout  # noqa: E402
from eval_schedule_grid import _complete  # noqa: E402
from run_ema_compressor_task_holdout import holdout_root  # noqa: E402

PROTOCOL = "holdout10-fixed-memory"
SIZES = (1, 5, 10, 50)
LOW_SIZES = (1, 5, 10)
ACQUISITION_SEEDS = (0, 1, 2)
PRIMARY_SIZE = 50
PRIMARY_SEED = 0
RTS_METHODS = ("rts_published", "rts_calibrated", "rts_shared_key")
OURS_METHODS = ("ours_960d", "ours_pca8")
MEMORY_METHODS = RTS_METHODS + OURS_METHODS
FROZEN_THRESHOLD = 0.9532681107521057


def _output() -> Path:
    return results_dir() / "general_task_benchmark" / "holdout10_fixed_memory"


def _frozen_path() -> Path:
    return results_dir() / "general_task_benchmark" / "rts_validation_calibration" / "frozen_config.json"


def _pca_path() -> Path:
    return results_dir() / "general_task_benchmark" / "holdout10_representation_ablation" / "projections" / "pca8.npz"


def _log_path(method: str, size: int, seed: int, task: str) -> Path:
    return _output() / "logs" / method / f"n{size}" / f"seed{seed}" / f"{task}.jsonl"


def reused_log(method: str, size: int, seed: int, task: str) -> Path | None:
    """Published jsonl for a cell this runner must not roll out again."""
    root = results_dir() / "general_task_benchmark"
    if method == "base":
        return root / "sync20_mask25" / task / "base_a20.jsonl"
    if seed != PRIMARY_SEED:
        return None
    if method == "ours_pca8" and size == PRIMARY_SIZE:
        return root / "holdout10_representation_ablation" / "eval" / "pca8" / "n50" / f"{task}.jsonl"
    if method == "ours_960d" and size == PRIMARY_SIZE:
        return holdout_root() / "e50_full_h" / f"{task}.jsonl"
    if method == "ours_960d" and size in LOW_SIZES:
        return holdout_root() / "e_full_h" / f"n{size}" / f"{task}.jsonl"
    return None


def load_frozen_config() -> dict:
    payload = json.loads(_frozen_path().read_text())
    config = dict(payload["config"])
    if payload.get("config_name") != "dtw-off":
        raise SystemExit(f"frozen winner is {payload.get('config_name')}, expected dtw-off")
    if int(config["top_k"]) != 5 or bool(config["dtw_filter"]) or bool(config["adaptive_t0"]):
        raise SystemExit(f"frozen knobs are not top-k 5, DTW off, fixed t0: {config}")
    if abs(float(config["t0"]) - 0.6) > 1e-12 or abs(float(config["fixed_t0"]) - 0.6) > 1e-12:
        raise SystemExit(f"frozen t0 is {config['t0']}, expected 0.6")
    if abs(float(config["threshold"]) - FROZEN_THRESHOLD) > 1e-12:
        raise SystemExit(f"frozen threshold {config['threshold']} != {FROZEN_THRESHOLD}")
    return config


def published_config() -> dict:
    config = dict(PUBLISHED_RTS)
    expected = {
        "top_k": 10,
        "threshold": 0.9992,
        "tau": 0.0002,
        "dtw_filter": True,
        "dtw_drop_fraction": 0.3,
        "adaptive_t0": True,
        "fixed_t0": 0.85,
        "t0": 0.85,
        "num_steps": 10,
        "phase_filter": False,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise SystemExit(f"PUBLISHED_RTS {key}={config.get(key)} != released {value}")
    return config


def method_config(method: str, frozen: dict) -> dict:
    if method == "rts_published":
        return published_config()
    if method in {"rts_calibrated", "rts_shared_key"}:
        return dict(frozen)
    raise ValueError(method)


def run_jobs(tasks: list[str]) -> list[tuple[int, str, str, int, int]]:
    """Primary E50 RTS cells first, then the low-memory cells that are not reused."""
    jobs: list[tuple[int, str, str, int, int]] = []
    for task in tasks:
        for method in RTS_METHODS:
            jobs.append((0, task, method, PRIMARY_SIZE, PRIMARY_SEED))
    for seed in ACQUISITION_SEEDS:
        for size in LOW_SIZES:
            for task in tasks:
                for method in MEMORY_METHODS:
                    if method == "ours_960d" and seed == PRIMARY_SEED:
                        continue
                    jobs.append((1, task, method, size, seed))
    return jobs


def _as_numpy(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _l2_key(hidden):
    import torch

    rows = torch.as_tensor(hidden, dtype=torch.float32)
    if rows.ndim == 1:
        rows = rows.unsqueeze(0)
    return torch.nn.functional.normalize(rows, dim=-1)


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _nested(pool: dict, seed: int) -> dict[int, list[str]]:
    unique = list(dict.fromkeys(pool["episode_id"]))
    drawn = nested_memory_episodes(unique, list(SIZES), seed)
    for size, ids in drawn.items():
        if len(ids) != size or len(set(ids)) != size:
            raise SystemExit(f"seed {seed} size {size} is not {size} unique episodes")
    for small in LOW_SIZES:
        if drawn[small] != drawn[PRIMARY_SIZE][:small]:
            raise SystemExit(f"seed {seed} size {small} is not a prefix of size {PRIMARY_SIZE}")
    return drawn


def _assert_seed0_matches_published(task: str, expert_ids: list[str]) -> None:
    pca_path = (
        results_dir()
        / "general_task_benchmark"
        / "holdout10_representation_ablation"
        / "banks"
        / "pca8"
        / f"{task}_e50.npz"
    )
    full_path = holdout_root() / "e50_full_h" / "banks" / f"{task}_e50.npz"
    for path in (pca_path, full_path):
        if not path.exists():
            raise SystemExit(f"missing published memory {path}")
        bank = load_bank(path)
        if set(bank["episode_id"]) != set(expert_ids) or len(set(bank["episode_id"])) != PRIMARY_SIZE:
            raise SystemExit(f"{path} episode ids do not match seed-0 nested E50")


def _hidden_bank(task: str, pool: dict, memory_ids: list[str], manifest: dict, seed: int) -> dict:
    import torch

    path = _output() / "banks" / task / f"seed{seed}_e{len(memory_ids)}_960.npz"
    if path.exists():
        bank = load_bank(path)
        if set(bank["episode_id"]) != set(memory_ids) or int(bank["z"].shape[-1]) != 960:
            raise SystemExit(f"{path} is not the nested 960-D bank")
        return bank
    reference = materialize_condition(pool, memory_ids)
    dataset = dataset_dir_for(task)
    episodes = {episode_id: load_episode_arrays(dataset, episode_id, "features_last_h") for episode_id in memory_ids}
    arrays = raw_hidden_bank(reference, episodes)
    arrays["task_id"] = list(reference["task_id"])
    if not torch.allclose(arrays["action_chunk"], reference["action_chunk"]):
        raise SystemExit(f"{task} 960-D bank changed action chunks")
    if int(arrays["z"].shape[-1]) != 960:
        raise SystemExit(f"{task} hidden dim is {arrays['z'].shape[-1]}")
    save_bank(
        path,
        arrays,
        {
            "name": f"{task}_seed{seed}_e{len(memory_ids)}_960",
            "encoder": "full_h",
            "acquisition_seed": seed,
            "nested_size": len(memory_ids),
        },
        manifest=manifest,
    )
    return load_bank(path)


def _pca_bank(task: str, hidden: dict, memory_ids: list[str], projection: dict, seed: int, manifest: dict) -> dict:
    import torch

    path = _output() / "banks" / task / f"seed{seed}_e{len(memory_ids)}_pca8.npz"
    if path.exists():
        bank = load_bank(path)
        if set(bank["episode_id"]) != set(memory_ids) or int(bank["z"].shape[-1]) != 8:
            raise SystemExit(f"{path} is not the nested PCA-8 bank")
        return bank
    encoded = apply_pca(hidden["z"], projection)
    arrays = projected_hidden_bank(hidden, encoded)
    arrays["task_id"] = list(hidden["task_id"])
    if not torch.allclose(arrays["action_chunk"], hidden["action_chunk"]):
        raise SystemExit(f"{task} PCA-8 bank changed action chunks")
    if int(arrays["z"].shape[-1]) != 8:
        raise SystemExit(f"{task} PCA width is {arrays['z'].shape[-1]}")
    save_bank(
        path,
        arrays,
        {
            "name": f"{task}_seed{seed}_e{len(memory_ids)}_pca8",
            "encoder": "pca8",
            "acquisition_seed": seed,
            "nested_size": len(memory_ids),
            "projection": str(_pca_path()),
        },
        manifest=manifest,
    )
    return load_bank(path)


def _rts_record(task: str, method: str, size: int, seed: int, episode_id: str, int_seed: int, episode, plans, bank, config, wall: float) -> dict:
    injected = [row for row in plans if row.get("injected")]
    flow = sum(int(row.get("n_flow_evals") or 0) for row in plans)
    return {
        "protocol": PROTOCOL,
        "method": method,
        "task": task,
        "memory_size": size,
        "acquisition_seed": seed,
        "episode_id": episode_id,
        "seed": int_seed,
        "success": bool(episode["success"]),
        "n_steps": int(episode["n_steps"]),
        "n_memory_episodes": len(set(bank["episode_id"])),
        "n_memory_windows": len(bank["episode_id"]),
        "embedding_dim": int(bank["z"].shape[-1]),
        "n_replans": len(plans),
        "n_injections": len(injected),
        "n_fallbacks": sum(1 for row in plans if row.get("rejected")),
        "mean_injected_t0": _mean([float(row["t0"]) for row in injected if row.get("t0") is not None]),
        "n_flow_evals": flow,
        "wall_seconds": wall,
        "config": config,
    }


def _ours_record(task: str, method: str, size: int, seed: int, episode_id, int_seed, episode, steerer, bank, wall: float) -> dict:
    plans = _plans(steerer)
    stored = {
        "protocol": PROTOCOL,
        "method": "intention_k3",
        "arm": method,
        "encoder": "full_h" if method == "ours_960d" else "pca8",
        "exponent": "adaptive",
        "task": task,
        "memory_size": size,
        "acquisition_seed": seed,
        "episode_id": episode_id,
        "seed": int_seed,
        "success": bool(episode["success"]),
        "n_steps": int(episode["n_steps"]),
        "n_memory_episodes": len(set(bank["episode_id"])),
        "n_memory_windows": len(bank["episode_id"]),
        "embedding_dim": int(bank["z"].shape[-1]),
        "n_steered_chunks": int(steerer.n_chunks),
        "wall_seconds": wall,
    }
    stored.update(_diagnostics(plans))
    return stored


def _cell_rows(method: str, size: int, seed: int, task: str, online_ids: list[str]) -> list[dict] | None:
    fresh = _log_path(method, size, seed, task)
    rows = _complete(fresh, online_ids)
    if rows is not None:
        return rows
    source = reused_log(method, size, seed, task)
    if source is None:
        return None
    return _complete(source, online_ids)


def _rates(path: Path) -> dict[str, float]:
    payload = json.loads(path.read_text())
    return {row["task"]: float(row["p_calibration"]) for row in payload["tasks"]}


def _acquire_lock() -> None:
    lock = _output() / "run.lock"
    _output().mkdir(parents=True, exist_ok=True)
    if lock.exists():
        try:
            pid = int(lock.read_text().strip())
        except ValueError:
            pid = None
        if pid is not None:
            try:
                os.kill(pid, 0)
            except OSError:
                pass
            else:
                raise SystemExit(f"fixed-memory eval already running as pid {pid}")
    lock.write_text(str(os.getpid()))


def _release_lock() -> None:
    lock = _output() / "run.lock"
    if lock.exists() and lock.read_text().strip() == str(os.getpid()):
        lock.unlink()


def evaluate(args: argparse.Namespace, held_out: list[str]) -> None:
    import yaml

    frozen = load_frozen_config()
    published = published_config()
    tasks = list(args.tasks) if args.tasks else list(held_out)
    for task in tasks:
        if task not in held_out:
            raise SystemExit(f"{task} is not a seed-42 holdout task")
    projection = load_pca(_pca_path())
    width = int(np.asarray(projection["components"]).shape[0])
    if width != 8:
        raise SystemExit(f"PCA-8 fit has width {width}")
    rates = _rates(results_dir() / "general_task_benchmark" / "steering_manifest.json")
    config = yaml.safe_load((ROOT / "configs" / "general_task_benchmark.yaml").read_text())
    (_output() / "config.json").write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "held_out": held_out,
                "replan": REPLAN_INTERVAL,
                "chunk_size": CHUNK,
                "episodes": EPISODES,
                "sizes": list(SIZES),
                "acquisition_seeds": list(ACQUISITION_SEEDS),
                "primary_size": PRIMARY_SIZE,
                "primary_seed": PRIMARY_SEED,
                "frozen": frozen,
                "published": published,
                "pca": str(_pca_path()),
                "reused": {
                    "base": "sync20_mask25/base_a20",
                    "ours_pca8_e50_seed0": "holdout10_representation_ablation/eval/pca8/n50",
                    "ours_960d_seed0": "ema_compressor_holdout10 e50_full_h and e_full_h",
                },
            },
            indent=2,
        )
        + "\n"
    )
    jobs = [job for job in run_jobs(tasks) if args.phase in {"all", "primary" if job[0] == 0 else "low"}]
    if args.methods:
        jobs = [job for job in jobs if job[2] in set(args.methods)]
    grouped: dict[tuple[int, str], list[tuple]] = {}
    for job in jobs:
        grouped.setdefault((job[0], job[1]), []).append(job)
    rolled = 0
    for (phase, task), group in grouped.items():
        dataset = dataset_dir_for(task)
        manifest = load_manifest(dataset / "manifest.json")
        online_ids = list(manifest["roles"]["online_eval"])[:EPISODES]
        if len(online_ids) != EPISODES:
            raise SystemExit(f"{task} has {len(online_ids)} online_eval episodes")
        pending = []
        for job in group:
            _, _, method, size, seed = job
            if _cell_rows(method, size, seed, task, online_ids) is None:
                pending.append(job)
        if not pending:
            print(f"skip {task} phase {phase}", flush=True)
            write_report(held_out)
            continue
        pool = load_bank(holdout_root() / "banks" / task / "m300.npz")
        nested = {seed: _nested(pool, seed) for seed in ACQUISITION_SEEDS}
        _assert_seed0_matches_published(task, nested[PRIMARY_SEED][PRIMARY_SIZE])
        runtime = load_runtime(task, config["policy"], args.device)
        policy = runtime["policy"]
        if int(policy.config.chunk_size) != CHUNK:
            raise SystemExit(f"{task} chunk size is {policy.config.chunk_size}")
        policy.config.n_action_steps = REPLAN_INTERVAL
        policy.reset()
        try:
            for _, _, method, size, seed in pending:
                if args.max_episodes is not None and rolled >= args.max_episodes:
                    write_report(held_out)
                    return
                memory_ids = nested[seed][size]
                assert_episode_roles_disjoint(memory_ids, online_ids)
                hidden = _hidden_bank(task, pool, memory_ids, manifest, seed)
                bank = hidden
                transform = _l2_key
                if method in {"rts_shared_key", "ours_pca8"}:
                    bank = _pca_bank(task, hidden, memory_ids, projection, seed, manifest)
                    transform = lambda hidden, projection=projection: apply_pca(hidden, projection)  # noqa: E731
                log_path = _log_path(method, size, seed, task)
                done = {row["episode_id"] for row in (read_jsonl(log_path) if log_path.exists() else [])}
                for episode_id in online_ids:
                    if episode_id in done:
                        continue
                    if args.max_episodes is not None and rolled >= args.max_episodes:
                        write_report(held_out)
                        return
                    record = manifest["episodes"][episode_id]
                    started = time.perf_counter()
                    if method in RTS_METHODS:
                        guidance = method_config(method, frozen)
                        adapter = RetrieveThenSteerAdapter(
                            policy,
                            _as_numpy(bank["z"]),
                            _as_numpy(bank["action_chunk"]),
                            key_transform=transform,
                            episode_ids=list(bank["episode_id"]),
                            timesteps=[int(value) for value in _as_numpy(bank["timestep"]).tolist()],
                            t0=float(guidance["t0"]),
                            num_steps=int(guidance["num_steps"]),
                            config=guidance,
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
                                fingerprint_version=int(
                                    record.get("fingerprint_version") or manifest.get("fingerprint_version") or 1
                                ),
                                task=task,
                            )
                            plans = list(adapter.plan_log)
                        finally:
                            adapter.uninstall()
                        stored = _rts_record(
                            task,
                            method,
                            size,
                            seed,
                            episode_id,
                            int(record["seed"]),
                            episode,
                            plans,
                            bank,
                            method_config(method, frozen),
                            time.perf_counter() - started,
                        )
                    else:
                        if method == "ours_960d":
                            steerer = _make_full_h_steerer(runtime, bank, rates[task])
                            if steerer.encoder != "full_h" or steerer.compressor is not None:
                                raise SystemExit(f"{task} Ours-960D steerer changed")
                        else:
                            steerer = _make_projected_steerer(
                                runtime, bank, rates[task], transform, exponent="adaptive"
                            )
                            if steerer.encoder != "projected_h" or steerer.compressor is not None:
                                raise SystemExit(f"{task} Ours-PCA8 steerer changed")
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
                        finally:
                            steerer.uninstall()
                        stored = _ours_record(
                            task,
                            method,
                            size,
                            seed,
                            episode_id,
                            int(record["seed"]),
                            episode,
                            steerer,
                            bank,
                            time.perf_counter() - started,
                        )
                    append_unique_jsonl(log_path, stored, "episode_id")
                    rolled += 1
                    print(
                        f"{method} n={size} seed={seed} {task} {episode_id}: success={stored['success']}",
                        flush=True,
                    )
        finally:
            runtime["env"].close()
        write_report(held_out)
    write_report(held_out)


def _bools(rows: list[dict]) -> list[bool]:
    return [bool(row["success"]) for row in rows]


def _pair_stats(left: list[dict], right: list[dict]) -> dict:
    by_left = {row["episode_id"]: bool(row["success"]) for row in left}
    by_right = {row["episode_id"]: bool(row["success"]) for row in right}
    shared = [episode_id for episode_id in by_left if episode_id in by_right]
    base = [by_left[episode_id] for episode_id in shared]
    other = [by_right[episode_id] for episode_id in shared]
    counts = paired_counts(base, other)
    counts["p"] = mcnemar_pvalue(counts["rescued"], counts["lost"])
    counts["delta"] = (sum(other) - sum(base)) / len(shared) if shared else None
    return counts


def _macro_ci(task_rows: list[list[dict]]) -> dict:
    return task_bootstrap_macro([_bools(rows) for rows in task_rows], draws=1000, seed=0)


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def write_report(held_out: list[str]) -> Path:
    """Score finished cells. Reused published logs are read in place."""
    output = _output()
    output.mkdir(parents=True, exist_ok=True)
    cells: dict[tuple, list[dict] | None] = {}
    online: dict[str, list[str]] = {}
    for task in held_out:
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        online[task] = list(manifest["roles"]["online_eval"])[:EPISODES]
        cells[("base", PRIMARY_SIZE, PRIMARY_SEED, task)] = _cell_rows("base", PRIMARY_SIZE, PRIMARY_SEED, task, online[task])
        for size in SIZES:
            for seed in (ACQUISITION_SEEDS if size in LOW_SIZES else (PRIMARY_SEED,)):
                for method in MEMORY_METHODS:
                    cells[(method, size, seed, task)] = _cell_rows(method, size, seed, task, online[task])

    def ready(method: str, size: int, seed: int) -> bool:
        return all(cells[(method, size, seed, task)] is not None for task in held_out)

    lines = [
        "# Ten-task fixed memory",
        "",
        "Holdout tasks, 100 `online_eval` episodes, replan 20, chunk 50, frozen memory. "
        "Base is `sync20_mask25` `base_a20`. Ours-PCA8 at 50 demos, seed 0, is the "
        "representation-ablation `pca8/n50` jsonl. Ours-960D at seed 0 is the published "
        "`intention_k3` full-prefix jsonl (`e50_full_h` and `e_full_h`). Those files were not rerun. "
        "RTS-Published is the released-json gate. RTS-Calibrated and RTS-SharedKey use "
        f"`rts_validation_calibration/frozen_config.json` (t0 0.6, threshold {FROZEN_THRESHOLD}, top-k 5, DTW off). "
        "SharedKey applies that guidance to frozen PCA-8 keys. The threshold was fit on 960-D validation cosines and is not refit here.",
        "",
        "## Primary, 50 demos, seed 0",
        "",
        "| Task | Base | RTS-Published | RTS-Calibrated | RTS-SharedKey | Ours-960D | Ours-PCA8 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    primary_methods = ("base",) + MEMORY_METHODS
    totals = {method: [0, 0] for method in primary_methods}
    for task in held_out:
        rates = []
        for method in primary_methods:
            rows = cells[(method, PRIMARY_SIZE, PRIMARY_SEED, task)] if method != "base" else cells[("base", PRIMARY_SIZE, PRIMARY_SEED, task)]
            if rows is None:
                rates.append("")
                continue
            successes = sum(bool(row["success"]) for row in rows)
            totals[method][0] += successes
            totals[method][1] += len(rows)
            rates.append(f"{successes / len(rows):.3f}")
        lines.append("| " + " | ".join([task, *rates]) + " |")
    mean = []
    for method in primary_methods:
        successes, count = totals[method]
        mean.append(f"{successes / count:.3f}" if count else "")
    lines.append("| **mean** | " + " | ".join(mean) + " |")
    lines.append("")
    if all(ready(method, PRIMARY_SIZE, PRIMARY_SEED) for method in MEMORY_METHODS) and cells[("base", PRIMARY_SIZE, PRIMARY_SEED, held_out[0])] is not None:
        lines.extend(_comparison_lines(held_out, cells, PRIMARY_SIZE, PRIMARY_SEED))
    lines.extend(["", "## Low memory", ""])
    lines.append("Sizes 1, 5, and 10 use acquisition seeds 0, 1, and 2. Size 50 is the primary seed-0 cell, counted once.")
    lines.append("")
    lines.append("| Size | Seeds | Base | RTS-Published | RTS-Calibrated | RTS-SharedKey | Ours-960D | Ours-PCA8 |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
    for size in SIZES:
        seeds = ACQUISITION_SEEDS if size in LOW_SIZES else (PRIMARY_SEED,)
        present = []
        for seed in seeds:
            ok = all(cells[("base", PRIMARY_SIZE, PRIMARY_SEED, task)] is not None for task in held_out)
            ok = ok and all(cells[(method, size, seed, task)] is not None for task in held_out for method in MEMORY_METHODS)
            if ok:
                present.append(seed)
        if not present:
            lines.append(f"| {size} |  |  |  |  |  |  |  |")
            continue
        values = []
        for method in primary_methods:
            rates = []
            for seed in present:
                task_rates = []
                for task in held_out:
                    key = ("base", PRIMARY_SIZE, PRIMARY_SEED, task) if method == "base" else (method, size, seed, task)
                    rows = cells[key]
                    task_rates.append(sum(bool(row["success"]) for row in rows) / len(rows))
                rates.append(sum(task_rates) / len(task_rates))
            values.append(f"{sum(rates) / len(rates):.3f}")
        seed_label = ",".join(str(seed) for seed in present)
        lines.append(f"| {size} | {seed_label} | " + " | ".join(values) + " |")
    lines.append("")
    text = "\n".join(lines) + "\n"
    path = output / "report.md"
    path.write_text(text)
    report = ROOT / "experiments" / "HOLDOUT10_FIXED_MEMORY.md"
    report.write_text(text)
    summary = {
        "protocol": PROTOCOL,
        "primary": {
            method: {
                "successes": totals[method][0],
                "episodes": totals[method][1],
                "macro": (totals[method][0] / totals[method][1]) if totals[method][1] else None,
            }
            for method in primary_methods
        },
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return path


def _comparison_lines(held_out: list[str], cells: dict, size: int, seed: int) -> list[str]:
    lines = [
        "| Method | Macro | 95% CI | Delta vs base | Rescued | Lost | McNemar p | Injection |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    base_rows = [cells[("base", PRIMARY_SIZE, PRIMARY_SEED, task)] for task in held_out]
    for method in MEMORY_METHODS:
        rows = [cells[(method, size, seed, task)] for task in held_out]
        interval = _macro_ci(rows)
        flat_base = [row for task_rows in base_rows for row in task_rows]
        flat = [row for task_rows in rows for row in task_rows]
        paired = _pair_stats(flat_base, flat)
        injections = replans = 0
        for task_rows in rows:
            for row in task_rows:
                if "n_injections" in row:
                    injections += int(row["n_injections"])
                    replans += int(row["n_replans"])
        rate = f"{injections / replans:.3f}" if replans else ""
        lines.append(
            "| "
            + " | ".join(
                [
                    method,
                    _fmt(interval["macro"]),
                    f"{_fmt(interval['ci_low'])}–{_fmt(interval['ci_high'])}",
                    _fmt(paired["delta"]),
                    str(paired["rescued"]),
                    str(paired["lost"]),
                    f"{paired['p']:.3g}",
                    rate,
                ]
            )
            + " |"
        )
    calibrated = [cells[("rts_calibrated", size, seed, task)] for task in held_out]
    lines.extend(["", "Paired against RTS-Calibrated:", ""])
    lines.append("| Method | Delta | Rescued | Lost | McNemar p |")
    lines.append("|---|---:|---:|---:|---:|")
    flat_cal = [row for task_rows in calibrated for row in task_rows]
    for method in ("rts_published", "rts_shared_key", "ours_960d", "ours_pca8"):
        rows = [cells[(method, size, seed, task)] for task in held_out]
        flat = [row for task_rows in rows for row in task_rows]
        paired = _pair_stats(flat_cal, flat)
        lines.append(
            f"| {method} | {_fmt(paired['delta'])} | {paired['rescued']} | {paired['lost']} | {paired['p']:.3g} |"
        )
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tasks", nargs="*")
    parser.add_argument("--methods", nargs="*")
    parser.add_argument("--phase", choices=("all", "primary", "low"), default="all")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    apply_default_env()
    _silence_rollout_progress()
    held_out = _held_out()
    if args.report_only:
        write_report(held_out)
        return 0
    _acquire_lock()
    try:
        evaluate(args, held_out)
    finally:
        _release_lock()
    if args.max_episodes is None:
        print("HOLDOUT10_FIXED_MEMORY_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
