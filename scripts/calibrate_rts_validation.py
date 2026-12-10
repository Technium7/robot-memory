#!/usr/bin/env python3
"""Calibrate Retrieve-then-Steer on validation episodes outside the held-out ten.

The grid is staged, not Cartesian. Each stage freezes the highest validation
success, and an exact tie keeps the published setting.

Stage order, fixed before looking at success:

1. No-threshold adaptive run. Its top-1 cosines set the calibrated threshold.
2. Injection at no threshold: published adaptive, then fixed 0.6, 0.75, and 0.9.
3. Gating at that injection: none, published 0.9992, and the cosine quantile.
4. Top-k 5, 10, and 20 at that gate.
5. Published DTW versus DTW off.

Injection comes before the retrieval knobs because the published adaptive
rule falls back unless cosine is about 0.998 or higher. Sweeping top-k under
that rule cannot change an action. The no-threshold bank is where a fixed
start time can still use memory.

A cell is not re-rolled when the maximum top-1 cosine already proves the
sampler ignores memory: the threshold rejects it, or the adaptive rule would
still start at or after 0.98 with no DTW penalty. Those cells reuse the
unsteered log. The decision uses cosines only. The calibrated threshold is
the 10th percentile of the no-threshold top-1 cosines.

Episodes are the first 30 ``compressor_val`` ids in manifest order. The ten
held-out tasks and their ``online_eval`` episodes are never rolled out.
Memory is the nested seed-0 E50 bank. Keys are L2-normalized 960-D pooled
prefixes, not PCA-8. Logs append under
``results/general_task_benchmark/rts_validation_calibration/`` and do not
touch published jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.continual import (  # noqa: E402
    CHUNK_SIZE,
    REPLAN_INTERVAL,
    assert_episode_roles_disjoint,
    materialize_condition,
    nested_memory_episodes,
)
from robot_memory.features import load_episode_arrays  # noqa: E402
from robot_memory.general_benchmark import append_unique_jsonl, read_jsonl  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.memory_bank import load_bank, raw_hidden_bank  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.policy_runtime import load_runtime  # noqa: E402
from robot_memory.retrieve_then_steer import (  # noqa: E402
    PUBLISHED_RTS,
    THRESHOLD_QUANTILE,
    UPSTREAM_COMMIT,
    cosine_quantile_threshold,
    prefer_highest,
    retrieval_cannot_inject,
)
from robot_memory.rts_steering import RetrieveThenSteerAdapter  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from eval_kv_steering import _rollout  # noqa: E402

PROTOCOL = "rts-validation-calibration"
EPISODES = 30
SPLIT = "compressor_val"
ACQUISITION_SEED = 0
NESTED_SIZES = [1, 5, 10, 50]
MEMORY_SIZE = 50
KEY_DIM = 960
GATE_PREFERENCE = ("gate-published", "gate-calibrated", "gate-none")
TOPK_PREFERENCE = ("topk-10", "topk-5", "topk-20")
DTW_PREFERENCE = ("dtw-published", "dtw-off")
INJECT_PREFERENCE = ("inject-adaptive", "inject-t060", "inject-t075", "inject-t090")
FIXED_T0 = {"inject-t060": 0.6, "inject-t075": 0.75, "inject-t090": 0.9}


def _silence_rollout_progress() -> None:
    import lerobot.scripts.lerobot_eval as lerobot_eval
    from tqdm import trange

    def quiet(*args, **kwargs):
        kwargs["disable"] = True
        return trange(*args, **kwargs)

    lerobot_eval.trange = quiet


def output_root() -> Path:
    path = results_dir() / "general_task_benchmark" / "rts_validation_calibration"
    if "holdout10" in path.parts or "online_eval" in path.parts:
        raise SystemExit(f"refusing to write calibration logs to {path}")
    return path


def held_out_tasks() -> list[str]:
    path = results_dir() / "general_task_benchmark" / "compressor_holdout10" / "selection.json"
    held = [str(task) for task in json.loads(path.read_text())["held_out"]]
    if len(held) != 10 or len(set(held)) != 10:
        raise SystemExit(f"{path} does not list ten unique held-out tasks")
    return held


def validation_tasks(held: list[str]) -> list[str]:
    blocked = set(held)
    tasks = [task for task in EVAL_TASKS if task not in blocked]
    if len(tasks) != 25 or blocked & set(tasks):
        raise SystemExit("validation tasks must be the 25 evaluation tasks outside the held-out ten")
    return tasks


def canonical_config(config: dict) -> dict:
    return json.loads(json.dumps(config))


def _policy_id() -> str:
    import yaml

    payload = yaml.safe_load((ROOT / "configs" / "general_task_benchmark.yaml").read_text())
    policy = str(payload["policy"])
    if policy != "lerobot/smolvla_metaworld":
        raise SystemExit(f"expected frozen lerobot/smolvla_metaworld, found {policy}")
    return policy


def gate_config(name: str, calibrated: float | None) -> dict:
    threshold = {
        "gate-none": None,
        "gate-published": PUBLISHED_RTS["threshold"],
        "gate-calibrated": calibrated,
    }[name]
    config = dict(PUBLISHED_RTS)
    config["threshold"] = threshold
    return canonical_config(config)


def config_from(base: dict, **overrides) -> dict:
    config = dict(base)
    config.update(overrides)
    return canonical_config(config)


def validation_episode_ids(manifest: dict, held: set[str]) -> list[str]:
    task = str(manifest.get("task") or "")
    if task in held:
        raise SystemExit(f"{task} is held out")
    episode_ids = [str(episode_id) for episode_id in manifest["roles"][SPLIT][:EPISODES]]
    if len(episode_ids) != EPISODES or len(set(episode_ids)) != EPISODES:
        raise SystemExit(f"{task} does not have {EPISODES} unique {SPLIT} episodes")
    online = {str(episode_id) for episode_id in manifest["roles"]["online_eval"]}
    if set(episode_ids) & online:
        raise SystemExit(f"{task} validation ids overlap online_eval")
    memory = {str(episode_id) for episode_id in manifest["roles"]["memory_pool"]}
    if set(episode_ids) & memory:
        raise SystemExit(f"{task} validation ids overlap memory_pool")
    return episode_ids


def log_path(root: Path, config_name: str, task: str) -> Path:
    return root / "logs" / config_name / f"{task}.jsonl"


def completed_rows(path: Path, episode_ids: list[str], config: dict, task: str) -> list[dict] | None:
    if not path.exists():
        return None
    rows = read_jsonl(path)
    wanted = set(episode_ids)
    by_id: dict[str, dict] = {}
    for row in rows:
        episode_id = str(row["episode_id"])
        if episode_id not in wanted:
            raise SystemExit(f"{path} contains {episode_id}, which is outside the validation split")
        if episode_id in by_id:
            raise SystemExit(f"{path} repeats {episode_id}")
        if row.get("task") != task or row.get("config_name") != path.parent.name:
            raise SystemExit(f"{path} row identity does not match {task}")
        if row.get("config") != config:
            raise SystemExit(f"{path} was written with a different config")
        by_id[episode_id] = row
    if any(episode_id not in by_id for episode_id in episode_ids):
        return None
    return [by_id[episode_id] for episode_id in episode_ids]


def config_complete(root: Path, config_name: str, config: dict, tasks: list[str], held: set[str]) -> bool:
    for task in tasks:
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        episode_ids = validation_episode_ids(manifest, held)
        if completed_rows(log_path(root, config_name, task), episode_ids, config, task) is None:
            return False
    return True


def score_config(root: Path, config_name: str, config: dict, tasks: list[str], held: set[str]) -> dict:
    per_task = {}
    total = 0
    replans = 0
    injections = 0
    for task in tasks:
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        episode_ids = validation_episode_ids(manifest, held)
        rows = completed_rows(log_path(root, config_name, task), episode_ids, config, task)
        if rows is None:
            raise SystemExit(f"{config_name} is incomplete for {task}")
        successes = sum(bool(row["success"]) for row in rows)
        total += successes
        replans += sum(int(row["n_replans"]) for row in rows)
        injections += sum(int(row["n_injections"]) for row in rows)
        per_task[task] = {"successes": successes, "n": len(rows), "rate": successes / len(rows)}
    n = len(tasks) * EPISODES
    return {
        "config_name": config_name,
        "total_successes": total,
        "n_episodes": n,
        "macro_success": total / n,
        "injection_rate": None if replans == 0 else injections / replans,
        "per_task": per_task,
        "config": config,
    }


def collect_top1(root: Path, tasks: list[str], held: set[str]) -> list[float]:
    config = gate_config("gate-none", None)
    cosines: list[float] = []
    for task in tasks:
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        episode_ids = validation_episode_ids(manifest, held)
        rows = completed_rows(log_path(root, "gate-none", task), episode_ids, config, task)
        if rows is None:
            raise SystemExit(f"gate-none is incomplete for {task}")
        for row in rows:
            cosines.extend(float(value) for value in row["top1_cosines"])
    if not cosines:
        raise SystemExit("gate-none recorded no retrieval cosines")
    return cosines


def write_threshold(root: Path, tasks: list[str], held: set[str]) -> dict:
    """Write the cosine quantile and the no-inject facts. This does not read success."""
    cosines = collect_top1(root, tasks, held)
    threshold = float(canonical_config({"threshold": cosine_quantile_threshold(cosines, THRESHOLD_QUANTILE)})["threshold"])
    maximum = float(max(cosines))
    payload = {
        "rule": (
            "numpy linear quantile at 0.10 of per-replan top-1 cosine from gate-none; "
            "computed before any success comparison"
        ),
        "quantile": THRESHOLD_QUANTILE,
        "threshold": threshold,
        "n_replans": len(cosines),
        "min": float(min(cosines)),
        "median": float(sorted(cosines)[len(cosines) // 2]),
        "max": maximum,
        "adaptive_always_falls_back": retrieval_cannot_inject(maximum, threshold=None, adaptive=True),
        "published_threshold_rejects_all": retrieval_cannot_inject(
            maximum, threshold=PUBLISHED_RTS["threshold"], adaptive=False
        ),
    }
    path = root / "threshold.json"
    if path.exists():
        previous = json.loads(path.read_text())
        if abs(float(previous["threshold"]) - threshold) > 1e-12:
            raise SystemExit(f"{path} does not match the gate-none cosines")
        if previous.get("adaptive_always_falls_back") != payload["adaptive_always_falls_back"]:
            raise SystemExit(f"{path} does not match the adaptive fallback fact")
        return payload
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"calibrated threshold {threshold:.6f} from {len(cosines)} top-1 cosines "
        f"(min {payload['min']:.4f}, max {maximum:.4f}); "
        f"adaptive_always_falls_back={payload['adaptive_always_falls_back']}",
        flush=True,
    )
    return payload


def hidden_bank(root: Path, task: str, episode_ids: list[str]) -> dict:
    pool_path = results_dir() / "general_task_benchmark" / "banks" / task / "m300.npz"
    if not pool_path.exists():
        raise SystemExit(f"missing published m300 bank {pool_path}")
    pool = load_bank(pool_path)
    unique = list(dict.fromkeys(pool["episode_id"]))
    nested = nested_memory_episodes(unique, NESTED_SIZES, ACQUISITION_SEED)
    expert_ids = list(nested[MEMORY_SIZE])
    if len(expert_ids) != MEMORY_SIZE:
        raise SystemExit(f"{task} nested E50 has {len(expert_ids)} episodes")
    assert_episode_roles_disjoint(expert_ids, episode_ids)
    cache = root / "banks" / f"{task}_e50_prefix960.npz"
    if cache.exists():
        bank = load_bank(cache)
        if set(bank["episode_id"]) != set(expert_ids) or int(bank["z"].shape[-1]) != KEY_DIM:
            raise SystemExit(f"{cache} does not match nested E50 prefix keys")
        return bank
    reference = materialize_condition(pool, expert_ids)
    dataset = dataset_dir_for(task)
    episodes = {
        episode_id: load_episode_arrays(dataset, episode_id, "features_last_h") for episode_id in expert_ids
    }
    bank = raw_hidden_bank(reference, episodes)
    if int(bank["z"].shape[-1]) != KEY_DIM:
        raise SystemExit(f"{task} prefix key dim is {tuple(bank['z'].shape)}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    import numpy as np

    np.savez_compressed(
        cache,
        z=bank["z"].numpy().astype("float32"),
        action_chunk=bank["action_chunk"].numpy().astype("float32"),
        timestep=np.asarray(bank["timestep"], dtype=np.int32),
        episode_id=np.asarray(bank["episode_id"]),
    )
    print(f"wrote {cache}: {MEMORY_SIZE} episodes, {len(bank['episode_id'])} windows", flush=True)
    return load_bank(cache)


def l2_key(hidden):
    import torch

    flat = hidden.float().reshape(hidden.shape[0], -1)
    return torch.nn.functional.normalize(flat, dim=-1)


def episode_record(task: str, config_name: str, config: dict, episode_id: str, seed: int, episode: dict, adapter) -> dict:
    plans = list(adapter.plan_log)
    if not plans:
        raise SystemExit(f"{task} {episode_id} produced no retrieval plans")
    injections = [plan for plan in plans if plan["injected"]]
    t0_values = [float(plan["t0"]) for plan in injections if plan["t0"] is not None]
    cosines = [None if plan["top1_cosine"] is None else float(plan["top1_cosine"]) for plan in plans]
    return {
        "protocol": PROTOCOL,
        "config_name": config_name,
        "config": config,
        "task": task,
        "split": SPLIT,
        "episode_id": episode_id,
        "seed": int(seed),
        "success": bool(episode["success"]),
        "n_steps": int(episode["n_steps"]),
        "memory_size": MEMORY_SIZE,
        "n_memory_episodes": MEMORY_SIZE,
        "embedding_dim": KEY_DIM,
        "key": "pooled_prefix_960_l2",
        "n_replans": len(plans),
        "n_injections": len(injections),
        "n_fallbacks": len(plans) - len(injections),
        "mean_injected_t0": None if not t0_values else float(sum(t0_values) / len(t0_values)),
        "top1_cosines": cosines,
        "n_flow_evals": int(adapter.n_flow_evals),
    }


def run_config(
    root: Path,
    config_name: str,
    config: dict,
    tasks: list[str],
    held: set[str],
    device: str,
    max_episodes: int | None,
) -> None:
    if any(task in held for task in tasks):
        raise SystemExit("refusing to roll out a held-out task")
    for task in tasks:
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        episode_ids = validation_episode_ids(manifest, held)
        wanted = episode_ids if max_episodes is None else episode_ids[:max_episodes]
        path = log_path(root, config_name, task)
        existing = read_jsonl(path) if path.exists() else []
        for row in existing:
            if row.get("config") != config or row.get("config_name") != config_name:
                raise SystemExit(f"{path} was written with a different config")
        done = {str(row["episode_id"]) for row in existing}
        if set(wanted) <= done:
            print(f"skip {config_name} {task}", flush=True)
            continue
        bank = hidden_bank(root, task, episode_ids)
        runtime = load_runtime(task, _policy_id(), device)
        policy = runtime["policy"]
        if int(policy.config.chunk_size) != CHUNK_SIZE:
            raise SystemExit(f"{task} chunk size is {policy.config.chunk_size}, expected {CHUNK_SIZE}")
        policy.config.n_action_steps = REPLAN_INTERVAL
        policy.reset()
        adapter = RetrieveThenSteerAdapter(
            policy,
            bank["z"].detach().cpu().numpy(),
            bank["action_chunk"].detach().cpu().numpy(),
            key_transform=l2_key,
            episode_ids=list(bank["episode_id"]),
            timesteps=[int(value) for value in bank["timestep"].tolist()],
            t0=float(config["t0"]),
            num_steps=int(config["num_steps"]),
            config=config,
            published_gate=True,
        )
        adapter.install()
        try:
            for episode_id in wanted:
                if episode_id in done:
                    continue
                record = manifest["episodes"][episode_id]
                episode = _rollout(
                    runtime,
                    int(record["seed"]),
                    int(record["seed"]),
                    None,
                    expected_fingerprint=str(record["config_fingerprint"]),
                    fingerprint_version=int(record.get("fingerprint_version") or manifest.get("fingerprint_version") or 1),
                    task=task,
                )
                stored = episode_record(task, config_name, config, episode_id, int(record["seed"]), episode, adapter)
                append_unique_jsonl(path, stored, "episode_id")
                print(
                    f"{config_name} {task} {episode_id}: success={stored['success']} "
                    f"steps={stored['n_steps']} inject={stored['n_injections']}/{stored['n_replans']}",
                    flush=True,
                )
        finally:
            adapter.uninstall()
            runtime["env"].close()


def acquire_lock(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    lock = root / "run.lock"
    if lock.exists():
        pid = lock.read_text().strip()
        if pid.isdigit() and Path(f"/proc/{pid}").exists() and int(pid) != os.getpid():
            raise SystemExit(f"calibration already running as pid {pid}")
    lock.write_text(str(os.getpid()))


def release_lock(root: Path) -> None:
    lock = root / "run.lock"
    if lock.exists() and lock.read_text().strip() == str(os.getpid()):
        lock.unlink()


def write_summary(root: Path, payload: dict) -> None:
    (root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")


def markdown_report(payload: dict) -> str:
    lines = [
        "# RTS validation calibration",
        "",
        "Staged calibration on the first 30 `compressor_val` episodes of the 25 evaluation tasks outside the held-out ten. "
        "The winner is the highest total validation success. An exact tie keeps the published setting. "
        "The ten held-out `online_eval` episodes were not rolled out.",
        "",
        f"Calibrated threshold: `{payload['calibrated_threshold']}` "
        f"(10th percentile of gate-none top-1 cosine, n={payload['n_threshold_cosines']}).",
        "",
        (
            "A config marked inert reuses another log because the recorded top-1 cosines "
            "already prove that config cannot inject a memory prior."
            if any(row.get("inert") for row in payload["configs"])
            else "No cell was inert. Where the log directory differs from the config name, that row is the earlier run of the same settings, not a second sample."
        ),
        "",
        f"Frozen config: `{payload['frozen']['config_name']}` "
        f"with macro success {payload['frozen']['macro_success']:.4f} "
        f"({payload['frozen']['total_successes']}/{payload['frozen']['n_episodes']}).",
        "",
        "| Config | Logs | Successes | Macro | Injection rate | Rollout |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for row in payload["configs"]:
        rate = "n/a" if row["injection_rate"] is None else f"{row['injection_rate']:.3f}"
        note = "inert" if row.get("inert") else "rolled out"
        lines.append(
            f"| {row['reported_name']} | {row['logs']} | {row['total_successes']}/{row['n_episodes']} | "
            f"{row['macro_success']:.4f} | {rate} | {note} |"
        )
    lines.extend(["", "## Per-task success", "", "| Task | " + " | ".join(row["reported_name"] for row in payload["configs"]) + " |",
                   "| --- | " + " | ".join("---:" for _ in payload["configs"]) + " |"])
    tasks = list(payload["configs"][0]["per_task"])
    for task in tasks:
        cells = [f"{payload['configs'][index]['per_task'][task]['successes']}" for index in range(len(payload["configs"]))]
        lines.append("| " + task + " | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "Keys are L2-normalized 960-D pooled SmolVLA prefixes. Memory is nested seed-0 E50 from the published m300 banks. "
            "Replan interval is 20 and the action chunk is 50. PCA and SmolVLA were not retrained.",
            "",
            f"Upstream commit `{UPSTREAM_COMMIT}`. SmolVLA uses 10 Euler steps rather than the released json's 8, "
            "and 4-D actions use the linear elite mean. Both differences are the audit's documented architecture limits.",
            "",
        ]
    )
    return "\n".join(lines)


def orchestrate(device: str) -> None:
    root = output_root()
    held = held_out_tasks()
    held_set = set(held)
    tasks = validation_tasks(held)
    acquire_lock(root)
    try:
        none_cfg = gate_config("gate-none", None)
        run_config(root, "gate-none", none_cfg, tasks, held_set, device, None)
        facts = write_threshold(root, tasks, held_set)
        calibrated = float(facts["threshold"])
        maximum = float(facts["max"])
        unsteered = {"logs": None, "config": None}
        if retrieval_cannot_inject(maximum, threshold=none_cfg["threshold"], adaptive=bool(none_cfg["adaptive_t0"])):
            unsteered = {"logs": "gate-none", "config": none_cfg}

        def materialize(name: str, config: dict) -> tuple[str, dict, bool]:
            inert = retrieval_cannot_inject(
                maximum,
                threshold=config["threshold"],
                adaptive=bool(config["adaptive_t0"]),
            )
            if not inert:
                run_config(root, name, config, tasks, held_set, device, None)
                return name, config, False
            if unsteered["logs"] is None:
                run_config(root, name, config, tasks, held_set, device, None)
                unsteered["logs"] = name
                unsteered["config"] = config
            return str(unsteered["logs"]), dict(unsteered["config"]), True

        def cell(reported_name: str, logs: str, log_config: dict, reported_config: dict, inert: bool) -> dict:
            scored = score_config(root, logs, log_config, tasks, held_set)
            scored["reported_name"] = reported_name
            scored["logs"] = logs
            scored["stored_config"] = log_config
            scored["config"] = reported_config
            scored["inert"] = inert
            scored["reused_from"] = logs if inert or logs != reported_name else None
            return scored

        fixed_cfgs = {
            name: config_from(none_cfg, adaptive_t0=False, t0=t0, fixed_t0=t0) for name, t0 in FIXED_T0.items()
        }
        fixed_logs = {}
        for name, config in fixed_cfgs.items():
            logs, log_config, inert = materialize(name, config)
            fixed_logs[name] = (logs, log_config, inert, config)
        adaptive_cell = cell("inject-adaptive", "gate-none", none_cfg, none_cfg, unsteered["logs"] == "gate-none")
        inject_cells = {"inject-adaptive": adaptive_cell}
        for name, (logs, log_config, inert, config) in fixed_logs.items():
            inject_cells[name] = cell(name, logs, log_config, config, inert)
        inject_scores = {name: row["total_successes"] for name, row in inject_cells.items()}
        inject_winner = prefer_highest(inject_scores, INJECT_PREFERENCE)
        inject_row = inject_cells[inject_winner]
        inject_cfg = inject_row["config"]
        print(f"injection winner {inject_winner} successes {inject_scores}", flush=True)

        if inject_winner == "inject-adaptive":
            gate_none_logs, gate_none_stored, gate_none_inert = "gate-none", none_cfg, bool(adaptive_cell["inert"])
        else:
            gate_none_logs, gate_none_stored, gate_none_inert, _fixed = fixed_logs[inject_winner]
        gate_cells = {
            "gate-none": cell(
                "gate-none",
                gate_none_logs,
                gate_none_stored,
                config_from(inject_cfg, threshold=None),
                gate_none_inert,
            )
        }
        for name, config in (
            ("gate-published", config_from(inject_cfg, threshold=PUBLISHED_RTS["threshold"])),
            ("gate-calibrated", config_from(inject_cfg, threshold=calibrated)),
        ):
            logs, stored, inert = materialize(name, config)
            gate_cells[name] = cell(name, logs, stored, config, inert)
        gate_scores = {name: row["total_successes"] for name, row in gate_cells.items()}
        gate_winner = prefer_highest(gate_scores, GATE_PREFERENCE)
        gate_cfg = gate_cells[gate_winner]["config"]
        print(f"gate winner {gate_winner} successes {gate_scores}", flush=True)

        topk_cfgs = {"topk-5": config_from(gate_cfg, top_k=5), "topk-20": config_from(gate_cfg, top_k=20)}
        topk_cells = {
            "topk-10": cell(
                "topk-10",
                gate_cells[gate_winner]["logs"],
                gate_cells[gate_winner]["stored_config"],
                gate_cfg,
                bool(gate_cells[gate_winner]["inert"]),
            )
        }
        for name, config in topk_cfgs.items():
            logs, log_config, inert = materialize(name, config)
            topk_cells[name] = cell(name, logs, log_config, config, inert)
        topk_scores = {name: row["total_successes"] for name, row in topk_cells.items()}
        topk_winner = prefer_highest(topk_scores, TOPK_PREFERENCE)
        topk_cfg = topk_cells[topk_winner]["config"]
        print(f"topk winner {topk_winner} successes {topk_scores}", flush=True)

        dtw_off = config_from(topk_cfg, dtw_filter=False)
        dtw_logs, dtw_log_config, dtw_inert = materialize("dtw-off", dtw_off)
        dtw_cells = {
            "dtw-published": cell(
                "dtw-published",
                topk_cells[topk_winner]["logs"],
                topk_cells[topk_winner]["stored_config"],
                topk_cfg,
                bool(topk_cells[topk_winner]["inert"]),
            ),
            "dtw-off": cell("dtw-off", dtw_logs, dtw_log_config, dtw_off, dtw_inert),
        }
        dtw_scores = {name: row["total_successes"] for name, row in dtw_cells.items()}
        dtw_winner = prefer_highest(dtw_scores, DTW_PREFERENCE)
        frozen_row = dtw_cells[dtw_winner]
        print(f"dtw winner {dtw_winner} successes {dtw_scores}", flush=True)

        rows = [
            adaptive_cell,
            *[inject_cells[name] for name in FIXED_T0],
            *[gate_cells[name] for name in GATE_PREFERENCE],
            *[topk_cells[name] for name in TOPK_PREFERENCE],
            *[dtw_cells[name] for name in DTW_PREFERENCE],
        ]
        payload = {
            "protocol": PROTOCOL,
            "complete": True,
            "upstream_commit": UPSTREAM_COMMIT,
            "held_out_excluded": held,
            "tasks": tasks,
            "split": SPLIT,
            "episodes_per_task": EPISODES,
            "calibrated_threshold": calibrated,
            "n_threshold_cosines": facts["n_replans"],
            "cosine_facts": facts,
            "stage_winners": {
                "injection": inject_winner,
                "gate": gate_winner,
                "topk": topk_winner,
                "dtw": dtw_winner,
            },
            "stage_successes": {
                "injection": inject_scores,
                "gate": gate_scores,
                "topk": topk_scores,
                "dtw": dtw_scores,
            },
            "frozen": {
                "config_name": dtw_winner,
                "logs": frozen_row["logs"],
                "config": frozen_row["config"],
                "total_successes": frozen_row["total_successes"],
                "n_episodes": frozen_row["n_episodes"],
                "macro_success": frozen_row["macro_success"],
                "inert": frozen_row["inert"],
            },
            "configs": rows,
        }
        write_summary(root, payload)
        (root / "frozen_config.json").write_text(json.dumps(payload["frozen"], indent=2) + "\n")
        report = ROOT / "experiments" / "RTS_CALIBRATION.md"
        report.write_text(markdown_report(payload))
        print(f"froze {dtw_winner} macro {frozen_row['macro_success']:.4f}", flush=True)
        print("RTS_VALIDATION_CALIBRATION_DONE", flush=True)
    finally:
        release_lock(root)


def main() -> int:
    _silence_rollout_progress()
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--only", default=None, help="Run one named config. Does not freeze a winner.")
    args = parser.parse_args()
    apply_default_env()
    if CHUNK_SIZE != 50 or REPLAN_INTERVAL != 20:
        raise SystemExit("calibration expects chunk 50 and replan 20")
    root = output_root()
    held = held_out_tasks()
    if args.tasks or args.max_episodes is not None or args.only:
        tasks = validation_tasks(held)
        if args.tasks:
            unknown = [task for task in args.tasks if task not in tasks]
            if unknown:
                raise SystemExit(f"refusing tasks outside the validation set: {unknown}")
            tasks = list(args.tasks)
        if args.only != "gate-none":
            raise SystemExit("a partial run may only execute gate-none; the full grid is the default")
        acquire_lock(root)
        try:
            run_config(root, "gate-none", gate_config("gate-none", None), tasks, set(held), args.device, args.max_episodes)
        finally:
            release_lock(root)
        print("RTS_VALIDATION_SLICE_DONE", flush=True)
        return 0
    orchestrate(args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
