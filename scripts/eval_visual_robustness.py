#!/usr/bin/env python3
"""Thirty-episode fixed-memory screen under visual shift.

The publication spec asks for five held-out tasks that cover manipulation
type and the frozen difficulty tiers, chosen without looking at robustness,
plus push-wall as a diagnostic. The five are the first holdout task in each
frozen tier, in roster order, then the next holdout tasks whose manipulation
family is still missing:

- plate-slide-v3 (medium, slide)
- handle-pull-v3 (hard, pull)
- reach-v3 (very hard, reach)
- sweep-into-v3 (medium, sweep)
- drawer-open-v3 (medium, drawer)

push-wall-v3 (medium, push) is the extra diagnostic. The sensitivity table
is not an input.

Methods are Base, RTS-Calibrated, Ours-960D, and Ours-PCA8. Memory is the
published seed-0 expert-50 bank. The original-appearance rows are the first
30 ``online_eval`` episodes of the finished fixed-memory logs. This script
does not rewrite those files. Perturbed episodes use the same seeds.

PCA, SmolVLA, and the frozen RTS configuration are not changed.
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

from robot_memory.continual import REPLAN_INTERVAL, assert_episode_roles_disjoint  # noqa: E402
from robot_memory.general_benchmark import append_unique_jsonl, read_jsonl  # noqa: E402
from robot_memory.linear_projections import apply_pca, load_pca  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.memory_bank import load_bank  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.policy_runtime import load_runtime  # noqa: E402
from robot_memory.rts_steering import RetrieveThenSteerAdapter  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from robot_memory.visual_shift import (  # noqa: E402
    PersistentAppearance,
    image_change,
    refresh_renderer,
    replace_pixels,
    visual_conditions,
)
from eval_cross_task_smoothness import _silence_rollout_progress  # noqa: E402
from eval_ema_holdout10_e50_full_h import _make_full_h_steerer  # noqa: E402
from eval_ema_intention_m50 import CHUNK, _plans  # noqa: E402
from eval_holdout10_fixed_memory import (  # noqa: E402
    PRIMARY_SEED,
    PRIMARY_SIZE,
    _as_numpy,
    _assert_seed0_matches_published,
    _l2_key,
    _nested,
    _rates,
    load_frozen_config,
)
from eval_holdout10_representation_ablation import _diagnostics, _make_projected_steerer  # noqa: E402
from eval_kv_steering import _rollout  # noqa: E402
from eval_schedule_grid import _complete  # noqa: E402
from run_ema_compressor_task_holdout import holdout_root  # noqa: E402

PROTOCOL = "visual-robustness-screen"
SCREEN_EPISODES = 30
# Frozen-roster order. Not chosen from the sensitivity results.
SCREEN_TASKS = (
    "plate-slide-v3",
    "handle-pull-v3",
    "reach-v3",
    "sweep-into-v3",
    "drawer-open-v3",
    "push-wall-v3",
)
METHODS = ("base", "rts_calibrated", "ours_960d", "ours_pca8")
SELECTION = {
    "plate-slide-v3": "medium, slide; first holdout task in the frozen medium roster",
    "handle-pull-v3": "hard, pull; first holdout task in the frozen hard roster",
    "reach-v3": "very hard, reach; the only holdout task in the frozen very-hard roster",
    "sweep-into-v3": "medium, sweep; next holdout task with a new manipulation family",
    "drawer-open-v3": "medium, drawer; next holdout task with a new manipulation family",
    "push-wall-v3": "medium, push; diagnostic required in addition to the five",
}


def _output() -> Path:
    return results_dir() / "general_task_benchmark" / "visual_robustness"


def _log_path(condition: str, method: str, task: str) -> Path:
    return _output() / "logs" / condition / method / f"{task}.jsonl"


def _original_log(method: str, task: str) -> Path:
    root = results_dir() / "general_task_benchmark"
    if method == "base":
        return root / "sync20_mask25" / task / "base_a20.jsonl"
    if method == "rts_calibrated":
        return root / "holdout10_fixed_memory" / "logs" / "rts_calibrated" / "n50" / "seed0" / f"{task}.jsonl"
    if method == "ours_960d":
        return holdout_root() / "e50_full_h" / f"{task}.jsonl"
    if method == "ours_pca8":
        return root / "holdout10_representation_ablation" / "eval" / "pca8" / "n50" / f"{task}.jsonl"
    raise ValueError(method)


def _online_ids(task: str) -> tuple[dict, list[str]]:
    manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
    ids = list(manifest["roles"]["online_eval"])[:SCREEN_EPISODES]
    if len(ids) != SCREEN_EPISODES:
        raise SystemExit(f"{task} has {len(ids)} online_eval episodes")
    return manifest, ids


def _bind(runtime, edit: PersistentAppearance) -> None:
    env = runtime["env"]
    if getattr(env, "_visual_bound", False):
        return
    original_reset = env.reset
    original_step = env.step

    def reset(*args, **kwargs):
        observation, info = original_reset(*args, **kwargs)
        refresh_renderer(env)
        if edit.condition == "original":
            return observation, info
        return replace_pixels(observation, edit.apply(env)), info

    def step(action):
        observation, reward, terminated, truncated, info = original_step(action)
        if edit.condition == "original":
            return observation, reward, terminated, truncated, info
        return replace_pixels(observation, edit.apply(env)), reward, terminated, truncated, info

    env.reset = reset
    env.step = step
    env._visual_original_reset = original_reset
    env._visual_bound = True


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
                raise SystemExit(f"visual robustness is already running as pid {pid}")
    lock.write_text(str(os.getpid()))


def _release_lock() -> None:
    lock = _output() / "run.lock"
    if lock.exists() and lock.read_text().strip() == str(os.getpid()):
        lock.unlink()


def _load_memory(task: str, manifest: dict, projection: dict) -> tuple[dict, dict, list[str]]:
    pool = load_bank(holdout_root() / "banks" / task / "m300.npz")
    expert_ids = _nested(pool, PRIMARY_SEED)[PRIMARY_SIZE]
    _assert_seed0_matches_published(task, expert_ids)
    pca_bank = load_bank(
        results_dir()
        / "general_task_benchmark"
        / "holdout10_representation_ablation"
        / "banks"
        / "pca8"
        / f"{task}_e50.npz"
    )
    full_bank = load_bank(holdout_root() / "e50_full_h" / "banks" / f"{task}_e50.npz")
    for bank, width in ((pca_bank, 8), (full_bank, 960)):
        if set(bank["episode_id"]) != set(expert_ids) or int(bank["z"].shape[-1]) != width:
            raise SystemExit(f"{task} published bank is not seed-0 E50 width {width}")
    if int(np.asarray(projection["components"]).shape[0]) != 8:
        raise SystemExit("PCA fit is not width 8")
    del manifest
    return pca_bank, full_bank, expert_ids


def _base_record(task: str, condition: str, episode_id: str, seed: int, episode: dict, wall: float) -> dict:
    return {
        "protocol": PROTOCOL,
        "method": "base",
        "condition": condition,
        "task": task,
        "memory_size": 0,
        "episode_id": episode_id,
        "seed": seed,
        "success": bool(episode["success"]),
        "n_steps": int(episode["n_steps"]),
        "wall_seconds": wall,
    }


def _memory_record(method: str, condition: str, task: str, episode_id: str, seed: int, episode: dict, bank, wall: float, extra: dict) -> dict:
    row = {
        "protocol": PROTOCOL,
        "method": method,
        "condition": condition,
        "task": task,
        "memory_size": PRIMARY_SIZE,
        "acquisition_seed": PRIMARY_SEED,
        "episode_id": episode_id,
        "seed": seed,
        "success": bool(episode["success"]),
        "n_steps": int(episode["n_steps"]),
        "n_memory_episodes": len(set(bank["episode_id"])),
        "n_memory_windows": len(bank["episode_id"]),
        "embedding_dim": int(bank["z"].shape[-1]),
        "wall_seconds": wall,
    }
    row.update(extra)
    return row


def _conditions_for_task(task: str) -> list[str]:
    """Read the three unseen colors from the task model, without loading SmolVLA."""
    from lerobot.envs.metaworld import MetaworldEnv

    env = MetaworldEnv(task=task, obs_type="pixels_agent_pos", render_mode="rgb_array")
    try:
        env.reset(seed=0)
        return visual_conditions(env._env.model)
    finally:
        env.close()


def evaluate(tasks: list[str], requested: list[str] | None, methods: list[str], device: str, limit: int | None) -> None:
    import yaml

    frozen = load_frozen_config()
    projection = load_pca(
        results_dir() / "general_task_benchmark" / "holdout10_representation_ablation" / "projections" / "pca8.npz"
    )
    rates = _rates(results_dir() / "general_task_benchmark" / "steering_manifest.json")
    config = yaml.safe_load((ROOT / "configs" / "general_task_benchmark.yaml").read_text())
    rolled = 0
    for task in tasks:
        manifest, online_ids = _online_ids(task)
        available = _conditions_for_task(task)
        if requested is None:
            task_conditions = available
        else:
            unknown = [condition for condition in requested if condition not in available]
            if unknown:
                raise SystemExit(f"{task} has no conditions {unknown}; available {available}")
            task_conditions = [condition for condition in available if condition in requested]
        if all(
            _complete(_log_path(condition, method, task), online_ids) is not None
            for condition in task_conditions
            for method in methods
        ):
            print(f"skip {task}", flush=True)
            write_report(tasks)
            continue
        pca_bank, full_bank, expert_ids = _load_memory(task, manifest, projection)
        assert_episode_roles_disjoint(expert_ids, online_ids)
        runtime = load_runtime(task, config["policy"], device)
        policy = runtime["policy"]
        if int(policy.config.chunk_size) != CHUNK:
            raise SystemExit(f"{task} chunk size is {policy.config.chunk_size}")
        policy.config.n_action_steps = REPLAN_INTERVAL
        policy.eval()
        edit = PersistentAppearance(task_conditions[0])
        _bind(runtime, edit)
        transform = lambda hidden, projection=projection: apply_pca(hidden, projection)  # noqa: E731
        try:
            from lerobot.envs.utils import NEW_ROLLOUT_OPTION

            for condition in task_conditions:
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
                for method in methods:
                    log_path = _log_path(condition, method, task)
                    done = {row["episode_id"] for row in (read_jsonl(log_path) if log_path.exists() else [])}
                    for episode_id in online_ids:
                        if episode_id in done:
                            continue
                        if limit is not None and rolled >= limit:
                            write_report(list(SCREEN_TASKS))
                            return
                        record = manifest["episodes"][episode_id]
                        seed = int(record["seed"])
                        started = time.perf_counter()
                        if method == "base":
                            episode = _rollout(
                                runtime,
                                seed,
                                seed,
                                None,
                                expected_fingerprint=str(record["config_fingerprint"]),
                                fingerprint_version=int(
                                    record.get("fingerprint_version") or manifest.get("fingerprint_version") or 1
                                ),
                                task=task,
                            )
                            stored = _base_record(task, condition, episode_id, seed, episode, time.perf_counter() - started)
                        elif method == "rts_calibrated":
                            adapter = RetrieveThenSteerAdapter(
                                policy,
                                _as_numpy(full_bank["z"]),
                                _as_numpy(full_bank["action_chunk"]),
                                key_transform=_l2_key,
                                episode_ids=list(full_bank["episode_id"]),
                                timesteps=[int(value) for value in _as_numpy(full_bank["timestep"]).tolist()],
                                t0=float(frozen["t0"]),
                                num_steps=int(frozen["num_steps"]),
                                config=dict(frozen),
                                published_gate=True,
                            )
                            adapter.install()
                            try:
                                episode = _rollout(
                                    runtime,
                                    seed,
                                    seed,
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
                            injected = [row for row in plans if row.get("injected")]
                            stored = _memory_record(
                                method,
                                condition,
                                task,
                                episode_id,
                                seed,
                                episode,
                                full_bank,
                                time.perf_counter() - started,
                                {
                                    "n_replans": len(plans),
                                    "n_injections": len(injected),
                                    "n_fallbacks": sum(1 for row in plans if row.get("rejected")),
                                    "embedding_dim": 960,
                                },
                            )
                        else:
                            bank = full_bank if method == "ours_960d" else pca_bank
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
                                    seed,
                                    seed,
                                    None,
                                    expected_fingerprint=str(record["config_fingerprint"]),
                                    fingerprint_version=int(
                                        record.get("fingerprint_version") or manifest.get("fingerprint_version") or 1
                                    ),
                                    task=task,
                                )
                            finally:
                                steerer.uninstall()
                            stored = _memory_record(
                                method,
                                condition,
                                task,
                                episode_id,
                                seed,
                                episode,
                                bank,
                                time.perf_counter() - started,
                                _diagnostics(_plans(steerer)),
                            )
                        append_unique_jsonl(log_path, stored, "episode_id")
                        rolled += 1
                        print(
                            f"{condition} {method} {task} {episode_id}: success={stored['success']}",
                            flush=True,
                        )
        finally:
            runtime["env"].close()
        write_report(list(SCREEN_TASKS))


def _rows(task: str, condition: str, method: str, online_ids: list[str]) -> list[dict] | None:
    if condition == "original":
        return _complete(_original_log(method, task), online_ids)
    return _complete(_log_path(condition, method, task), online_ids)


def _rate(rows: list[dict] | None) -> float | None:
    if not rows:
        return None
    return sum(bool(row["success"]) for row in rows) / len(rows)


def _fmt(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.3f}"


def write_report(tasks: list[str]) -> None:
    lines = [
        "# Visual robustness screen",
        "",
        "Thirty paired `online_eval` episodes, seed 0, 50 same-task expert demonstrations. "
        "Base, RTS-Calibrated, Ours-960D, and Ours-PCA8. The original appearance is the "
        "finished fixed-memory log for those episode ids. Perturbations use the same seeds. "
        "PCA, SmolVLA, and the frozen RTS configuration were not changed.",
        "",
        "Tasks follow the frozen roster, not the sensitivity table. One holdout task from "
        "each frozen tier, in roster order, then the next holdout tasks with a new "
        "manipulation family, until five. Push-wall is the additional diagnostic.",
        "",
        "| Task | Why it is in the screen |",
        "|---|---|",
    ]
    for task, reason in SELECTION.items():
        if task in tasks or task in SCREEN_TASKS:
            lines.append(f"| `{task}` | {reason} |")
    lines.extend(
        [
            "",
            "Change vs base is this method minus Base on the same appearance. "
            "Change vs original is this appearance minus the same method on the original appearance. "
            "A negative change vs original is a drop. No task or perturbation was dropped.",
            "",
            "## Absolute success",
            "",
            "| Task | Appearance | Base | RTS-Calibrated | Ours-960D | Ours-PCA8 |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    base_lines: list[str] = []
    drop_lines: list[str] = []
    macros: dict[tuple[str, str], list[float]] = {}
    for task in tasks:
        _manifest, online_ids = _online_ids(task)
        original = {method: _rate(_rows(task, "original", method, online_ids)) for method in METHODS}
        conditions = ["original"]
        sample = _output() / "logs"
        if sample.exists():
            for path in sorted(sample.iterdir()):
                if path.is_dir() and path.name != "original" and (
                    _rows(task, path.name, "base", online_ids) is not None
                    or any(_log_path(path.name, method, task).exists() for method in METHODS)
                ):
                    conditions.append(path.name)
        preferred = [f"object_{name}" for name in ("cyan", "magenta", "orange", "yellow", "blue", "green")]
        preferred += ["background", "lighting"]
        ordered = ["original"] + [condition for condition in preferred if condition in conditions]
        for condition in ordered:
            rates = {method: _rate(_rows(task, condition, method, online_ids)) for method in METHODS}
            if all(value is None for value in rates.values()):
                continue
            lines.append(
                "| "
                + " | ".join(
                    [f"`{task}`", condition, *[_fmt(rates[method]) for method in METHODS]]
                )
                + " |"
            )
            memory = [method for method in METHODS if method != "base"]
            base_lines.append(
                "| "
                + " | ".join(
                    [f"`{task}`", condition]
                    + [
                        _fmt(None if rates[method] is None or rates["base"] is None else rates[method] - rates["base"])
                        for method in memory
                    ]
                )
                + " |"
            )
            drop_lines.append(
                "| "
                + " | ".join(
                    [f"`{task}`", condition]
                    + [
                        _fmt(None if rates[method] is None or original[method] is None else rates[method] - original[method])
                        for method in METHODS
                    ]
                )
                + " |"
            )
            for method, value in rates.items():
                if value is not None:
                    macros.setdefault((condition, method), []).append(value)
    lines.extend(
        [
            "",
            "## Change versus base, same appearance",
            "",
            "| Task | Appearance | RTS-Calibrated | Ours-960D | Ours-PCA8 |",
            "|---|---|---:|---:|---:|",
            *base_lines,
            "",
            "## Change versus the original appearance",
            "",
            "| Task | Appearance | Base | RTS-Calibrated | Ours-960D | Ours-PCA8 |",
            "|---|---|---:|---:|---:|---:|",
            *drop_lines,
            "",
            "## Macro mean of task rates",
            "",
            "| Appearance | Base | RTS-Calibrated | Ours-960D | Ours-PCA8 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    seen = []
    for condition, _method in macros:
        if condition not in seen:
            seen.append(condition)
    for condition in seen:
        cells = []
        for method in METHODS:
            values = macros.get((condition, method), [])
            cells.append(_fmt(sum(values) / len(values) if values else None))
        lines.append("| " + " | ".join([condition, *cells]) + " |")
    lines.append("")
    text = "\n".join(lines) + "\n"
    _output().mkdir(parents=True, exist_ok=True)
    (_output() / "report.md").write_text(text)
    (ROOT / "experiments" / "VISUAL_ROBUSTNESS.md").write_text(text)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tasks", nargs="*")
    parser.add_argument("--conditions", nargs="*")
    parser.add_argument("--methods", nargs="*")
    parser.add_argument("--max-episodes", type=int)
    args = parser.parse_args()
    apply_default_env()
    _silence_rollout_progress()
    tasks = list(args.tasks) if args.tasks else list(SCREEN_TASKS)
    for task in tasks:
        if task not in SCREEN_TASKS:
            raise SystemExit(f"{task} is not in the prespecified screen")
    methods = list(args.methods) if args.methods else list(METHODS)
    for method in methods:
        if method not in METHODS:
            raise SystemExit(f"{method} is not a screen method")
    _output().mkdir(parents=True, exist_ok=True)
    (_output() / "config.json").write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "tasks": list(SCREEN_TASKS),
                "selection": SELECTION,
                "episodes": SCREEN_EPISODES,
                "methods": list(METHODS),
                "memory": "published seed-0 expert 50",
                "original_logs": "finished fixed-memory logs, first 30 online_eval ids",
                "rts": "frozen validation winner",
                "pca": "published pca8.npz",
            },
            indent=2,
        )
        + "\n"
    )
    _acquire_lock()
    try:
        # Conditions that the caller named are checked once the task env exists.
        # None means "whatever visual_conditions returns".
        evaluate(tasks, list(args.conditions) if args.conditions else None, methods, args.device, args.max_episodes)
    finally:
        _release_lock()
    print("VISUAL_ROBUSTNESS_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
