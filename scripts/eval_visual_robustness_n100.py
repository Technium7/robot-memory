#!/usr/bin/env python3
"""Expand the visual robustness screen to 100 paired episodes.

The publication sample size is 100 episodes per task and method on the
prespecified appearances: the original scene, three unseen object colors,
background, and lighting. Tasks are the five frozen-roster holdouts plus
push-wall, which stays a diagnostic and is not folded into the five-task mean.

The first 30 perturbed episodes are copied from the finished screen logs and
are not rolled out again. Episodes 31 through 100 are new. Original appearance
is the finished fixed-memory log for the same 100 ``online_eval`` ids. This
script does not write into ``visual_robustness/`` or ``visual_adaptation/``.
PCA, SmolVLA, and the frozen RTS configuration are not changed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_visual_robustness as screen  # noqa: E402
from robot_memory.continual import REPLAN_INTERVAL, assert_episode_roles_disjoint  # noqa: E402
from robot_memory.general_benchmark import append_unique_jsonl, read_jsonl  # noqa: E402
from robot_memory.linear_projections import apply_pca, load_pca  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.policy_runtime import load_runtime  # noqa: E402
from robot_memory.rts_steering import RetrieveThenSteerAdapter  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from robot_memory.visual_shift import image_change, refresh_renderer  # noqa: E402
from eval_cross_task_smoothness import _silence_rollout_progress  # noqa: E402
from eval_ema_holdout10_e50_full_h import _make_full_h_steerer  # noqa: E402
from eval_ema_intention_m50 import CHUNK, _plans  # noqa: E402
from eval_holdout10_fixed_memory import (  # noqa: E402
    _as_numpy,
    _l2_key,
    load_frozen_config,
)
from eval_holdout10_representation_ablation import _diagnostics  # noqa: E402
from eval_kv_steering import _rollout  # noqa: E402
from eval_schedule_grid import _complete  # noqa: E402

PROTOCOL = "visual-robustness-n100"
EPISODES = 100
PRIMARY_TASKS = screen.SCREEN_TASKS[:5]
DIAGNOSTIC_TASKS = ("push-wall-v3",)
OUTPUT_NAME = "visual_robustness_n100"


def publication_ids(online_ids: list[str]) -> list[str]:
    if len(online_ids) < EPISODES:
        raise SystemExit(f"need {EPISODES} online_eval ids, found {len(online_ids)}")
    return list(online_ids)[:EPISODES]


def output_dir() -> Path:
    return results_dir() / "general_task_benchmark" / OUTPUT_NAME


def log_path(condition: str, method: str, task: str) -> Path:
    path = output_dir() / "logs" / condition / method / f"{task}.jsonl"
    _assert_writable(path)
    return path


def _assert_writable(path: Path) -> None:
    resolved = path.resolve()
    root = (results_dir() / "general_task_benchmark").resolve()
    for name in ("visual_robustness", "visual_adaptation"):
        banned = (root / name).resolve()
        if resolved == banned or banned in resolved.parents:
            raise SystemExit(f"refusing to write {resolved}")


def copy_screen_rows(source: Path, dest: Path, episode_ids: list[str]) -> int:
    """Copy finished screen rows. The source file is only read."""
    if source.resolve() == dest.resolve():
        raise SystemExit(f"refusing to copy {source} onto itself")
    _assert_writable(dest)
    before = source.stat().st_mtime_ns
    rows = read_jsonl(source)
    found: dict[str, dict] = {}
    for row in rows:
        episode_id = str(row["episode_id"])
        if episode_id in found:
            raise SystemExit(f"{source} repeats {episode_id}")
        found[episode_id] = row
    if set(found) != set(episode_ids) or len(found) != len(episode_ids):
        raise SystemExit(f"{source} is not the finished {len(episode_ids)}-episode screen")
    existing = {str(row["episode_id"]) for row in read_jsonl(dest)} if dest.exists() else set()
    copied = 0
    for episode_id in episode_ids:
        if episode_id in existing:
            continue
        stored = dict(found[episode_id])
        stored["reused_from"] = str(source)
        append_unique_jsonl(dest, stored, "episode_id")
        copied += 1
    if source.stat().st_mtime_ns != before:
        raise SystemExit(f"screen log was modified: {source}")
    return copied


def _online(task: str) -> tuple[dict, list[str], list[str]]:
    manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
    ids = publication_ids([str(episode_id) for episode_id in manifest["roles"]["online_eval"]])
    _screen_manifest, screen_ids = screen._online_ids(task)
    del _screen_manifest
    if ids[: screen.SCREEN_EPISODES] != screen_ids:
        raise SystemExit(f"{task} publication ids do not start with the screen")
    return manifest, ids, screen_ids


def _rows(task: str, condition: str, method: str, online_ids: list[str]) -> list[dict] | None:
    if condition == "original":
        return _complete(screen._original_log(method, task), online_ids)
    return _complete(log_path(condition, method, task), online_ids)


def _fmt(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.3f}"


def _rate(rows: list[dict] | None) -> float | None:
    if not rows:
        return None
    return sum(bool(row["success"]) for row in rows) / len(rows)


def write_report(tasks: list[str]) -> None:
    lines = [
        "# Visual robustness at 100 episodes",
        "",
        "One hundred paired `online_eval` episodes, seed 0, 50 same-task expert demonstrations. "
        "Base, RTS-Calibrated, Ours-960D, and Ours-PCA8. The original appearance is the finished "
        "fixed-memory log for those episode ids. The first 30 perturbed episodes are copied from "
        "the 30-episode screen and are not rerun. Episodes 31 through 100 are new. "
        "PCA, SmolVLA, and the frozen RTS configuration were not changed.",
        "",
        "The five tasks are the prespecified frozen-roster holdouts. Push-wall remains the "
        "additional diagnostic and is not included in the five-task macro. No task or "
        "perturbation is dropped. A blank cell is not finished.",
        "",
        "| Task | Why it is in the evaluation |",
        "|---|---|",
    ]
    for task, reason in screen.SELECTION.items():
        lines.append(f"| `{task}` | {reason} |")
    lines.extend(
        [
            "",
            "Change vs base is this method minus Base on the same appearance. "
            "Change vs original is this appearance minus the same method on the original appearance. "
            "A negative change vs original is a drop.",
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
        _manifest, online_ids, _screen_ids = _online(task)
        del _manifest, _screen_ids
        original = {method: _rate(_rows(task, "original", method, online_ids)) for method in screen.METHODS}
        conditions = ["original"]
        sample = output_dir() / "logs"
        if sample.exists():
            for path in sorted(sample.iterdir()):
                if path.is_dir() and path.name != "original":
                    conditions.append(path.name)
        preferred = [f"object_{name}" for name in ("cyan", "magenta", "orange", "yellow", "blue", "green")]
        preferred += ["background", "lighting"]
        ordered = ["original"] + [condition for condition in preferred if condition in conditions]
        for condition in ordered:
            rates = {method: _rate(_rows(task, condition, method, online_ids)) for method in screen.METHODS}
            if all(value is None for value in rates.values()):
                continue
            lines.append(
                "| "
                + " | ".join([f"`{task}`", condition, *[_fmt(rates[method]) for method in screen.METHODS]])
                + " |"
            )
            memory = [method for method in screen.METHODS if method != "base"]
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
                        _fmt(
                            None
                            if rates[method] is None or original[method] is None
                            else rates[method] - original[method]
                        )
                        for method in screen.METHODS
                    ]
                )
                + " |"
            )
            if task in PRIMARY_TASKS:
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
            "## Macro mean of the five prespecified tasks",
            "",
            "Push-wall is omitted here. A cell is blank until all five tasks have 100 episodes.",
            "",
            "| Appearance | Base | RTS-Calibrated | Ours-960D | Ours-PCA8 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    seen: list[str] = []
    for condition, _method in macros:
        if condition not in seen:
            seen.append(condition)
    for condition in seen:
        cells = []
        for method in screen.METHODS:
            values = macros.get((condition, method), [])
            cells.append(_fmt(sum(values) / len(values) if len(values) == len(PRIMARY_TASKS) else None))
        lines.append("| " + " | ".join([condition, *cells]) + " |")
    lines.append("")
    text = "\n".join(lines) + "\n"
    output_dir().mkdir(parents=True, exist_ok=True)
    report = output_dir() / "report.md"
    _assert_writable(report)
    report.write_text(text)
    experiments = ROOT / "experiments" / "VISUAL_ROBUSTNESS_N100.md"
    experiments.write_text(text)


def _acquire_lock() -> None:
    output_dir().mkdir(parents=True, exist_ok=True)
    lock = output_dir() / "run.lock"
    _assert_writable(lock)
    if lock.exists():
        text = lock.read_text().strip()
        pid = int(text) if text.isdigit() else None
        if pid is not None:
            try:
                os.kill(pid, 0)
            except OSError:
                pid = None
            else:
                raise SystemExit(f"visual robustness n100 is already running as pid {pid}")
    lock.write_text(str(os.getpid()))


def _release_lock() -> None:
    lock = output_dir() / "run.lock"
    if lock.exists() and lock.read_text().strip() == str(os.getpid()):
        lock.unlink()


def evaluate(tasks: list[str], requested: list[str] | None, methods: list[str], device: str, limit: int | None) -> None:
    import yaml

    frozen = load_frozen_config()
    projection = load_pca(
        results_dir() / "general_task_benchmark" / "holdout10_representation_ablation" / "projections" / "pca8.npz"
    )
    rates = screen._rates(results_dir() / "general_task_benchmark" / "steering_manifest.json")
    config = yaml.safe_load((ROOT / "configs" / "general_task_benchmark.yaml").read_text())
    rolled = 0
    for task in tasks:
        manifest, online_ids, screen_ids = _online(task)
        available = screen._conditions_for_task(task)
        if requested is None:
            task_conditions = available
        else:
            unknown = [condition for condition in requested if condition not in available]
            if unknown:
                raise SystemExit(f"{task} has no conditions {unknown}; available {available}")
            task_conditions = [condition for condition in available if condition in requested]
        for condition in task_conditions:
            for method in methods:
                copy_screen_rows(screen._log_path(condition, method, task), log_path(condition, method, task), screen_ids)
        if all(
            _complete(log_path(condition, method, task), online_ids) is not None
            for condition in task_conditions
            for method in methods
        ):
            print(f"skip {task}", flush=True)
            write_report(tasks)
            continue
        pca_bank, full_bank, expert_ids = screen._load_memory(task, manifest, projection)
        assert_episode_roles_disjoint(expert_ids, online_ids)
        runtime = load_runtime(task, config["policy"], device)
        policy = runtime["policy"]
        if int(policy.config.chunk_size) != CHUNK:
            raise SystemExit(f"{task} chunk size is {policy.config.chunk_size}")
        policy.config.n_action_steps = REPLAN_INTERVAL
        policy.eval()
        edit = screen.PersistentAppearance(task_conditions[0])
        screen._bind(runtime, edit)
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
                    path = log_path(condition, method, task)
                    done = {row["episode_id"] for row in (read_jsonl(path) if path.exists() else [])}
                    for episode_id in online_ids:
                        if episode_id in done:
                            continue
                        if limit is not None and rolled >= limit:
                            write_report(list(screen.SCREEN_TASKS))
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
                            stored = screen._base_record(
                                task, condition, episode_id, seed, episode, time.perf_counter() - started
                            )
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
                            stored = screen._memory_record(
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
                                steerer = screen._make_projected_steerer(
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
                            stored = screen._memory_record(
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
                        stored["protocol"] = PROTOCOL
                        append_unique_jsonl(path, stored, "episode_id")
                        rolled += 1
                        print(
                            f"{condition} {method} {task} {episode_id}: success={stored['success']}",
                            flush=True,
                        )
        finally:
            runtime["env"].close()
        write_report(list(screen.SCREEN_TASKS))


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
    tasks = list(args.tasks) if args.tasks else list(screen.SCREEN_TASKS)
    for task in tasks:
        if task not in screen.SCREEN_TASKS:
            raise SystemExit(f"{task} is not in the prespecified evaluation")
    methods = list(args.methods) if args.methods else list(screen.METHODS)
    for method in methods:
        if method not in screen.METHODS:
            raise SystemExit(f"{method} is not a prespecified method")
    output_dir().mkdir(parents=True, exist_ok=True)
    (output_dir() / "config.json").write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "tasks": list(screen.SCREEN_TASKS),
                "primary_tasks": list(PRIMARY_TASKS),
                "diagnostic_tasks": list(DIAGNOSTIC_TASKS),
                "episodes": EPISODES,
                "screen_episodes_reused": screen.SCREEN_EPISODES,
                "methods": list(screen.METHODS),
                "memory": "published seed-0 expert 50",
                "original_logs": "finished fixed-memory logs, first 100 online_eval ids",
                "screen_logs": "copied, not rewritten",
                "rts": "frozen validation winner",
                "pca": "published pca8.npz",
            },
            indent=2,
        )
        + "\n"
    )
    _acquire_lock()
    try:
        evaluate(tasks, list(args.conditions) if args.conditions else None, methods, args.device, args.max_episodes)
    finally:
        _release_lock()
    full = (
        tasks == list(screen.SCREEN_TASKS)
        and methods == list(screen.METHODS)
        and not args.conditions
        and args.max_episodes is None
    )
    print("VISUAL_ROBUSTNESS_N100_DONE" if full else "VISUAL_ROBUSTNESS_N100_PARTIAL", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
