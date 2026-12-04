#!/usr/bin/env python3
"""Intention t<=0.1-off vs existing RtS-adapted on the rest of holdout-10.

The three-task diffusion ablation already has t<=0.1-off on dial-turn, hammer,
and reach. This protocol keeps that arm (intention_k3, nested PCA-8 E50,
velocity steering, gamma=0 at t<=0.1) and evaluates the other seven seed-42
holdout tasks. RtS-adapted numbers are the existing PCA-8 E50 eval; they are
not re-run. Frozen SmolVLA. Not a published VLAC reproduction.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.continual import REPLAN_INTERVAL, assert_episode_roles_disjoint  # noqa: E402
from robot_memory.general_benchmark import append_unique_jsonl, read_jsonl  # noqa: E402
from robot_memory.linear_projections import DEFAULT_PROJECTION_WIDTH  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.policy_runtime import load_runtime  # noqa: E402
from robot_memory.task_roster import tier_of  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from eval_cross_task_smoothness import _silence_rollout_progress  # noqa: E402
from eval_ema_holdout10_e50_full_h import _base_a20  # noqa: E402
from eval_ema_holdout10_one_memory import EPISODES, _held_out, _mean, _rate  # noqa: E402
from eval_ema_intention_m50 import CHUNK, _plans  # noqa: E402
from eval_holdout10_diffusion_ablation import (  # noqa: E402
    STEER_CUTOFF,
    TASKS as ABLATED_TASKS,
    _eval_path as _ablation_eval_path,
    _make_steerer,
    _ours_path,
)
from eval_holdout10_representation_ablation import _pca_path  # noqa: E402
from eval_holdout10_retrieve_then_steer import _eval_path as _rts_eval_path, pca8_bank  # noqa: E402
from eval_kv_steering import _rollout  # noqa: E402
from eval_schedule_grid import _complete  # noqa: E402

PROTOCOL = "holdout10-intention-t01"
METHOD = "intention_steer_t01"
STEER_TIME_MIN = float(STEER_CUTOFF[METHOD])
STEERING_CANDIDATES = ("ours", "t01", "rts")
STEERING_TIE_BREAK = ("ours", "t01", "rts")


def remaining_holdout_tasks(held_out: list[str], ablated: tuple[str, ...] = ABLATED_TASKS) -> list[str]:
    missing = [task for task in ablated if task not in held_out]
    if missing:
        raise ValueError(f"ablated tasks missing from holdout: {missing}")
    return [task for task in held_out if task not in ablated]


def candidate_eval_path(method: str, task: str) -> Path:
    if method == "ours":
        return _ours_path(task)
    if method == "rts":
        return _rts_eval_path(task)
    if method == "t01":
        return _eval_path(task)
    raise ValueError(method)


def select_best_steering(macros: dict[str, float], tie_break: tuple[str, ...] = STEERING_TIE_BREAK) -> str:
    missing = [name for name in tie_break if name not in macros]
    extra = [name for name in macros if name not in tie_break]
    if missing or extra:
        raise ValueError(f"macros must be {list(tie_break)}, got {sorted(macros)}")
    return max(tie_break, key=lambda name: (float(macros[name]), -list(tie_break).index(name)))


def load_steering_macros(held_out: list[str]) -> dict[str, float]:
    macros: dict[str, float] = {}
    for method in STEERING_CANDIDATES:
        rates = []
        for task in held_out:
            path = candidate_eval_path(method, task)
            if not path.exists():
                raise FileNotFoundError(path)
            item = _rate(read_jsonl(path))
            if item["n_episodes"] != EPISODES:
                raise ValueError(f"{method} {task} is {item['n_success']}/{item['n_episodes']}")
            rates.append(float(item["success_rate"]))
        macros[method] = sum(rates) / len(rates)
    return macros


def _output() -> Path:
    return results_dir() / "general_task_benchmark" / "holdout10_intention_t01"


def _eval_path(task: str) -> Path:
    if task in ABLATED_TASKS:
        return _ablation_eval_path(METHOD, task)
    return _output() / "eval" / METHOD / f"{task}.jsonl"


def write_report(held_out: list[str]) -> Path:
    remaining = remaining_holdout_tasks(held_out)
    lines = [
        "# Intention t≤0.1-off on remaining holdout-10 (PCA-8 E50)",
        "",
        "Nested PCA-8 E50, frozen SmolVLA, `intention_k3` (cosine top-3, five-step "
        "direction, steer-25 mask, weight 1.0), velocity steering with gamma=0 at "
        f"t≤{STEER_TIME_MIN:g}. The three diffusion-ablation tasks reuse the existing "
        "`intention_steer_t01` jsonl. RtS-adapted is the existing cosine top-10 + DTW "
        "elite softmax + t0=0.6 eval, not a re-run and not a published VLAC reproduction.",
        "",
        "| Task | Split | Base A20 | Ours PCA-8 | RtS-adapted | t≤0.1 off |",
        "|---|---|---:|---:|---:|---:|",
    ]
    rows = []
    for task in held_out:
        base = _base_a20(task)
        ours = _rate(read_jsonl(_ours_path(task))) if _ours_path(task).exists() else {
            "n_episodes": 0, "n_success": 0, "success_rate": 0.0
        }
        rts = _rate(read_jsonl(_rts_eval_path(task))) if _rts_eval_path(task).exists() else {
            "n_episodes": 0, "n_success": 0, "success_rate": 0.0
        }
        cutoff = _rate(read_jsonl(_eval_path(task))) if _eval_path(task).exists() else {
            "n_episodes": 0, "n_success": 0, "success_rate": 0.0
        }
        split = "ablation" if task in ABLATED_TASKS else "remaining"
        rows.append(
            {
                "task": task,
                "split": split,
                "tier": tier_of(task),
                "base_a20": base,
                "ours": ours,
                "rts": rts,
                "intention_steer_t01": cutoff,
            }
        )

        def cell(item: dict) -> str:
            if not item["n_episodes"]:
                return "—"
            return f"{item['n_success']}/{item['n_episodes']}"

        lines.append(
            f"| `{task}` | {split} | {cell(base)} | {cell(ours)} | {cell(rts)} | {cell(cutoff)} |"
        )

    def macro(subset: list[dict], key: str) -> float | None:
        rates = [row[key]["success_rate"] for row in subset if row[key]["n_episodes"]]
        if len(rates) != len(subset):
            return None
        return sum(rates) / len(rates)

    remaining_rows = [row for row in rows if row["task"] in remaining]
    lines.append("")
    for subset, label in ((remaining_rows, "remaining seven"), (rows, "all ten")):
        parts = []
        for key, name in (
            ("base_a20", "Base A20"),
            ("ours", "Ours PCA-8"),
            ("rts", "RtS-adapted"),
            ("intention_steer_t01", "Intention t≤0.1 off"),
        ):
            value = macro(subset, key)
            if value is not None:
                parts.append(f"{name} {value:.3f}")
        if parts:
            lines.append(f"Macro over the {label}: " + ", ".join(parts) + ".")
    lines.append("")
    report = reports_dir() / "general_task_benchmark" / "holdout10_intention_t01.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n")
    complete = bool(remaining_rows) and all(
        row["intention_steer_t01"]["n_episodes"] == EPISODES for row in remaining_rows
    )
    (_output() / "summary.json").write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "complete": complete,
                "encoder": f"pca{DEFAULT_PROJECTION_WIDTH}",
                "method": METHOD,
                "steer_time_min": STEER_TIME_MIN,
                "ablated_tasks": list(ABLATED_TASKS),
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
    remaining = remaining_holdout_tasks(held_out)
    tasks = list(args.tasks) if args.tasks else list(remaining)
    for task in tasks:
        if task not in remaining:
            raise SystemExit(f"{task} is not a remaining holdout task {remaining}")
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
                "encoder": f"pca{DEFAULT_PROJECTION_WIDTH}",
                "tasks": tasks,
                "method": METHOD,
                "memory": "nested target-task E50 seed 0",
                "replan": REPLAN_INTERVAL,
                "steer_time_min": STEER_TIME_MIN,
                "rts_source": "holdout10_retrieve_then_steer E50, not re-run",
                "ablated_t01_source": "holdout10_diffusion_ablation intention_steer_t01",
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
        bank = pca8_bank(task, manifest)
        assert_episode_roles_disjoint(list(dict.fromkeys(bank["episode_id"])), online_ids)
        runtime = load_runtime(task, config["policy"], args.device)
        policy = runtime["policy"]
        if int(policy.config.chunk_size) != CHUNK:
            raise SystemExit(f"{task} chunk size is {policy.config.chunk_size}")
        policy.config.n_action_steps = REPLAN_INTERVAL
        policy.reset()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            done = {row["episode_id"] for row in (read_jsonl(path) if path.exists() else [])}
            for episode_id in online_ids:
                if episode_id in done:
                    continue
                record = manifest["episodes"][episode_id]
                steerer = _make_steerer(runtime, bank, rates[task], METHOD)
                if steerer.encoder != "projected_h" or steerer.compressor is not None:
                    raise SystemExit(f"{METHOD} is not projected_h")
                if float(steerer.steer_time_min) != STEER_TIME_MIN:
                    raise SystemExit(f"{METHOD} steer_time_min is {steerer.steer_time_min}")
                if steerer.flow_init_t0 is not None:
                    raise SystemExit(f"{METHOD} unexpectedly set flow_init_t0")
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
                    "encoder": f"pca{DEFAULT_PROJECTION_WIDTH}",
                    "task": task,
                    "memory_size": 50,
                    "episode_id": episode_id,
                    "seed": int(record["seed"]),
                    "success": bool(episode["success"]),
                    "n_steps": int(episode["n_steps"]),
                    "n_memory_episodes": len(set(bank["episode_id"])),
                    "n_memory_windows": len(bank["episode_id"]),
                    "embedding_dim": DEFAULT_PROJECTION_WIDTH,
                    "n_steered_chunks": steerer.n_chunks,
                    "steer_time_min": STEER_TIME_MIN,
                    "mean_selected_cosine": _mean(
                        [float(row["selected_cosine"]) for row in plans if row.get("selected_cosine") is not None]
                    ),
                }
                append_unique_jsonl(path, stored, "episode_id")
                print(
                    f"{METHOD} {task} {episode_id}: success={stored['success']} steps={stored['n_steps']}",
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
    if not _pca_path(DEFAULT_PROJECTION_WIDTH).exists():
        raise SystemExit(f"missing PCA-{DEFAULT_PROJECTION_WIDTH}")
    if abs(STEER_TIME_MIN - 0.1) > 1e-9:
        raise SystemExit(f"steer_time_min must be 0.1, got {STEER_TIME_MIN}")
    if args.mode == "report":
        write_report(_held_out())
        return 0
    evaluate(args)
    print("HOLDOUT10_INTENTION_T01_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
