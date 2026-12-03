#!/usr/bin/env python3
"""PCA-8 E50 intention_k3 on evaluation tasks outside compressor holdout-10.

Frozen SmolVLA. Frozen 40-task PCA-8 projection (no compressor retraining).
Nested same-task E50 (seed 0) from published per-task m300 banks. Replan 20,
intention_k3, DEFAULT_PROJECTION_WIDTH=8. The ten seed-42 holdout tasks reuse
the published representation-ablation PCA-8 n50 jsonl and are not re-run.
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
from robot_memory.linear_projections import DEFAULT_PROJECTION_WIDTH, load_pca  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.memory_bank import load_bank  # noqa: E402
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.policy_runtime import load_runtime  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS, tier_of  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from eval_cross_task_smoothness import _silence_rollout_progress  # noqa: E402
from eval_ema_holdout10_e50_full_h import _base_a20  # noqa: E402
from eval_ema_holdout10_one_memory import ACQUISITION_SEED, EPISODES, _held_out, _mean, _rate  # noqa: E402
from eval_ema_intention_m50 import CHUNK, _plans  # noqa: E402
from eval_holdout10_representation_ablation import (  # noqa: E402
    SIZES,
    _eval_path as _holdout_eval_path,
    _hidden_pool,
    _key_transform,
    _make_projected_steerer,
    _pca_path,
    _projected_bank,
)
from eval_kv_steering import _rollout  # noqa: E402
from eval_schedule_grid import _complete  # noqa: E402
from run_ema_compressor_task_holdout import holdout_root  # noqa: E402

PROTOCOL = "pca8-e50-remaining-eval"
ENCODER = f"pca{DEFAULT_PROJECTION_WIDTH}"
MEMORY_SIZE = 50


def remaining_eval_tasks(held_out: list[str] | None = None) -> list[str]:
    held = list(held_out if held_out is not None else _held_out())
    missing = [task for task in held if task not in EVAL_TASKS]
    if missing:
        raise ValueError(f"holdout tasks missing from EVAL_TASKS: {missing}")
    return [task for task in EVAL_TASKS if task not in set(held)]


def _output() -> Path:
    return results_dir() / "general_task_benchmark" / "pca8_e50_remaining"


def _eval_path(task: str) -> Path:
    if task in set(_held_out()):
        return _holdout_eval_path(ENCODER, MEMORY_SIZE, task, exponent="adaptive")
    return _output() / "eval" / ENCODER / f"n{MEMORY_SIZE}" / f"{task}.jsonl"


def _m300_path(task: str) -> Path:
    published = results_dir() / "general_task_benchmark" / "banks" / task / "m300.npz"
    if published.exists():
        return published
    holdout = holdout_root() / "banks" / task / "m300.npz"
    if holdout.exists():
        return holdout
    raise SystemExit(f"missing m300 bank for {task}")


def _pca8_bank(task: str, manifest: dict) -> dict:
    transform = _key_transform(ENCODER, 0)
    pool = load_bank(_m300_path(task))
    unique = list(dict.fromkeys(pool["episode_id"]))
    nested = nested_ids(unique)
    hidden = _hidden_pool(task, pool, nested[max(SIZES)], manifest)
    bank = _projected_bank(task, ENCODER, hidden, nested[MEMORY_SIZE], transform, manifest)
    if int(bank["z"].shape[-1]) != DEFAULT_PROJECTION_WIDTH:
        raise SystemExit(f"{task} PCA bank is {tuple(bank['z'].shape)}")
    if set(bank["episode_id"]) != set(nested[MEMORY_SIZE]):
        raise SystemExit(f"{task} PCA-8 bank episode ids do not match nested E{MEMORY_SIZE}")
    return bank


def nested_ids(unique: list[str]) -> dict[int, list[str]]:
    from robot_memory.continual import nested_memory_episodes

    if len(unique) < max(SIZES):
        raise SystemExit(f"m300 bank has {len(unique)} episodes, need {max(SIZES)}")
    return nested_memory_episodes(unique, SIZES, ACQUISITION_SEED)


def write_report(held_out: list[str]) -> Path:
    remaining = remaining_eval_tasks(held_out)
    lines = [
        "# PCA-8 E50 on remaining evaluation tasks",
        "",
        f"Frozen SmolVLA and frozen 40-task PCA-{DEFAULT_PROJECTION_WIDTH} projection. "
        "No compressor retraining. Nested same-task E50 (seed 0), `intention_k3`, replan 20. "
        "The ten compressor holdout tasks reuse the published PCA-8 n50 eval and are not re-run. "
        "Remaining evaluation tasks use published per-task m300 banks. "
        "A 45-task combined macro is not defined: the frozen eval roster is 35 tasks, "
        "and the 15 compressor-only easy tasks have no published m300 or Base A20.",
        "",
        "| Task | Split | Tier | Base A20 | PCA-8 E50 |",
        "|---|---|---|---:|---:|",
    ]
    rows = []
    for task in EVAL_TASKS:
        split = "holdout-reuse" if task in set(held_out) else "remaining"
        base = _base_a20(task) if _base_exists(task) else {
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
        for key, name in (("base_a20", "Base A20"), ("ours", "PCA-8 E50")):
            value = macro(subset, key)
            if value is not None:
                parts.append(f"{name} {value:.3f}")
        if parts:
            lines.append(f"Macro over the {label}: " + ", ".join(parts) + ".")
    lines.append("")
    report = reports_dir() / "general_task_benchmark" / "pca8_e50_remaining.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n")
    complete = bool(remaining_rows) and all(
        row["ours"]["n_episodes"] == EPISODES for row in remaining_rows
    )
    (_output() / "summary.json").write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "complete": complete,
                "encoder": ENCODER,
                "memory_size": MEMORY_SIZE,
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


def _base_exists(task: str) -> bool:
    path = results_dir() / "general_task_benchmark" / "sync20_mask25" / task / "base_a20.jsonl"
    return path.exists()


def evaluate(args) -> None:
    import yaml

    held_out = _held_out()
    remaining = remaining_eval_tasks(held_out)
    tasks = list(args.tasks) if args.tasks else list(remaining)
    for task in tasks:
        if task not in remaining:
            raise SystemExit(f"{task} is not a remaining evaluation task {remaining}")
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
                "encoder": ENCODER,
                "tasks": tasks,
                "memory": f"nested same-task E{MEMORY_SIZE} seed 0",
                "replan": REPLAN_INTERVAL,
                "holdout_source": "holdout10_representation_ablation eval/pca8/n50",
                "path_invariant_scale": False,
            },
            indent=2,
        )
        + "\n"
    )
    transform = _key_transform(ENCODER, 0)
    for task in tasks:
        dataset = dataset_dir_for(task)
        manifest = load_manifest(dataset / "manifest.json")
        online_ids = list(manifest["roles"]["online_eval"])[:EPISODES]
        path = _eval_path(task)
        if _complete(path, online_ids) is not None:
            print(f"skip {task}", flush=True)
            write_report(held_out)
            continue
        bank = _pca8_bank(task, manifest)
        unique = list(dict.fromkeys(load_bank(_m300_path(task))["episode_id"]))
        nested = nested_ids(unique)
        assert_episode_roles_disjoint(nested[max(SIZES)], online_ids)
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
                steerer = _make_projected_steerer(runtime, bank, rates[task], transform, exponent="adaptive")
                if steerer.encoder != "projected_h" or steerer.compressor is not None:
                    raise SystemExit(f"{task} is not projected_h")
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
                    "method": ENCODER,
                    "encoder": ENCODER,
                    "task": task,
                    "memory_size": MEMORY_SIZE,
                    "episode_id": episode_id,
                    "seed": int(record["seed"]),
                    "success": bool(episode["success"]),
                    "n_steps": int(episode["n_steps"]),
                    "n_memory_episodes": len(set(bank["episode_id"])),
                    "n_memory_windows": len(bank["episode_id"]),
                    "embedding_dim": DEFAULT_PROJECTION_WIDTH,
                    "n_steered_chunks": steerer.n_chunks,
                    "mean_selected_cosine": _mean(
                        [float(row["selected_cosine"]) for row in plans if row.get("selected_cosine") is not None]
                    ),
                }
                append_unique_jsonl(path, stored, "episode_id")
                print(
                    f"{ENCODER} {task} {episode_id}: success={stored['success']} steps={stored['n_steps']}",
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
    projection = load_pca(_pca_path(DEFAULT_PROJECTION_WIDTH))
    if int(projection["n_components"]) != DEFAULT_PROJECTION_WIDTH or bool(projection.get("whiten")):
        raise SystemExit(f"PCA-{DEFAULT_PROJECTION_WIDTH} is not an unwhitened {DEFAULT_PROJECTION_WIDTH}-D slice")
    if DEFAULT_PROJECTION_WIDTH != 8:
        raise SystemExit("default projection is not PCA-8")
    if args.mode == "report":
        write_report(_held_out())
        return 0
    evaluate(args)
    print("PCA8_E50_REMAINING_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
