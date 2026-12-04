#!/usr/bin/env python3
"""PCA-8 nested E100 on the ten representation-held-out tasks.

Frozen SmolVLA. Existing 40-task Last-H PCA-8 (not refit). Nested same-task
prefixes E10 ⊂ E50 ⊂ E100 from published m300 pools, seed 0. Online insertion
off. Intention top-3, replan 20. Reuses E50 jsonl; does not re-run E50.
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
from robot_memory.linear_projections import DEFAULT_PROJECTION_WIDTH  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.memory_bank import (  # noqa: E402
    assert_same_memory_contents,
    load_bank,
    pooled_last_h_matrix,
    projected_hidden_bank,
    save_bank,
)
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.pca8_defaults import load_pca8_defaults, require_pca8_fit  # noqa: E402
from robot_memory.policy_runtime import load_runtime  # noqa: E402
from robot_memory.task_roster import tier_of  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from eval_cross_task_smoothness import _silence_rollout_progress  # noqa: E402
from eval_ema_holdout10_e50_full_h import _base_a20  # noqa: E402
from eval_ema_holdout10_one_memory import ACQUISITION_SEED, EPISODES, _held_out, _mean, _rate  # noqa: E402
from eval_ema_intention_m50 import CHUNK, _plans  # noqa: E402
from eval_holdout10_representation_ablation import (  # noqa: E402
    _eval_path as _repr_eval_path,
    _key_transform,
    _make_projected_steerer,
    _output as _repr_output,
)
from eval_kv_steering import _rollout  # noqa: E402
from eval_schedule_grid import _complete  # noqa: E402
from run_ema_compressor_task_holdout import holdout_root  # noqa: E402

PROTOCOL = "pca8-e100-holdout"
ENCODER = f"pca{DEFAULT_PROJECTION_WIDTH}"
NESTED_SIZES = (10, 50, 100)
MEMORY_SIZE = 100


def _output() -> Path:
    return results_dir() / "general_task_benchmark" / "pca8_e100_holdout"


def _eval_path(task: str) -> Path:
    return _output() / "eval" / ENCODER / f"n{MEMORY_SIZE}" / f"{task}.jsonl"


def _e50_eval_path(task: str) -> Path:
    return _repr_eval_path(ENCODER, 50, task, exponent="adaptive")


def _m300_path(task: str) -> Path:
    published = results_dir() / "general_task_benchmark" / "banks" / task / "m300.npz"
    if published.exists():
        return published
    holdout = holdout_root() / "banks" / task / "m300.npz"
    if holdout.exists():
        return holdout
    raise SystemExit(f"missing m300 bank for {task}")


def nested_holdout_ids(task: str) -> dict[int, list[str]]:
    pool = load_bank(_m300_path(task))
    unique = list(dict.fromkeys(pool["episode_id"]))
    if len(unique) < MEMORY_SIZE:
        raise SystemExit(f"{task} m300 has {len(unique)} episodes, need {MEMORY_SIZE}")
    nested = nested_memory_episodes(unique, NESTED_SIZES, ACQUISITION_SEED)
    if not set(nested[10]) <= set(nested[50]) <= set(nested[100]):
        raise SystemExit(f"{task} nested prefixes are not E10 ⊂ E50 ⊂ E100")
    if nested[10] != nested[50][:10] or nested[50] != nested[100][:50]:
        raise SystemExit(f"{task} nested prefixes are not ordered extensions")
    return nested


def _last_h_pool(task: str, pool: dict, expert_ids: list[str], manifest: dict) -> dict:
    import torch

    path = _output() / "banks" / f"{task}_e{len(set(expert_ids))}_last_h.npz"
    if path.exists():
        bank = load_bank(path)
        if set(bank["episode_id"]) != set(expert_ids):
            raise SystemExit(f"{path} episode ids do not match nested E{len(set(expert_ids))}")
        return bank
    reference = materialize_condition(pool, expert_ids)
    dataset = dataset_dir_for(task)
    episodes = {
        episode_id: load_episode_arrays(dataset, episode_id, "features_last_h") for episode_id in expert_ids
    }
    hidden = pooled_last_h_matrix(reference, episodes)
    arrays = {
        "z": hidden.contiguous(),
        "action_chunk": reference["action_chunk"].float().contiguous(),
        "episode_id": list(reference["episode_id"]),
        "timestep": [int(value) for value in reference["timestep"].tolist()],
        "task_id": list(reference["task_id"]),
    }
    if not torch.allclose(arrays["action_chunk"], reference["action_chunk"]):
        raise SystemExit(f"{task} last-H bank changed action chunks")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_bank(
        path,
        arrays,
        {
            "name": f"{task}_e{len(set(expert_ids))}_unnormalized_last_h",
            "encoder": "last_h_unnormalized",
            "nested_size": len(set(expert_ids)),
            "acquisition_seed": ACQUISITION_SEED,
        },
        manifest=manifest,
    )
    print(f"wrote {path}: {len(set(expert_ids))} episodes dim={int(hidden.shape[-1])}", flush=True)
    return load_bank(path)


def _pca8_e100_bank(task: str, manifest: dict, nested: dict[int, list[str]]) -> dict:
    import torch

    transform = _key_transform(ENCODER, 0)
    pool = load_bank(_m300_path(task))
    existing_e50 = _repr_output() / "banks" / ENCODER / f"{task}_e50.npz"
    if existing_e50.exists():
        published = load_bank(existing_e50)
        if set(published["episode_id"]) != set(nested[50]):
            raise SystemExit(f"{task} nested E50 ids do not match published PCA-8 E50 bank")
    hidden = _last_h_pool(task, pool, nested[MEMORY_SIZE], manifest)
    path = _output() / "banks" / ENCODER / f"{task}_e{MEMORY_SIZE}.npz"
    reference = materialize_condition(hidden, nested[MEMORY_SIZE])
    if path.exists():
        bank = load_bank(path)
        assert_same_memory_contents(bank, {**reference, "z": bank["z"]})
        if int(bank["z"].shape[-1]) != DEFAULT_PROJECTION_WIDTH:
            raise SystemExit(f"{path} is not {DEFAULT_PROJECTION_WIDTH}-D")
        if set(bank["episode_id"]) != set(nested[MEMORY_SIZE]):
            raise SystemExit(f"{task} E100 bank episode ids do not match nested E100")
        return bank
    encoded = transform(reference["z"])
    arrays = projected_hidden_bank(reference, encoded)
    arrays["task_id"] = list(reference["task_id"])
    if not torch.allclose(arrays["action_chunk"], reference["action_chunk"]):
        raise SystemExit(f"{task} PCA-8 E100 changed action chunks")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_bank(
        path,
        arrays,
        {
            "name": f"{task}_e{MEMORY_SIZE}_{ENCODER}",
            "encoder": ENCODER,
            "compressor": None,
            "nested_size": MEMORY_SIZE,
            "acquisition_seed": ACQUISITION_SEED,
            "embedding_dim": DEFAULT_PROJECTION_WIDTH,
        },
        manifest=manifest,
    )
    return load_bank(path)


def _cell(item: dict) -> str:
    if not item["n_episodes"]:
        return "—"
    return f"{item['n_success']}/{item['n_episodes']}"


def write_report(held_out: list[str]) -> Path:
    lines = [
        "# PCA-8 nested E100 on representation-held-out tasks",
        "",
        "Frozen SmolVLA. Existing 40-task Last-H PCA-8 (125,386 windows), not refit. "
        "Nested same-task prefixes E10 ⊂ E50 ⊂ E100, seed 0. Intention top-3, replan 20, "
        "steer 25, no online insertion. E50 numbers are the published representation-ablation "
        "PCA-8 n50 eval and are not re-run. Continual E10+A50 / E10+A100 are from "
        "`holdout10_pca8_continual_ours.md`.",
        "",
        "| Task | Tier | Base A20 | E50 | E100 |",
        "|---|---|---:|---:|---:|",
    ]
    rows = []
    for task in held_out:
        base = _base_a20(task)
        e50 = _rate(read_jsonl(_e50_eval_path(task))) if _e50_eval_path(task).exists() else {
            "n_episodes": 0, "n_success": 0, "success_rate": 0.0
        }
        e100 = _rate(read_jsonl(_eval_path(task))) if _eval_path(task).exists() else {
            "n_episodes": 0, "n_success": 0, "success_rate": 0.0
        }
        rows.append({"task": task, "tier": tier_of(task), "base_a20": base, "e50": e50, "e100": e100})
        lines.append(f"| `{task}` | {tier_of(task)} | {_cell(base)} | {_cell(e50)} | {_cell(e100)} |")

    def macro(key: str) -> float | None:
        rates = [row[key]["success_rate"] for row in rows if row[key]["n_episodes"] == EPISODES]
        if len(rates) != len(rows):
            return None
        return sum(rates) / len(rates)

    lines.append("")
    parts = []
    for key, name in (("base_a20", "Base A20"), ("e50", "E50"), ("e100", "E100")):
        value = macro(key)
        if value is not None:
            parts.append(f"{name} {value:.3f}")
    if parts:
        lines.append("Macro: " + ", ".join(parts) + ".")
    continual_path = results_dir() / "general_task_benchmark" / "holdout10_pca8_continual" / "ours" / "summary.json"
    if continual_path.exists():
        continual = json.loads(continual_path.read_text())["tasks"]

        def continual_macro(key: str) -> float:
            return sum(float(row[key]["success_rate"]) for row in continual) / len(continual)

        lines.append(
            "Continual macros on the same ten tasks: "
            f"E10 {continual_macro('E10'):.3f}, "
            f"E10+A50 {continual_macro('E10+A50'):.3f} (60 stored episodes), "
            f"E10+A100 {continual_macro('E10+A100'):.3f} (110 stored). "
            "E100 stores 100 expert demos and is not the same size as E10+A100."
        )
    lines.append("")
    report = reports_dir() / "general_task_benchmark" / "pca8_e100_holdout.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n")
    complete = all(row["e100"]["n_episodes"] == EPISODES for row in rows)
    (_output() / "summary.json").write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "complete": complete,
                "encoder": ENCODER,
                "nested_sizes": list(NESTED_SIZES),
                "memory_size": MEMORY_SIZE,
                "held_out": held_out,
                "tasks": rows,
            },
            indent=2,
            default=str,
        )
        + "\n"
    )
    print(report.read_text(), flush=True)
    return report


def evaluate(args) -> None:
    import yaml

    defaults = load_pca8_defaults()
    held_out = _held_out()
    tasks = list(args.tasks) if args.tasks else list(held_out)
    extra = [task for task in tasks if task not in set(held_out)]
    if extra:
        raise SystemExit(f"{extra} are not representation-held-out tasks")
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
                "defaults": defaults["name"],
                "encoder": ENCODER,
                "tasks": tasks,
                "nested_sizes": list(NESTED_SIZES),
                "memory": f"nested same-task E{MEMORY_SIZE} seed {ACQUISITION_SEED}",
                "replan": int(defaults["replan"]),
                "online_insertion": False,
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
        nested = nested_holdout_ids(task)
        assert_episode_roles_disjoint(nested[MEMORY_SIZE], online_ids)
        bank = _pca8_e100_bank(task, manifest, nested)
        runtime = load_runtime(task, config["policy"], args.device)
        policy = runtime["policy"]
        if int(policy.config.chunk_size) != int(defaults["chunk_size"]):
            raise SystemExit(f"{task} chunk size is {policy.config.chunk_size}")
        if int(getattr(policy.config, "num_steps", defaults["flow_steps"])) != int(defaults["flow_steps"]):
            raise SystemExit(f"{task} flow steps are {getattr(policy.config, 'num_steps', None)}")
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
                if steerer.steer_time_min is not None:
                    raise SystemExit(f"{task} late-stage cutoff is on")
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
                    "online_insertion": False,
                    "mean_selected_cosine": _mean(
                        [float(row["selected_cosine"]) for row in plans if row.get("selected_cosine") is not None]
                    ),
                }
                append_unique_jsonl(path, stored, "episode_id")
                print(
                    f"{ENCODER} e100 {task} {episode_id}: success={stored['success']} steps={stored['n_steps']}",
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
    require_pca8_fit()
    if args.mode == "report":
        write_report(_held_out())
        return 0
    evaluate(args)
    print("PCA8_E100_HOLDOUT_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
