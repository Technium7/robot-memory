#!/usr/bin/env python3
"""Compare Nidhi's EMA cMass compressors with the published EMA compressor.

The published compressor and both cMass EMA compressors are stopped-EMA
centered, trained on the same 50-task manifests, and use the same hierarchical
4-by-16 same-task batches. The cMass arms replace plain action DTW with the
cMass angle-arc-length distance. Scale-invariant normalizes scale; keep-scale
does not.

Scoring matches the default case: top-1 retrieval from a shared bank of 50
episodes from each of the 35 evaluation tasks, flow weight 1, and
``p = clip(r / beta, 0.05, 4)``. Each bank keeps the published EMA bank's
episode ids and action chunks. Retrieval subtracts that compressor's EMA mean.
The published EMA rollouts are reused and not run again.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.reporting import wilson_interval  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS, tier_of  # noqa: E402
from eval_ema_conditions import _online_ids, _published_rates, _run_condition  # noqa: E402
from eval_kv_steering import _load_encoder  # noqa: E402
from eval_schedule_grid import _complete  # noqa: E402

DEFAULT_OBJECTIVE = "action_dtw_hierarchical_same_task_ema_centered"
EXPONENT_CAP = 4.0
CMASS_OBJECTIVE = "cmass_invariant_aal_dtw_hierarchical_same_task_ema_centered"
ARMS = (
    {
        "name": "cmass_ks_ema",
        "label": "cMass keep-scale EMA",
        "dirname": "compressor_cmass_ks_ema",
        "checkpoint": "general_last_h_cmass_ks_ema.pt",
        "scale_invariant": False,
    },
    {
        "name": "cmass_si_ema",
        "label": "cMass scale-invariant EMA",
        "dirname": "compressor_cmass_si_ema",
        "checkpoint": "general_last_h_cmass_si_ema.pt",
        "scale_invariant": True,
    },
)
SETTING_KEYS = (
    "seed",
    "tau_z",
    "ema_momentum",
    "encoder",
    "layer_dim",
    "n_layers",
    "embedding_dim",
    "mlp_hidden_layers",
    "balance_tasks",
    "hierarchical_batches",
    "tasks_per_batch",
    "windows_per_task",
    "same_task_loss",
    "per_task_validation",
    "validation_queries",
    "validation_references",
    "representation",
    "feature_normalization",
    "standardizer_sha256",
    "n_parameters",
)


def benchmark_dir() -> Path:
    return results_dir() / "general_task_benchmark"


def compare_root() -> Path:
    return benchmark_dir() / "cmass_ema_compare"


def _checkpoint_path(arm: dict) -> Path:
    return benchmark_dir() / arm["dirname"] / "checkpoints" / arm["checkpoint"]


def _load_checkpoint(path: Path) -> dict:
    import torch

    if not path.exists():
        raise SystemExit(f"missing checkpoint {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("objective") != CMASS_OBJECTIVE:
        raise SystemExit(f"{path} objective is {payload.get('objective')}, expected {CMASS_OBJECTIVE}")
    if not payload.get("ema_centered") or not payload.get("ema_mean"):
        raise SystemExit(f"{path} is not an EMA-centered checkpoint")
    return payload


def _published_checkpoint() -> dict:
    import torch

    path = benchmark_dir() / "compressor_ema" / "checkpoints" / "general_last_h_ema.pt"
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("objective") != DEFAULT_OBJECTIVE or not payload.get("ema_centered"):
        raise SystemExit(f"{path} is not the published EMA compressor")
    return payload


def verify_arm(arm: dict, published: dict) -> dict:
    payload = _load_checkpoint(_checkpoint_path(arm))
    if payload.get("tasks") != published.get("tasks"):
        missing = [task for task in published.get("tasks", []) if task not in set(payload.get("tasks", []))]
        raise SystemExit(f"{arm['name']} task roster differs; missing {missing}")
    for key in ("manifest_hashes", "train_episodes_per_task", "train_windows_per_task"):
        if payload.get(key) != published.get(key):
            raise SystemExit(f"{arm['name']} {key} does not match the published EMA compressor")
    diffs = {key: (payload.get(key), published.get(key)) for key in SETTING_KEYS if payload.get(key) != published.get(key)}
    if diffs:
        raise SystemExit(f"{arm['name']} training settings differ: {diffs}")
    cmass = payload.get("cmass_invariant") or {}
    if bool(cmass.get("scale_invariant")) != arm["scale_invariant"]:
        raise SystemExit(f"{arm['name']} scale_invariant is {cmass.get('scale_invariant')}")
    print(
        f"{arm['name']}: 50 tasks, same manifests and batches, best epoch {payload.get('best_epoch')}, "
        f"tau_a {payload.get('tau_a')}",
        flush=True,
    )
    return payload


def _reference_bank() -> tuple[dict, Path]:
    from robot_memory.memory_bank import load_bank
    from robot_memory.shared_memory import SHARED_EPISODES_PER_TASK

    path = benchmark_dir() / "compressor_ema" / "banks" / "shared_m50.npz"
    bank = load_bank(path)
    expected = SHARED_EPISODES_PER_TASK * len(EVAL_TASKS)
    tasks = set(bank.get("task_id") or [])
    if len(set(bank["episode_id"])) != expected or tasks != set(EVAL_TASKS):
        raise SystemExit(f"{path} is not the published shared m50 bank")
    return bank, path


def build_banks(device: str) -> None:
    import torch

    from robot_memory.compressors import build_compressor, mlp_hidden_layers_from_checkpoint
    from robot_memory.features import load_episode_arrays
    from robot_memory.kv_cache import freeze_module
    from robot_memory.manifest import file_sha256, load_manifest
    from robot_memory.memory_bank import load_bank, reembed_bank, save_bank
    from robot_memory.shared_memory import SHARED_EPISODES_PER_TASK
    from robot_memory.tasks import dataset_dir_for, episode_task

    published = _published_checkpoint()
    reference, reference_path = _reference_bank()
    unique = list(dict.fromkeys(reference["episode_id"]))
    expected = SHARED_EPISODES_PER_TASK * len(EVAL_TASKS)
    pending = []
    for arm in ARMS:
        verify_arm(arm, published)
        out_path = benchmark_dir() / arm["dirname"] / "banks" / "shared_m50.npz"
        if out_path.exists():
            bank = load_bank(out_path)
            if list(bank["episode_id"]) != list(reference["episode_id"]):
                raise SystemExit(f"{out_path} episode ids do not match the published EMA bank")
            print(f"reuse {out_path}", flush=True)
            continue
        pending.append((arm, out_path))
    if not pending:
        return
    episode_task_id = {}
    for episode_id, task_id in zip(reference["episode_id"], reference["task_id"], strict=True):
        task_name = str(task_id)
        previous = episode_task_id.get(episode_id)
        if previous is not None and previous != task_name:
            raise SystemExit(f"{episode_id} maps to both {previous} and {task_name}")
        episode_task_id[episode_id] = task_name
    manifests = {task: load_manifest(dataset_dir_for(task) / "manifest.json") for task in EVAL_TASKS}
    episodes = {}
    for episode_id in unique:
        task = episode_task_id[episode_id]
        episode = load_episode_arrays(dataset_dir_for(task), episode_id, "features_last_h")
        episode["task"] = episode_task(manifests[task], episode_id)
        episodes[episode_id] = episode
        if len(episodes) % 100 == 0:
            print(f"loaded features for {len(episodes)}/{len(unique)} episodes", flush=True)
    for arm, out_path in pending:
        checkpoint_path = _checkpoint_path(arm)
        checkpoint = _load_checkpoint(checkpoint_path)
        module = build_compressor(
            checkpoint["encoder"],
            n_layers=checkpoint["n_layers"],
            layer_dim=checkpoint["layer_dim"],
            embedding_dim=checkpoint["embedding_dim"],
            mlp_hidden_layers=mlp_hidden_layers_from_checkpoint(checkpoint),
        )
        module.load_state_dict(checkpoint["state_dict"])
        freeze_module(module)
        module.to(device)
        arrays = reembed_bank(module, checkpoint["encoder"], reference, episodes, device=device)
        arrays["task_id"] = list(reference["task_id"])
        if not torch.equal(arrays["action_chunk"].float().cpu(), reference["action_chunk"].float().cpu()):
            raise SystemExit(f"{arm['name']} bank changed the published action chunks")
        digest = file_sha256(checkpoint_path)
        save_bank(
            out_path,
            arrays,
            {
                "name": f"shared_m50_{arm['name']}",
                "episodes_per_task": SHARED_EPISODES_PER_TASK,
                "source_tasks": len(EVAL_TASKS),
                "n_source_episodes": expected,
                "task_filter": False,
                "reference_bank": str(reference_path),
                "compressor_sha256": digest,
                "encoder": checkpoint["encoder"],
                "objective": checkpoint["objective"],
                "ema_centered": True,
                "ema_momentum": checkpoint.get("ema_momentum"),
                "ema_mean": checkpoint.get("ema_mean"),
                "best_epoch": checkpoint.get("best_epoch"),
                "tau_a": checkpoint.get("tau_a"),
                "tau_z": checkpoint.get("tau_z"),
                "cmass_invariant": checkpoint.get("cmass_invariant"),
                "nested_prefix": True,
                "command_correction": False,
                "chunk_size": 50,
            },
            manifests_by_task=manifests,
        )
        print(f"wrote {out_path}: {expected} episodes, {len(arrays['episode_id'])} windows", flush=True)
        del module
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _mean(values: list[float]) -> float:
    if not values:
        return float("nan")
    return float(sum(values) / len(values))


def _adopt_default_rollouts(root: Path) -> None:
    source_dir = benchmark_dir() / "ema_conditions" / "default_m50"
    dest_dir = root / "default"
    dest_dir.mkdir(parents=True, exist_ok=True)
    for task in EVAL_TASKS:
        _manifest, online_ids, _version = _online_ids(task)
        dest = dest_dir / f"{task}.jsonl"
        if _complete(dest, online_ids) is not None:
            continue
        source = source_dir / f"{task}.jsonl"
        adopted = _complete(source, online_ids)
        if adopted is None:
            raise SystemExit(f"missing finished default EMA rollouts {source}")
        if dest.exists():
            dest.unlink()
        shutil.copyfile(source, dest)
        successes = sum(bool(row["success"]) for row in adopted)
        print(f"reuse default EMA {task}: {successes}/100", flush=True)


def evaluate(device: str, tasks: list[str]) -> None:
    from robot_memory.memory_bank import load_bank
    from robot_memory.policy_runtime import load_runtime

    published = _published_checkpoint()
    for arm in ARMS:
        verify_arm(arm, published)
    rates = _published_rates(benchmark_dir())
    unknown = [task for task in tasks if task not in rates]
    if unknown:
        raise SystemExit(f"unknown tasks {unknown}")
    root = compare_root()
    root.mkdir(parents=True, exist_ok=True)
    _adopt_default_rollouts(root)
    reference, _reference_path = _reference_bank()
    banks = {}
    modules = {}
    for arm in ARMS:
        bank_path = benchmark_dir() / arm["dirname"] / "banks" / "shared_m50.npz"
        bank = load_bank(bank_path)
        if list(bank["episode_id"]) != list(reference["episode_id"]):
            raise SystemExit(f"{bank_path} episode ids do not match the published EMA bank")
        module = _load_encoder(
            benchmark_dir() / arm["dirname"],
            "last_h",
            device,
            checkpoint_path=_checkpoint_path(arm),
        )
        if not getattr(module, "ema_centered", False) or getattr(module, "center_mean", None) is None:
            raise SystemExit(f"{arm['name']} did not load an ema_mean for retrieval centering")
        banks[arm["name"]] = bank
        modules[arm["name"]] = module
    print(f"steering p = clip(r / beta, 0.05, {EXPONENT_CAP:g}), shared m50, top-1, flow weight 1", flush=True)
    for task in tasks:
        _manifest, online_ids, _version = _online_ids(task)
        pending = [arm for arm in ARMS if _complete(root / arm["name"] / f"{task}.jsonl", online_ids) is None]
        if not pending:
            print(f"skip {task}: both cMass arms complete", flush=True)
            continue
        runtime = load_runtime(task, "lerobot/smolvla_metaworld", device)
        try:
            for arm in pending:
                episodes = _run_condition(
                    condition=arm["name"],
                    label=arm["label"],
                    memory="shared50",
                    schedule_kind="default",
                    task_row=rates[task],
                    root=root,
                    runtime=runtime,
                    module=modules[arm["name"]],
                    bank=banks[arm["name"]],
                    exponent_cap=EXPONENT_CAP,
                )
                successes = sum(bool(row["success"]) for row in episodes)
                print(f"{arm['name']} {task}: {successes}/100", flush=True)
        finally:
            from lerobot.envs import close_envs

            close_envs(runtime["envs"])
        write_report()


def _arm_stats(episodes: list[dict], label: str) -> dict:
    successes = sum(bool(row["success"]) for row in episodes)
    low, high = wilson_interval(successes, len(episodes))
    return {
        "label": label,
        "n_success": successes,
        "n_episodes": len(episodes),
        "success_rate": successes / len(episodes),
        "wilson_low": low,
        "wilson_high": high,
        "fraction_same_task": _mean(
            [float(row["fraction_same_task"]) for row in episodes if "fraction_same_task" in row]
        ),
        "mean_exponent": _mean([float(row["mean_exponent"]) for row in episodes if "mean_exponent" in row]),
    }


def write_report() -> bool:
    rates = _published_rates(benchmark_dir())
    root = compare_root()
    rows = []
    complete = True
    columns = (("default", "default EMA"),) + tuple((arm["name"], arm["label"]) for arm in ARMS)
    for task in EVAL_TASKS:
        _manifest, online_ids, _version = _online_ids(task)
        pair = {}
        for name, label in columns:
            episodes = _complete(root / name / f"{task}.jsonl", online_ids)
            if episodes is None:
                complete = False
                continue
            pair[name] = _arm_stats(episodes, label)
        if len(pair) != len(columns):
            continue
        base = rates[task]
        row = {
            "task": task,
            "tier": tier_of(task),
            "base_successes": int(base["base_successes"]),
            "base_episodes": int(base["base_episodes"]),
            "base_success_rate": float(base["base_success_rate"]),
        }
        for name, _label in columns:
            row[name] = pair[name]
            row[f"{name}_minus_base"] = pair[name]["success_rate"] - float(base["base_success_rate"])
            if name != "default":
                row[f"{name}_minus_default"] = pair[name]["success_rate"] - pair["default"]["success_rate"]
        rows.append(row)
    epochs = {}
    if (_checkpoint_path(ARMS[0])).exists():
        import torch

        for arm in ARMS:
            epochs[arm["name"]] = int(torch.load(_checkpoint_path(arm), map_location="cpu", weights_only=False)["best_epoch"])
    payload = {
        "protocol": "published EMA vs cMass EMA; shared m50, top-1, flow weight 1, p = clip(r / beta, 0.05, 4)",
        "complete": complete and len(rows) == len(EVAL_TASKS),
        "n_tasks_compared": len(rows),
        "best_epoch": epochs,
        "rows": rows,
    }
    if rows:
        for name, _label in columns:
            payload[f"macro_{name}"] = _mean([row[name]["success_rate"] for row in rows])
            payload[f"macro_{name}_gain"] = _mean([row[f"{name}_minus_base"] for row in rows])
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    if not payload["complete"]:
        print(f"partial comparison: {len(rows)}/{len(EVAL_TASKS)} tasks", flush=True)
        return False
    lines = [
        "# EMA cMass vs the published EMA compressor",
        "",
        "All three compressors are EMA-centered and trained on the same 50 task manifests, 200 `compressor_train` episodes per task, and the same hierarchical 4-by-16 same-task batches.",
        "The published arm uses plain action DTW. The cMass arms use the angle-arc-length distance, one with scale normalization and one without.",
        "Steering uses each compressor's re-embedding of the published shared bank: 50 episodes from each of the 35 evaluation tasks, top-1 retrieval, flow weight 1, and `p = clip(r / beta, 0.05, 4)`.",
        "Episode ids and action chunks stay those of the published EMA bank. Retrieval subtracts that compressor's EMA mean.",
        f"Selected epochs: keep-scale {epochs.get('cmass_ks_ema')}, scale-invariant {epochs.get('cmass_si_ema')}. The scale-invariant run's best epoch is 5, so its validation distance never left the start of training.",
        "Same-task is the fraction of retrieved chunks whose source task is the task being solved.",
        "",
        "| Task | Tier | Base | Default EMA | Keep-scale | Scale-invariant | Keep-scale − default | Scale-invariant − default | Keep-scale same-task | Scale-invariant same-task |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['task']}` | {row['tier']} | "
            f"{row['base_successes']}/{row['base_episodes']} | "
            f"{row['default']['n_success']}/100 | "
            f"{row['cmass_ks_ema']['n_success']}/100 | {row['cmass_si_ema']['n_success']}/100 | "
            f"{row['cmass_ks_ema_minus_default']:+.3f} | {row['cmass_si_ema_minus_default']:+.3f} | "
            f"{row['cmass_ks_ema']['fraction_same_task']:.3f} | {row['cmass_si_ema']['fraction_same_task']:.3f} |"
        )
    lines.extend(
        [
            "",
            f"Macro steered rate: default {payload['macro_default']:.3f}, keep-scale {payload['macro_cmass_ks_ema']:.3f}, scale-invariant {payload['macro_cmass_si_ema']:.3f}.",
            f"Macro gain over base: default {payload['macro_default_gain']:+.3f}, keep-scale {payload['macro_cmass_ks_ema_gain']:+.3f}, scale-invariant {payload['macro_cmass_si_ema_gain']:+.3f}.",
            "",
        ]
    )
    report = reports_dir() / "general_task_benchmark" / "cmass_ema_compare.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n")
    print(report.read_text(), flush=True)
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--stage", choices=("all", "bank", "eval", "report"), default="all")
    args = parser.parse_args()
    apply_default_env()
    tasks = list(args.tasks) if args.tasks else list(EVAL_TASKS)
    if args.stage in {"all", "bank"}:
        build_banks(args.device)
    if args.stage in {"all", "eval"}:
        evaluate(args.device, tasks)
    if args.stage in {"all", "report"}:
        done = write_report()
        full = tasks == list(EVAL_TASKS)
        if not done and (args.stage == "report" or full):
            raise SystemExit("cMass EMA comparison is still incomplete")
    print("CMASS_EMA_COMPARE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
