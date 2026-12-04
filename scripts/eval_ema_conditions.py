#!/usr/bin/env python3
"""EMA-compressor conditions on all 35 evaluation tasks.

The compressor is the EMA-centered general Last-H model. Retrieval is top-1
with flow weight 1. The default exponent is ``p = clip(r / beta, 0.05, 4)``, where
``r`` is the published held-out base success rate and ``beta`` is the retrieval
cosine. ``r = 0`` uses the constant schedule.

Conditions:

  - default shared bank, 50 episodes from each evaluation task
  - constant exponent 0.5 on that same bank
  - that bank with the evaluated task removed
  - that bank restricted to the evaluated task
  - shared bank of 300 episodes from each evaluation task, default exponent

Finished constant-exponent rollouts from ``ema_compressor_compare/ema/pow_0.50``
are copied and not run again.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.adaptive_steering import steering_exponent  # noqa: E402
from robot_memory.flow_steering import require_schedule  # noqa: E402
from robot_memory.general_benchmark import append_unique_jsonl, read_jsonl  # noqa: E402
from robot_memory.manifest import file_sha256, load_manifest  # noqa: E402
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.reporting import wilson_interval  # noqa: E402
from robot_memory.shared_memory import subset_bank  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS  # noqa: E402
from robot_memory.tasks import dataset_dir_for, episode_task, fingerprint_version_for  # noqa: E402
from eval_kv_steering import _bank_retriever, _load_encoder, _rollout  # noqa: E402
from eval_low_success_memory import _action_stats, _mean  # noqa: E402
from eval_schedule_grid import _complete  # noqa: E402
from eval_shared_memory import _same_task_fraction  # noqa: E402

CONDITIONS = (
    ("default_m50", "default m50", "shared50", "default"),
    ("pow_0.50_m50", "t^0.5 m50", "shared50", "pow:0.5"),
    ("exclude_task_m50", "other tasks m50", "exclude", "default"),
    ("same_task_m50", "same task m50", "same", "default"),
    ("default_m300", "default m300", "shared300", "default"),
)


def _published_rates(benchmark: Path) -> dict[str, dict]:
    published = json.loads((benchmark / "summary.json").read_text())
    rows = list(published["tasks"])
    if len(rows) != len(EVAL_TASKS) or {row["task"] for row in rows} != set(EVAL_TASKS):
        raise SystemExit(f"published summary tasks do not match the {len(EVAL_TASKS)} evaluation tasks")
    rates = {}
    for row in rows:
        successes = int(row["base_successes"])
        total = int(row["base_episodes"])
        if total < 1 or not 0 <= successes <= total:
            raise SystemExit(f"{row['task']} has base {successes}/{total}")
        rates[str(row["task"])] = {
            "task": str(row["task"]),
            "base_successes": successes,
            "base_episodes": total,
            "base_success_rate": successes / total,
            "p_calibration": float(row["p_calibration"]),
        }
    return rates


def _online_ids(task: str) -> tuple[dict, list[str], int]:
    manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
    online_ids = list(manifest["roles"]["online_eval"])
    if len(online_ids) != 100 or len(set(online_ids)) != 100:
        raise SystemExit(f"{task} online_eval has {len(set(online_ids))} unique episodes")
    return manifest, online_ids, fingerprint_version_for(task)


def _load_shared(path: Path, episodes_per_task: int) -> dict:
    if not path.exists():
        raise SystemExit(f"missing shared bank {path}")
    bank = load_bank(path)
    tasks = set(bank.get("task_id") or [])
    episodes = len(set(bank["episode_id"]))
    expected = episodes_per_task * len(EVAL_TASKS)
    if episodes != expected or tasks != set(EVAL_TASKS):
        raise SystemExit(f"{path} has {episodes} episodes from {len(tasks)} tasks, expected {expected} from {len(EVAL_TASKS)}")
    return bank


def load_bank(path: Path) -> dict:
    from robot_memory.memory_bank import load_bank as _load

    return _load(path)


def _ensure_shared_m300(benchmark: Path, device: str) -> dict:
    out = benchmark / "compressor_ema" / "banks" / "shared_m300.npz"
    if out.exists():
        return _load_shared(out, 300)
    import torch

    from robot_memory.compressors import build_compressor, mlp_hidden_layers_from_checkpoint
    from robot_memory.features import load_episode_arrays
    from robot_memory.kv_cache import freeze_module
    from robot_memory.memory_bank import reembed_bank, save_bank

    checkpoint_path = benchmark / "compressor_ema" / "checkpoints" / "general_last_h_ema.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not checkpoint.get("ema_centered") or not checkpoint.get("ema_mean"):
        raise SystemExit(f"{checkpoint_path} is not an EMA-centered checkpoint")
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
    task_dir = benchmark / "compressor_ema" / "banks" / "m300"
    task_dir.mkdir(parents=True, exist_ok=True)
    manifests = {task: load_manifest(dataset_dir_for(task) / "manifest.json") for task in EVAL_TASKS}
    for task in EVAL_TASKS:
        task_path = task_dir / f"{task}.npz"
        if task_path.exists():
            existing = load_bank(task_path)
            if len(set(existing["episode_id"])) == 300 and set(existing.get("task_id") or []) == {task}:
                continue
            raise SystemExit(f"{task_path} is not a 300-episode {task} bank")
        selected = json.loads((benchmark / "banks" / task / "selected_episodes.json").read_text())
        reference = subset_bank(load_bank(benchmark / "banks" / task / "m300.npz"), selected[:300])
        reference["task_id"] = [task] * len(reference["episode_id"])
        unique = list(dict.fromkeys(reference["episode_id"]))
        episodes = {}
        for episode_id in unique:
            episode = load_episode_arrays(dataset_dir_for(task), episode_id, "features_last_h")
            episode["task"] = episode_task(manifests[task], episode_id)
            episodes[episode_id] = episode
        arrays = reembed_bank(module, checkpoint["encoder"], reference, episodes, device=device)
        arrays["task_id"] = list(reference["task_id"])
        save_bank(
            task_path,
            arrays,
            {
                "task": task,
                "episodes": 300,
                "encoder": checkpoint["encoder"],
                "ema_centered": True,
                "checkpoint_sha256": file_sha256(checkpoint_path),
            },
            manifests[task],
        )
        print(f"embedded EMA m300 {task}: {len(unique)} episodes, {len(arrays['episode_id'])} windows", flush=True)
    parts = [load_bank(task_dir / f"{task}.npz") for task in EVAL_TASKS]
    arrays = {
        "z": torch.cat([part["z"] for part in parts], dim=0),
        "action_chunk": torch.cat([part["action_chunk"] for part in parts], dim=0),
        "timestep": np.concatenate([np.asarray(part["timestep"], dtype=np.int32) for part in parts]),
        "episode_id": [episode_id for part in parts for episode_id in part["episode_id"]],
        "task_id": [task_id for part in parts for task_id in part["task_id"]],
    }
    save_bank(
        out,
        arrays,
        {
            "name": "shared_m300_ema",
            "episodes_per_task": 300,
            "source_tasks": len(EVAL_TASKS),
            "n_source_episodes": 300 * len(EVAL_TASKS),
            "task_filter": False,
            "ema_centered": True,
            "checkpoint_sha256": file_sha256(checkpoint_path),
        },
        manifests_by_task=manifests,
    )
    print(f"wrote {out}: {len(set(arrays['episode_id']))} episodes, {len(arrays['episode_id'])} windows", flush=True)
    return _load_shared(out, 300)


def _adopt_pow05(benchmark: Path, root: Path) -> None:
    source_dir = benchmark / "ema_compressor_compare" / "ema" / "pow_0.50"
    dest_dir = root / "pow_0.50_m50"
    dest_dir.mkdir(parents=True, exist_ok=True)
    for task in EVAL_TASKS:
        _manifest, online_ids, _version = _online_ids(task)
        dest = dest_dir / f"{task}.jsonl"
        if _complete(dest, online_ids) is not None:
            continue
        source = source_dir / f"{task}.jsonl"
        adopted = _complete(source, online_ids)
        if adopted is None:
            continue
        if dest.exists():
            raise SystemExit(f"{dest} is partial while {source} is complete")
        shutil.copyfile(source, dest)
        dest.with_suffix(".reused").write_text(str(source) + "\n")
        successes = sum(bool(row["success"]) for row in adopted)
        print(f"reuse t^0.5 {task}: {successes}/100 from {source}", flush=True)


def _schedule_for(rate: float, kind: str, cap: float | None = None) -> tuple[str, float, object | None]:
    if kind == "pow:0.5":
        return "pow:0.5", 0.5, None
    nominal = float(steering_exponent(rate, cap=cap))
    schedule = "constant" if nominal <= 0.0 else f"pow:{nominal:.8f}"

    def exponent_for(cosine: float, success_rate: float = rate) -> float:
        return float(steering_exponent(success_rate, cosine, cap=cap))

    return schedule, nominal, exponent_for


def _allowed(task: str, memory: str) -> list[str] | None:
    if memory == "exclude":
        return [name for name in EVAL_TASKS if name != task]
    if memory == "same":
        return [task]
    if memory in {"shared50", "shared300"}:
        return None
    raise SystemExit(f"unknown memory mode {memory}")


def _run_condition(
    *,
    condition: str,
    label: str,
    memory: str,
    schedule_kind: str,
    task_row: dict,
    root: Path,
    runtime,
    module,
    bank: dict,
    exponent_cap: float | None = None,
) -> list[dict]:
    task = str(task_row["task"])
    manifest, online_ids, version = _online_ids(task)
    log_path = root / condition / f"{task}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    finished = _complete(log_path, online_ids)
    if finished is not None:
        return finished
    rate = float(task_row["base_success_rate"])
    schedule, exponent, schedule_from_cosine = _schedule_for(rate, schedule_kind, cap=exponent_cap)
    allowed = _allowed(task, memory)
    action_mean, action_std = _action_stats(dataset_dir_for(task))
    from robot_memory.retrieved_steering import RetrievedActionSteerer

    done = {str(row["episode_id"]) for row in (read_jsonl(log_path) if log_path.exists() else [])}
    if len(done) != (len(read_jsonl(log_path)) if log_path.exists() else 0):
        raise SystemExit(f"{log_path} repeats an episode")
    for episode_id in online_ids:
        if episode_id in done:
            continue
        record = manifest["episodes"][episode_id]
        seed = int(record["seed"])
        retriever = _bank_retriever(
            bank,
            retrieval_k=1,
            retrieval_mode="top1",
            retrieval_temperature=1.0,
            allowed_tasks=allowed,
            center=False,
            center_mean=getattr(module, "center_mean", None),
        )
        steerer = RetrievedActionSteerer(
            runtime["policy"],
            module,
            "last_h",
            retriever,
            beta=1.0,
            schedule=schedule,
            transform=getattr(module, "transform_net", None),
            action_mean=action_mean,
            action_std=action_std,
            representation=getattr(module, "feature_representation", "vlm_prefix_output"),
            schedule_from_cosine=schedule_from_cosine,
        )
        if schedule_from_cosine is None and (steerer.schedule != require_schedule(schedule) or steerer.beta != 1.0):
            raise SystemExit(f"{task} did not keep schedule {schedule} at beta 1")
        steerer.install()
        try:
            episode = _rollout(
                runtime,
                seed,
                seed,
                None,
                expected_fingerprint=str(record["config_fingerprint"]),
                fingerprint_version=version,
                task=task,
            )
        finally:
            steerer.uninstall()
        cosines = []
        exponents = []
        for row in steerer.retrieval_log:
            if "retrieval_cosine" in row:
                cosines.append(float(row["retrieval_cosine"]))
            elif row.get("scores"):
                cosines.append(float(row["scores"][0]))
            if "gamma_exponent" in row:
                exponents.append(float(row["gamma_exponent"]))
            else:
                exponents.append(float(exponent))
        if not cosines or any(value != value for value in cosines):
            raise SystemExit(f"{condition} {task} {episode_id} recorded no cosine")
        episode["episode_id"] = episode_id
        episode["noise_seed"] = seed
        episode["config_fingerprint"] = str(record["config_fingerprint"])
        episode["base_success_rate"] = rate
        episode["condition"] = condition
        episode["condition_label"] = label
        episode["memory"] = memory
        episode["nominal_exponent"] = exponent
        episode["mean_cosine"] = _mean(cosines)
        episode["mean_exponent"] = _mean(exponents)
        episode["fraction_same_task"] = _same_task_fraction(steerer.retrieval_log, task)
        episode["n_steered_chunks"] = steerer.n_chunks
        if memory == "exclude" and episode["fraction_same_task"] != 0.0:
            raise SystemExit(f"{task} retrieved its own memory under the exclude condition")
        if memory == "same" and episode["fraction_same_task"] != 1.0:
            raise SystemExit(f"{task} retrieved another task under the same-task condition")
        append_unique_jsonl(log_path, episode, "episode_id")
        print(
            f"{condition} {task} {episode_id}: success={episode['success']} "
            f"cosine={episode['mean_cosine']:.3f} exp={episode['mean_exponent']:.3f}",
            flush=True,
        )
    finished = _complete(log_path, online_ids)
    if finished is None:
        raise SystemExit(f"{log_path} is still incomplete")
    return finished


def _row(task_row: dict, condition: str, label: str, episodes: list[dict], reused: bool) -> dict:
    successes = sum(bool(row["success"]) for row in episodes)
    low, high = wilson_interval(successes, len(episodes))
    return {
        "task": task_row["task"],
        "base_successes": int(task_row["base_successes"]),
        "base_success_rate": float(task_row["base_success_rate"]),
        "condition": condition,
        "condition_label": label,
        "n_episodes": len(episodes),
        "n_success": successes,
        "success_rate": successes / len(episodes),
        "wilson_low": low,
        "wilson_high": high,
        "mean_exponent": _mean([float(row.get("mean_exponent", float("nan"))) for row in episodes]),
        "fraction_same_task": _mean([float(row["fraction_same_task"]) for row in episodes if "fraction_same_task" in row]),
        "reused": reused,
    }


def _write_summary(root: Path, rates: dict[str, dict]) -> bool:
    rows = []
    complete = True
    for task in EVAL_TASKS:
        _manifest, online_ids, _version = _online_ids(task)
        for condition, label, _memory, _kind in CONDITIONS:
            path = root / condition / f"{task}.jsonl"
            episodes = _complete(path, online_ids)
            if episodes is None:
                complete = False
                continue
            rows.append(_row(rates[task], condition, label, episodes, path.with_suffix(".reused").exists()))
    payload = {
        "compressor": "ema_centered",
        "exponent": "clip(base_success_rate / retrieval_cosine, 0.05, 4)",
        "flow_weight": 1.0,
        "retrieval": "top1",
        "conditions": [name for name, _label, _memory, _kind in CONDITIONS],
        "complete": complete,
        "rows": rows,
    }
    (root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    if complete:
        _plot(payload)
        _write_markdown(payload)
    return complete


def _plot(payload: dict) -> None:
    tasks = list(EVAL_TASKS)
    tasks.sort(key=lambda task: next(row["base_success_rate"] for row in payload["rows"] if row["task"] == task))
    figure, axis = plt.subplots(figsize=(14.5, 5.6))
    positions = np.arange(len(tasks))
    width = 0.15
    colors = ["0.25", "tab:orange", "tab:green", "tab:purple", "tab:blue"]
    for index, (condition, label, _memory, _kind) in enumerate(CONDITIONS):
        values = []
        for task in tasks:
            match = next(row for row in payload["rows"] if row["task"] == task and row["condition"] == condition)
            values.append(float(match["success_rate"]))
        axis.bar(positions + (index - 2) * width, values, width, label=label, color=colors[index])
    bases = [
        next(row["base_success_rate"] for row in payload["rows"] if row["task"] == task and row["condition"] == "default_m50")
        for task in tasks
    ]
    axis.plot(positions, bases, "o", color="tab:red", markersize=3, label="base")
    axis.set_xticks(positions, [task.removesuffix("-v3") for task in tasks], rotation=90, fontsize=7)
    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel("Success rate")
    axis.set_title("EMA compressor conditions")
    axis.legend(frameon=False, ncol=3, fontsize=8)
    figure.tight_layout()
    path = reports_dir() / "general_task_benchmark" / "ema_conditions.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)
    print(path, flush=True)


def _write_markdown(payload: dict) -> None:
    lines = [
        "# EMA compressor conditions",
        "",
        "EMA-centered compressor, top-1 retrieval, flow weight 1.",
        "Default exponent: `p = clip(r / beta, 0.05, 4)` with `r` the published base success rate and `beta` the retrieval cosine.",
        "Constant strength: `gamma(t) = t^0.5` on the shared 50-episode bank.",
        "Other-task and same-task memories are filters of that 50-episode bank.",
        "The 300-episode bank pools the first 300 stored episodes of every evaluation task.",
        "",
        "| Task | Base | Default m50 | t^0.5 | Other tasks | Same task | Default m300 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task in EVAL_TASKS:
        by_condition = {row["condition"]: row for row in payload["rows"] if row["task"] == task}
        base = by_condition["default_m50"]
        cells = " | ".join(f"{by_condition[name]['n_success']}/100" for name, _label, _memory, _kind in CONDITIONS)
        lines.append(f"| {task.removesuffix('-v3')} | {base['base_successes']} | {cells} |")
    lines.append("")
    for condition, label, _memory, _kind in CONDITIONS:
        values = [row["success_rate"] for row in payload["rows"] if row["condition"] == condition]
        lines.append(f"- {label} macro: {float(np.mean(values)):.2f}")
    path = reports_dir() / "general_task_benchmark" / "ema_conditions.md"
    path.write_text("\n".join(lines) + "\n")
    print(path, flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--policy", default="lerobot/smolvla_metaworld")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument(
        "--conditions",
        nargs="*",
        default=[name for name, _label, _memory, _kind in CONDITIONS],
        choices=[name for name, _label, _memory, _kind in CONDITIONS],
    )
    args = parser.parse_args()
    apply_default_env()
    from robot_memory.policy_runtime import load_runtime

    benchmark = results_dir() / "general_task_benchmark"
    rates = _published_rates(benchmark)
    root = benchmark / "ema_conditions"
    root.mkdir(parents=True, exist_ok=True)
    if "pow_0.50_m50" in args.conditions:
        _adopt_pow05(benchmark, root)
    banks = {
        "shared50": _load_shared(benchmark / "compressor_ema" / "banks" / "shared_m50.npz", 50),
    }
    if "default_m300" in args.conditions:
        banks["shared300"] = _ensure_shared_m300(benchmark, args.device)
    module = _load_encoder(
        benchmark / "compressor_ema",
        "last_h",
        args.device,
        checkpoint_path=benchmark / "compressor_ema" / "checkpoints" / "general_last_h_ema.pt",
    )
    if not getattr(module, "ema_centered", False) or getattr(module, "center_mean", None) is None:
        raise SystemExit("EMA checkpoint did not load an ema_mean for retrieval centering")
    selected = list(args.tasks) if args.tasks else list(EVAL_TASKS)
    unknown = [task for task in selected if task not in rates]
    if unknown:
        raise SystemExit(f"unknown tasks {unknown}")
    by_name = {name: (label, memory, kind) for name, label, memory, kind in CONDITIONS}
    for task in selected:
        pending = []
        _manifest, online_ids, _version = _online_ids(task)
        for condition in args.conditions:
            path = root / condition / f"{task}.jsonl"
            if _complete(path, online_ids) is None:
                pending.append(condition)
        if not pending:
            print(f"skip {task}: requested conditions complete", flush=True)
            continue
        runtime = load_runtime(task, args.policy, args.device)
        try:
            for condition in pending:
                label, memory, kind = by_name[condition]
                bank_name = "shared300" if memory == "shared300" else "shared50"
                episodes = _run_condition(
                    condition=condition,
                    label=label,
                    memory=memory,
                    schedule_kind=kind,
                    task_row=rates[task],
                    root=root,
                    runtime=runtime,
                    module=module,
                    bank=banks[bank_name],
                )
                successes = sum(bool(row["success"]) for row in episodes)
                print(f"{condition} {task}: {successes}/100", flush=True)
        finally:
            from lerobot.envs import close_envs

            close_envs(runtime["envs"])
        _write_summary(root, rates)
    if not _write_summary(root, rates):
        raise SystemExit("EMA condition comparison is still incomplete")
    print("EMA_CONDITIONS_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
