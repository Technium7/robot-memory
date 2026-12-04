#!/usr/bin/env python3
"""Target-task memory-size sweep with the holdout EMA compressor.

Run after the one-memory four-arm comparison. Uses the better one-memory
retrieval method (top-1 cosine vs K3 intention) as the default, then
evaluates nested same-task banks of size 1, 5, 10, 50, and 100 drawn from
the re-embedded per-task m300 pools (seed 0). Replan 20. Frozen SmolVLA.
Do not pass --path-invariant-scale.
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
from robot_memory.general_benchmark import append_unique_jsonl, read_jsonl  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.memory_bank import load_bank  # noqa: E402
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.policy_runtime import load_runtime  # noqa: E402
from robot_memory.task_roster import tier_of  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from eval_cross_task_smoothness import _silence_rollout_progress  # noqa: E402
from eval_ema_holdout10_one_memory import (  # noqa: E402
    ACQUISITION_SEED,
    EPISODES,
    _held_out,
    _make_top1_steerer,
    _mean,
    _rate,
)
from eval_ema_intention_m50 import (  # noqa: E402
    CANDIDATES,
    CHUNK,
    HORIZON,
    MEMORY_SCALE,
    STEER_STEPS,
    _make_steerer as _make_intention_steerer,
    _plans,
)
from eval_kv_steering import _load_encoder, _rollout  # noqa: E402
from eval_schedule_grid import _complete  # noqa: E402
from run_ema_compressor_task_holdout import CHECKPOINT_NAME, holdout_root  # noqa: E402

PROTOCOL = "ema-holdout10-memory-sizes"
SIZES = (1, 5, 10, 50, 100)
METHODS = {
    "top1": "top1_target_one",
    "intention_k3": "k3_target_one",
}


def _output() -> Path:
    return holdout_root() / "memory_sizes"


def choose_method() -> str:
    summary_path = holdout_root() / "one_memory" / "summary.json"
    if not summary_path.exists():
        raise SystemExit(f"missing one-memory summary {summary_path}")
    payload = json.loads(summary_path.read_text())
    if not payload.get("complete"):
        raise SystemExit("one-memory four-arm comparison is incomplete")
    macros = {}
    for name in METHODS.values():
        rates = [row[name]["success_rate"] for row in payload["tasks"]]
        if any(rate is None for rate in rates):
            raise SystemExit(f"{name} is incomplete")
        macros[name] = sum(rates) / len(rates)
    winner_arm = max(macros, key=macros.get)
    method = next(key for key, arm in METHODS.items() if arm == winner_arm)
    print(
        f"default method {method} from one-memory macros "
        + ", ".join(f"{arm}={macros[arm]:.3f}" for arm in METHODS.values()),
        flush=True,
    )
    return method


def _task_bank(task: str) -> dict:
    path = holdout_root() / "banks" / task / "m300.npz"
    if not path.exists():
        raise SystemExit(f"missing holdout m300 bank {path}")
    bank = load_bank(path)
    unique = list(dict.fromkeys(bank["episode_id"]))
    if len(unique) < max(SIZES):
        raise SystemExit(f"{task} m300 bank has {len(unique)} episodes, need {max(SIZES)}")
    return bank


def write_report(method: str, held_out: list[str]) -> Path:
    output = _output()
    header = "| Task | Tier | " + " | ".join(f"n={size}" for size in SIZES) + " |"
    align = "|---|---|" + "|".join("---:" for _ in SIZES) + "|"
    lines = [
        "# Holdout EMA target-task memory sizes",
        "",
        f"Same 10 seed-42 holdout tasks. Compressor is the 40-task EMA Last-H. Method `{method}` "
        "is the better one-memory retrieval from `ema_holdout10_one_memory`. Nested same-task "
        "prefixes from the re-embedded m300 pools, seed 0. Replan 20. Frozen SmolVLA.",
        "",
        header,
        align,
    ]
    summary_rows = []
    for task in held_out:
        cells = {}
        for size in SIZES:
            path = output / method / f"n{size}" / f"{task}.jsonl"
            rows = read_jsonl(path) if path.exists() else []
            cells[size] = _rate(rows)
        summary_rows.append({"task": task, "tier": tier_of(task), "sizes": cells})

        def _cell(size: int) -> str:
            item = cells[size]
            if not item["n_episodes"]:
                return "—"
            return f"{item['n_success']}/{item['n_episodes']}"

        lines.append(f"| `{task}` | {tier_of(task)} | " + " | ".join(_cell(size) for size in SIZES) + " |")
    complete = all(row["sizes"][size]["n_episodes"] == EPISODES for row in summary_rows for size in SIZES)
    if complete:
        lines.append("")
        macros = {
            size: sum(row["sizes"][size]["success_rate"] for row in summary_rows) / len(summary_rows)
            for size in SIZES
        }
        lines.append("Macro: " + ", ".join(f"n={size} {macros[size]:.3f}" for size in SIZES) + ".")
        lines.append(
            f"Gains vs n=1: "
            + ", ".join(f"n={size} {macros[size] - macros[1]:+.3f}" for size in SIZES if size != 1)
            + "."
        )
        lines.append("")
    report = reports_dir() / "general_task_benchmark" / "ema_holdout10_memory_sizes.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n")
    (output / "summary.json").write_text(
        json.dumps(
            {"protocol": PROTOCOL, "method": method, "complete": complete, "sizes": list(SIZES), "tasks": summary_rows},
            indent=2,
        )
        + "\n"
    )
    print(report.read_text(), flush=True)
    return report


def main() -> int:
    _silence_rollout_progress()
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--method", choices=("auto", "top1", "intention_k3"), default="auto")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    apply_default_env()
    output = _output()
    output.mkdir(parents=True, exist_ok=True)
    held_out = _held_out()
    method = choose_method() if args.method == "auto" else args.method
    if args.report_only:
        write_report(method, held_out)
        return 0

    import yaml

    from robot_memory.retrieved_steering import RetrievedActionSteerer

    checkpoint = holdout_root() / "compressor" / "checkpoints" / f"{CHECKPOINT_NAME}.pt"
    if not checkpoint.exists():
        raise SystemExit(f"missing holdout EMA checkpoint {checkpoint}")
    module = _load_encoder(holdout_root() / "compressor", "last_h", args.device, checkpoint_path=checkpoint)
    if not getattr(module, "ema_centered", False) or getattr(module, "center_mean", None) is None:
        raise SystemExit("holdout EMA checkpoint did not load ema_mean")
    rates = {
        row["task"]: float(row["p_calibration"])
        for row in json.loads((results_dir() / "general_task_benchmark" / "steering_manifest.json").read_text())["tasks"]
    }
    config = yaml.safe_load((ROOT / "configs" / "general_task_benchmark.yaml").read_text())
    (output / "config.json").write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "held_out": held_out,
                "method": method,
                "sizes": list(SIZES),
                "replan": REPLAN_INTERVAL,
                "chunk_size": CHUNK,
                "steer_steps_k3": STEER_STEPS if method == "intention_k3" else None,
                "candidates": CANDIDATES if method == "intention_k3" else 1,
                "intention_horizon": HORIZON,
                "memory_scale": MEMORY_SCALE,
                "acquisition_seed": ACQUISITION_SEED,
                "episodes_per_task": EPISODES,
                "path_invariant_scale": False,
                "checkpoint": str(checkpoint),
                "bank": "per-task m300 nested prefixes",
            },
            indent=2,
        )
        + "\n"
    )
    kind = "intention_k3" if method == "intention_k3" else "top1"
    for task in held_out:
        dataset = dataset_dir_for(task)
        manifest = load_manifest(dataset / "manifest.json")
        online_ids = list(manifest["roles"]["online_eval"])[:EPISODES]
        if len(online_ids) != EPISODES:
            raise SystemExit(f"{task} has {len(online_ids)} online_eval episodes")
        pool = _task_bank(task)
        unique = list(dict.fromkeys(pool["episode_id"]))
        nested = nested_memory_episodes(unique, SIZES, ACQUISITION_SEED)
        pending = []
        banks = {}
        for size in SIZES:
            log_path = output / method / f"n{size}" / f"{task}.jsonl"
            if _complete(log_path, online_ids) is not None:
                print(f"skip {method} n={size} {task}", flush=True)
                continue
            memory_ids = nested[size]
            assert_episode_roles_disjoint(memory_ids, online_ids)
            if len(memory_ids) != size:
                raise SystemExit(f"{task} n={size} drew {len(memory_ids)}")
            bank = materialize_condition(pool, memory_ids)
            banks[size] = (bank, memory_ids, log_path)
            pending.append(size)
        if not pending:
            continue
        runtime = load_runtime(task, config["policy"], args.device)
        policy = runtime["policy"]
        if int(policy.config.chunk_size) != CHUNK:
            raise SystemExit(f"{task} chunk size is {policy.config.chunk_size}")
        policy.config.n_action_steps = REPLAN_INTERVAL
        policy.reset()
        try:
            for size in pending:
                bank, memory_ids, log_path = banks[size]
                log_path.parent.mkdir(parents=True, exist_ok=True)
                done = {row["episode_id"] for row in (read_jsonl(log_path) if log_path.exists() else [])}
                for episode_id in online_ids:
                    if episode_id in done:
                        continue
                    record = manifest["episodes"][episode_id]
                    seed = int(record["seed"])
                    rate = rates[task]
                    if kind == "intention_k3":
                        steerer = _make_intention_steerer(runtime, bank, module, rate)
                    else:
                        steerer = _make_top1_steerer(runtime, bank, module, rate)
                    if not isinstance(steerer, RetrievedActionSteerer):
                        raise SystemExit(f"{method} n={size} did not build a retrieved steerer")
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
                        plans = _plans(steerer) if kind == "intention_k3" else []
                    finally:
                        steerer.uninstall()
                    stored = {
                        "protocol": PROTOCOL,
                        "method": method,
                        "task": task,
                        "memory_size": size,
                        "episode_id": episode_id,
                        "seed": seed,
                        "success": bool(episode["success"]),
                        "n_steps": int(episode["n_steps"]),
                        "n_memory_episodes": len(memory_ids),
                        "n_memory_windows": len(bank["episode_id"]),
                        "n_steered_chunks": steerer.n_chunks,
                        "mean_selected_cosine": _mean(
                            [float(row["selected_cosine"]) for row in plans if row.get("selected_cosine") is not None]
                        ),
                    }
                    append_unique_jsonl(log_path, stored, "episode_id")
                    print(
                        f"{method} n={size} {task} {episode_id}: success={stored['success']} steps={stored['n_steps']}",
                        flush=True,
                    )
                finished = _complete(log_path, online_ids)
                if finished is None:
                    raise SystemExit(f"{log_path} is still incomplete")
                print(f"{method} n={size} {task}: {sum(bool(row['success']) for row in finished)}/{len(finished)}", flush=True)
        finally:
            runtime["env"].close()
        write_report(method, held_out)
    write_report(method, held_out)
    print("EMA_HOLDOUT10_MEMORY_SIZES_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
