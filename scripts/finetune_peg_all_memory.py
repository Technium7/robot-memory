#!/usr/bin/env python3
"""Finetune the EMA compressor on all 300 peg memory episodes, then vary the bank.

The previous run adapted on the first 50 memory episodes and retrieved from
50, 100, 200, and 300. This run adapts on the first 300, which is the union of
those banks, and evaluates the same four nested peg-only prefixes. Every
retrieved episode was in the finetune set. ``compressor_val`` still selects
the checkpoint and is not stored. ``online_eval`` is unchanged.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.reporting import wilson_interval  # noqa: E402
from eval_ema_conditions import _published_rates  # noqa: E402
from eval_kv_steering import _load_encoder  # noqa: E402
from eval_low_success_memory import _mean  # noqa: E402
from finetune_peg_insert_ema import (  # noqa: E402
    SIZES,
    TASK,
    _evaluate_size,
    build_banks,
    finetune,
)

FINETUNE_COUNT = 300


def output_dir(benchmark: Path) -> Path:
    return benchmark / "peg_ema_finetune_all300"


def _previous_curve(benchmark: Path) -> dict[int, int]:
    path = benchmark / "peg_ema_finetune" / "summary.json"
    if not path.exists():
        return {}
    payload = json.loads(path.read_text())
    return {int(row["memory_episodes"]): int(row["n_success"]) for row in payload["rows"]}


def _write_report(root: Path, task_row: dict, episodes_by_size: dict[int, list[dict]], weights: Path, benchmark: Path) -> None:
    import torch

    checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    previous = _previous_curve(benchmark)
    rows = []
    for size in SIZES:
        if size not in episodes_by_size:
            continue
        episodes = episodes_by_size[size]
        successes = sum(bool(row["success"]) for row in episodes)
        low, high = wilson_interval(successes, len(episodes))
        rows.append(
            {
                "memory_episodes": size,
                "n_success": successes,
                "wilson_low": low,
                "wilson_high": high,
                "mean_exponent": _mean([float(row["mean_exponent"]) for row in episodes]),
                "mean_cosine": _mean([float(row["mean_cosine"]) for row in episodes]),
                "previous_finetune50": previous.get(size),
            }
        )
    payload = {
        "task": TASK,
        "finetune_episodes": FINETUNE_COUNT,
        "base_successes": int(task_row["base_successes"]),
        "best_epoch": checkpoint.get("best_epoch"),
        "best_val_mean_dtw": checkpoint.get("best_val_mean_dtw"),
        "initial_val_mean_dtw": checkpoint.get("initial_val_mean_dtw"),
        "rows": rows,
    }
    (root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    lines = [
        "# Peg-insert finetune on all 300 memory episodes",
        "",
        "The published 50-task EMA compressor is finetuned on the first 300 `memory_pool` episodes of `peg-insert-side-v3`.",
        "That set is the union of the 50, 100, 200, and 300 evaluation banks. Each bank is a nested prefix, re-embedded with this checkpoint.",
        "Action chunks and window times stay those of the published peg bank.",
        "`compressor_val` selects the checkpoint by retrieval DTW, with patience 15 and a cap of 50 epochs. It is not in the bank.",
        "Retrieval is top-1, flow weight 1, and `p = clip(r / beta, 0.05, 4)` with `r = 0.37`.",
        "The previous column finetuned on only the first 50 memory episodes and then grew the bank.",
        "",
        f"Peg `compressor_val` DTW before finetune: {checkpoint.get('initial_val_mean_dtw'):.4f}.",
        f"Best epoch {checkpoint.get('best_epoch')} val DTW: {checkpoint.get('best_val_mean_dtw'):.4f}.",
        "",
        "| Peg memory episodes | Finetuned on 300 | Finetuned on 50 | Mean exponent | Mean cosine |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        prior = "—" if row["previous_finetune50"] is None else f"{row['previous_finetune50']}/100"
        lines.append(
            f"| {row['memory_episodes']} | {row['n_success']}/100 | {prior} | {row['mean_exponent']:.3f} | {row['mean_cosine']:.3f} |"
        )
    lines.extend(["", f"Base on these episodes: {task_row['base_successes']}/100.", ""])
    path = reports_dir() / "general_task_benchmark" / "peg_ema_finetune_all300.md"
    path.write_text("\n".join(lines))
    print(path, flush=True)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--policy", default="lerobot/smolvla_metaworld")
    args = parser.parse_args()
    apply_default_env()
    from robot_memory.policy_runtime import load_runtime

    benchmark = results_dir() / "general_task_benchmark"
    root = output_dir(benchmark)
    root.mkdir(parents=True, exist_ok=True)
    weights = finetune(
        benchmark,
        args.device,
        n_episodes=FINETUNE_COUNT,
        destination=root / "checkpoints" / "peg_insert_ema_ft_m300.pt",
    )
    banks = build_banks(benchmark, args.device, weights, root=root, finetune_count=FINETUNE_COUNT)
    task_row = _published_rates(benchmark)[TASK]
    module = _load_encoder(root, "last_h", args.device, checkpoint_path=weights)
    if getattr(module, "center_mean", None) is None:
        raise SystemExit("finetuned checkpoint did not load an EMA mean")
    runtime = load_runtime(TASK, args.policy, args.device)
    episodes_by_size = {}
    try:
        for size in SIZES:
            episodes = _evaluate_size(size, banks[size], root, runtime, module, task_row)
            episodes_by_size[size] = episodes
            successes = sum(bool(row["success"]) for row in episodes)
            print(f"m{size}: {successes}/100", flush=True)
            _write_report(root, task_row, episodes_by_size, weights, benchmark)
    finally:
        from lerobot.envs import close_envs

        close_envs(runtime["envs"])
    _write_report(root, task_row, episodes_by_size, weights, benchmark)
    print("PEG_EMA_ALL300_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
