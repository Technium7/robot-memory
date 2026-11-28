#!/usr/bin/env python3
"""Twin-aware cross-task EMA key (v2) on the own-task protocol: shared m50 bank (own task included), top-1,
p = clip(r / b, 0.05, 4), first --limit online episodes. Writes ema_cross_task_compare/cross_twin2/, next to Xing's
default and cross_task arms."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_ema_conditions as C  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--policy", default="lerobot/smolvla_metaworld")
    args = parser.parse_args()
    apply_default_env()
    from lerobot.envs import close_envs

    from robot_memory.memory_bank import load_bank
    from robot_memory.policy_runtime import load_runtime

    original_ids = C._online_ids
    C._online_ids = lambda task: (lambda m, ids, v: (m, ids[: args.limit], v))(*original_ids(task))
    benchmark = results_dir() / "general_task_benchmark"
    d = benchmark / "compressor_ema_cross_task_twin_v2"
    checkpoint = d / "checkpoints" / "general_last_h_ema_cross_task_twin.pt"
    module = C._load_encoder(d, "last_h", args.device, checkpoint_path=checkpoint)
    if not getattr(module, "ema_centered", False) or getattr(module, "center_mean", None) is None:
        raise SystemExit("twin v2 checkpoint did not load an EMA mean")
    bank = load_bank(d / "banks" / "shared_m50.npz")
    rates = C._published_rates(benchmark)
    root = benchmark / "ema_cross_task_compare"
    tasks = (list(args.tasks) if args.tasks else list(EVAL_TASKS))[args.worker :: args.workers]
    print(f"worker {args.worker}/{args.workers}: {tasks}", flush=True)
    for task in tasks:
        _m, ids, _v = C._online_ids(task)
        if C._complete(root / "cross_twin2" / f"{task}.jsonl", ids) is not None:
            print(f"skip {task}: complete", flush=True)
            continue
        runtime = load_runtime(task, args.policy, args.device)
        try:
            episodes = C._run_condition(condition="cross_twin2", label="cross-task twin v2", memory="shared50",
                                        schedule_kind="default", task_row=rates[task], root=root, runtime=runtime,
                                        module=module, bank=bank, exponent_cap=4.0)
            print(f"cross_twin2 {task}: {sum(bool(r['success']) for r in episodes)}/{len(episodes)}", flush=True)
        finally:
            close_envs(runtime["envs"])
    print("OWN_TWIN2_WORKER_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
