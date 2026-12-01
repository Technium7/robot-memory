#!/usr/bin/env python3
"""Opposite-twin memory conflict ("apple left / pear right").

Same scene, opposite motion: plate-slide vs plate-slide-back, coffee-push vs coffee-pull, push vs push-back. For each
task, the default_m50 protocol (EMA compressor, shared 50-per-task bank, top-1, p = clip(r / cosine, 0.05, 2)) is
rerun with the memory restricted to
  both        the task and its twin (which one does retrieval follow?)
  twin_only   only the twin (does wrong memory drag the arm the wrong way?)
on the first ``--limit`` online_eval episodes, paired with base and default_m50 by episode id.
Per episode it logs the fraction of chunks whose memory came from the task itself.
Output: results/general_task_benchmark/twin_conflict/<condition>/<task>.jsonl
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.paths import apply_default_env, results_dir  # noqa: E402

TWINS = {
    "plate-slide-v3": "plate-slide-back-v3", "plate-slide-back-v3": "plate-slide-v3",
    "coffee-push-v3": "coffee-pull-v3", "coffee-pull-v3": "coffee-push-v3",
    "push-v3": "push-back-v3", "push-back-v3": "push-v3",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="*", default=list(TWINS))
    parser.add_argument("--conditions", nargs="*", default=["both", "twin_only"], choices=["both", "twin_only"])
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--policy", default="lerobot/smolvla_metaworld")
    args = parser.parse_args()
    apply_default_env()
    import eval_ema_conditions as ema
    from eval_kv_steering import _load_encoder
    from lerobot.envs import close_envs
    from robot_memory.general_benchmark import read_jsonl
    from robot_memory.policy_runtime import load_runtime

    benchmark = results_dir() / "general_task_benchmark"
    rates = ema._published_rates(benchmark)
    bank = ema._load_shared(benchmark / "compressor_ema" / "banks" / "shared_m50.npz", 50)
    module = _load_encoder(benchmark / "compressor_ema", "last_h", args.device,
                           checkpoint_path=benchmark / "compressor_ema" / "checkpoints" / "general_last_h_ema.pt")
    root = benchmark / "twin_conflict"
    original_online_ids, original_allowed = ema._online_ids, ema._allowed

    def limited_ids(task):
        manifest, ids, version = original_online_ids(task)
        return manifest, ids[: args.limit], version

    def allowed(task, memory):
        if memory == "both":
            return [task, TWINS[task]]
        if memory == "twin_only":
            return [TWINS[task]]
        return original_allowed(task, memory)

    ema._online_ids, ema._allowed = limited_ids, allowed
    # _run_condition refuses same/exclude violations only for those memory names, so "both"/"twin_only" pass through.
    for task in args.tasks:
        runtime = load_runtime(task, args.policy, args.device)
        try:
            for condition in args.conditions:
                rows = ema._run_condition(condition=condition, label=condition, memory=condition, schedule_kind="default",
                                          task_row=rates[task], root=root, runtime=runtime, module=module, bank=bank)
                own = sum(r["fraction_same_task"] for r in rows) / len(rows)
                print(f"{condition} {task}: {sum(r['success'] for r in rows)}/{len(rows)} success, "
                      f"own-task memory {own:.2f}", flush=True)
        finally:
            close_envs(runtime["envs"])
    for task in args.tasks:
        base = {r["episode_id"]: r["success"] for r in read_jsonl(benchmark / "online" / task / "base.jsonl")}
        default = {r["episode_id"]: r["success"] for r in read_jsonl(benchmark / "ema_conditions" / "default_m50" / f"{task}.jsonl")}
        ids = limited_ids(task)[1]
        line = [f"{task}: base {sum(base[i] for i in ids)}/{len(ids)}", f"default {sum(default[i] for i in ids)}/{len(ids)}"]
        for condition in args.conditions:
            rows = read_jsonl(root / condition / f"{task}.jsonl")
            line.append(f"{condition} {sum(r['success'] for r in rows)}/{len(rows)}")
        print("  ".join(line), flush=True)
    print("TWIN_CONFLICT_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
