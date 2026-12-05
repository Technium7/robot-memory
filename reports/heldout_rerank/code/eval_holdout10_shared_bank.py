#!/usr/bin/env python3
# runs on top of origin/main (006d215); copy into scripts/ there
"""Held-out EMA key with a shared 35-task bank (own task included). Same protocol as the E50 compressor arm of
eval_ema_holdout10_memory_sizes.py (intention k3, replan 20, steer 25, weight 1.0); only the bank changes: every task
contributes its own nested seed-0 50 episodes from its m300 pool, so the target's 50 are exactly the E50 own-task set.
Logs the source task of every pick. Local only (held-out experiment)."""
from __future__ import annotations

import argparse, collections, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.continual import REPLAN_INTERVAL, assert_episode_roles_disjoint, materialize_condition, nested_memory_episodes
from robot_memory.features import load_episode_arrays
from robot_memory.general_benchmark import append_unique_jsonl, read_jsonl
from robot_memory.manifest import load_manifest
from robot_memory.memory_bank import load_bank, reembed_bank
from robot_memory.paths import apply_default_env
from robot_memory.policy_runtime import load_runtime
from robot_memory.task_roster import EVAL_TASKS
from robot_memory.tasks import dataset_dir_for
from eval_cross_task_smoothness import _silence_rollout_progress
from eval_ema_holdout10_one_memory import EPISODES
from eval_ema_intention_m50 import CHUNK, _make_steerer, _plans
from eval_kv_steering import _load_encoder, _rollout
from eval_ema_holdout10_memory_sizes import SIZES

HOLD = ROOT / "results/general_task_benchmark/ema_compressor_holdout10/compressor"
OUT = ROOT / "results/general_task_benchmark/holdout10_shared_bank"
import robot_memory.manifest as _manifest

_manifest._check_episode_files = lambda *a, **k: None  # episode videos/meta are not on this machine (same as ROBOT_MEMORY_MANIFEST_ONLY)


def build_bank(module, device):
    import torch

    parts = []
    for task in EVAL_TASKS:
        pool = load_bank(ROOT / "results/general_task_benchmark/banks" / task / "m300.npz")
        ids = nested_memory_episodes(list(dict.fromkeys(pool["episode_id"])), SIZES, 0)[50]
        part = materialize_condition(pool, ids)
        episodes = {e: load_episode_arrays(dataset_dir_for(task), e, "features_last_h") for e in ids}
        new = reembed_bank(module, "last_h", part, episodes, device=device)
        new["task_id"] = [task] * len(new["episode_id"])
        assert len(set(new["episode_id"])) == 50, task
        parts.append(new)
        print(f"bank {task}: {len(new['episode_id'])} windows", flush=True)
    return {
        "z": torch.cat([p["z"] for p in parts]),
        "action_chunk": torch.cat([p["action_chunk"] for p in parts]),
        "episode_id": [e for p in parts for e in p["episode_id"]],
        "task_id": [t for p in parts for t in p["task_id"]],
        "timestep": torch.tensor([t for p in parts for t in p["timestep"]]),
    }


def main():
    import torch, yaml

    _silence_rollout_progress()
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--limit", type=int, default=EPISODES)
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--own-only", action="store_true", help="control: bank restricted to the target task (its same 50 episodes)")
    args = ap.parse_args()
    apply_default_env()
    OUT.mkdir(parents=True, exist_ok=True)
    module = _load_encoder(HOLD, "last_h", args.device, checkpoint_path=HOLD / "checkpoints/general_last_h_ema.pt")
    assert getattr(module, "ema_centered", False) and module.center_mean is not None
    bank_path = OUT / "bank_shared_e50.pt"
    if not bank_path.exists():
        bank = build_bank(module, args.device)
        torch.save(bank, bank_path)
    if args.build_only:
        return
    bank = torch.load(bank_path, weights_only=False)
    rates = {r["task"]: float(r["p_calibration"]) for r in json.loads(
        (ROOT / "results/general_task_benchmark/steering_manifest.json").read_text())["tasks"]}
    policy_id = yaml.safe_load((ROOT / "configs/general_task_benchmark.yaml").read_text())["policy"]
    for task in json.loads((HOLD.parent / "selection.json").read_text())["held_out"][args.worker :: args.workers]:
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        online = list(manifest["roles"]["online_eval"])[: args.limit]
        assert_episode_roles_disjoint(list(set(bank["episode_id"])), online)
        log = (OUT / "own_only" if args.own_only else OUT) / f"{task}.jsonl"
        log.parent.mkdir(exist_ok=True)
        done = {r["episode_id"] for r in (read_jsonl(log) if log.exists() else [])}
        todo = [e for e in online if e not in done]
        if not todo:
            print(f"skip {task}: complete", flush=True)
            continue
        runtime = load_runtime(task, policy_id, args.device)
        policy = runtime["policy"]
        assert int(policy.config.chunk_size) == CHUNK
        policy.config.n_action_steps = REPLAN_INTERVAL
        policy.reset()
        try:
            for episode_id in todo:
                record = manifest["episodes"][episode_id]
                seed = int(record["seed"])
                use = materialize_condition(bank, list(dict.fromkeys(e for e, t in zip(bank["episode_id"], bank["task_id"]) if t == task))) if args.own_only else bank
                steerer = _make_steerer(runtime, use, module, rates[task])
                steerer.install()
                try:
                    ep = _rollout(runtime, seed, seed, None, expected_fingerprint=str(record["config_fingerprint"]),
                                  fingerprint_version=int(record.get("fingerprint_version") or manifest.get("fingerprint_version") or 1),
                                  task=task)
                    plans = _plans(steerer)
                finally:
                    steerer.uninstall()
                sources = [p["selected_source_task"] for p in plans]
                assert sources and all(s is not None for s in sources), "no source task logged"
                row = {"task": task, "episode_id": episode_id, "seed": seed, "success": bool(ep["success"]),
                       "n_steps": int(ep["n_steps"]), "n_plans": len(sources),
                       "n_own": sum(s == task for s in sources), "sources": dict(collections.Counter(sources)),
                       "bank_windows": len(use["episode_id"])}
                append_unique_jsonl(log, row, "episode_id")
                print(f"{task} {episode_id}: success={row['success']} steps={row['n_steps']} own={row['n_own']}/{row['n_plans']}", flush=True)
        finally:
            runtime["env"].close()
    print("HOLDOUT_SHARED_WORKER_DONE", flush=True)


if __name__ == "__main__":
    main()
