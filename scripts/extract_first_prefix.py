#!/usr/bin/env python3
"""First-frame raw prefix features for every online_eval episode, labelled with base VLA success.

Training data for the failure-predictor gate (scripts/fit_failure_gate.py). For each
episode the environment is reset with the episode's seed exactly as in an online
rollout, the raw 960-D VLM prefix of the first observation is captured (the same
vector the raw retrieval key uses), and the rollout is aborted before any action is
sampled. The label is the episode's success in the unsteered base run
(results/general_task_benchmark/online/<task>/base.jsonl, same ids and seeds).

Output: results/general_task_benchmark/failure_gate/first_prefix/<task>.npz with
z (n, 960, L2-normalized), success (n,), episode_id (n,).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.general_benchmark import read_jsonl  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.retrieved_steering import RetrievedActionSteerer  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from eval_ema_conditions import EVAL_TASKS, _load_shared, _online_ids  # noqa: E402
from eval_kv_steering import _bank_retriever, _load_encoder, _rollout  # noqa: E402
from eval_low_success_memory import _action_stats  # noqa: E402
from eval_shared_memory_raw import _Tap  # noqa: E402


class _Captured(Exception):
    pass


class _CaptureRetriever:
    """Stores the first raw prefix query, then aborts the rollout."""

    def __init__(self, inner, tap: _Tap) -> None:
        self.inner = inner
        self.tap = tap
        self.center_mean = None
        self.last_embedding = None
        self.last_diagnostics = None
        self.query = None

    def retrieve(self, embedding):
        import torch

        self.query = torch.nn.functional.normalize(self.tap.last_input.float().reshape(1, -1), dim=-1)[0].cpu()
        raise _Captured


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="*", default=EVAL_TASKS)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--policy", default="lerobot/smolvla_metaworld")
    args = parser.parse_args()
    apply_default_env()
    import numpy as np
    from lerobot.envs import close_envs

    from robot_memory.policy_runtime import load_runtime

    benchmark = results_dir() / "general_task_benchmark"
    out_dir = Path(args.out_dir) if args.out_dir else benchmark / "failure_gate" / "first_prefix"
    out_dir.mkdir(parents=True, exist_ok=True)
    comp_bank = _load_shared(benchmark / "compressor_ema" / "banks" / "shared_m50.npz", 50)
    module = _load_encoder(
        benchmark / "compressor_ema", "last_h", args.device,
        checkpoint_path=benchmark / "compressor_ema" / "checkpoints" / "general_last_h_ema.pt",
    )
    tap = _Tap(module)
    for task in args.tasks[args.worker :: args.workers]:
        out = out_dir / f"{task}.npz"
        if out.exists():
            print(f"skip {task}", flush=True)
            continue
        manifest, online_ids, version = _online_ids(task)
        base = {str(r["episode_id"]): bool(r["success"]) for r in read_jsonl(benchmark / "online" / task / "base.jsonl")}
        ids = [i for i in online_ids if i in base][: args.limit]
        action_mean, action_std = _action_stats(dataset_dir_for(task))
        runtime = load_runtime(task, args.policy, args.device)
        zs = []
        try:
            for episode_id in ids:
                record = manifest["episodes"][episode_id]
                seed = int(record["seed"])
                retriever = _CaptureRetriever(
                    _bank_retriever(comp_bank, center_mean=module.center_mean, retrieval_k=1, retrieval_mode="top1",
                                    retrieval_temperature=1.0, allowed_tasks=None, center=False),
                    tap,
                )
                steerer = RetrievedActionSteerer(
                    runtime["policy"], tap, "last_h", retriever, beta=1.0, schedule="pow:0.5",
                    action_mean=action_mean, action_std=action_std,
                    representation=getattr(module, "feature_representation", "vlm_prefix_output"),
                )
                steerer.install()
                try:
                    _rollout(runtime, seed, seed, None, expected_fingerprint=str(record["config_fingerprint"]),
                             fingerprint_version=version, task=task)
                except _Captured:
                    pass
                finally:
                    steerer.uninstall()
                if retriever.query is None:
                    raise SystemExit(f"{task} {episode_id}: no prefix captured")
                zs.append(retriever.query.numpy())
        finally:
            close_envs(runtime["envs"])
        np.savez(out, z=np.stack(zs).astype(np.float32), success=np.array([base[i] for i in ids]),
                 episode_id=np.array(ids))
        print(f"{task}: {len(ids)} episodes, base success {np.mean([base[i] for i in ids]):.2f}", flush=True)
    print("FIRST_PREFIX_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
