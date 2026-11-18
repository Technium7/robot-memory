#!/usr/bin/env python3
"""Held-out-task steering with a divergence gate against the base VLA's own plan.

Setting: Xing's EMA shared 50-episode bank with the evaluated task's memories
removed (as scripts/eval_ema_conditions_raw.py, condition exclude_task_m50).

At every replanning step the unsteered VLA chunk is sampled first, with the
same noise the steered sample uses. The retrieved memory chunk is compared with
it: the direction cosine of their summed xyz motion over the first
--gate-horizon steps. At or above --gate the steered chunk is executed;
below it the unsteered chunk is executed (steering is skipped for that chunk).
Offline, borrowed memories from opposite-direction twins agree with the VLA
only during the shared approach (+0.25) and not after (+0.02), while helpful
borrows keep agreeing (+0.5 to +0.8).

Options:
  --key raw|ema          which key retrieves (both are always logged)
  --rule rb|cosine       rb: clip(r / b, 0.05, --alpha-max) with b the EMA compressor
                         cosine (Xing's rule); cosine: cosine only, raw cosine
                         rescaled between its 5th and 95th percentile, alpha
                         log-interpolated from --alpha-max down to 0.05
  --alpha-max            exponent cap (default 4, Xing's current cap)
  --replan               actions executed per chunk before replanning (SmolVLA default 50)
  --min-cosine           also skip steering when the retrieving key's top-1 cosine is below this
                         (hard cutoff; off by default)
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.general_benchmark import append_unique_jsonl, read_jsonl  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.retrieved_steering import RetrievedActionSteerer  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from eval_ema_conditions import _allowed, _load_shared, _online_ids, _published_rates  # noqa: E402
from eval_ema_conditions_raw import COSINE_RANGE, _raw_bank  # noqa: E402
from eval_kv_steering import _bank_retriever, _load_encoder, _rollout  # noqa: E402
from eval_low_success_memory import _action_stats, _mean  # noqa: E402
from eval_shared_memory_raw import _DualRetriever, _Tap  # noqa: E402

DEFAULT_TASKS = [
    "coffee-push-v3", "coffee-pull-v3", "assembly-v3", "disassemble-v3", "plate-slide-v3",
    "sweep-v3", "door-lock-v3", "stick-push-v3", "sweep-into-v3", "pick-place-wall-v3",
]
ALPHA_MIN = 0.05


def rb_exponent(rate: float, cosine: float, cap: float) -> float:
    """Xing's rule with a configurable cap: clip(r / b, 0.05, cap); non-positive b gives the cap (or the floor at r = 0)."""
    raw = (math.inf if rate > 0 else 0.0) if cosine <= 0 else rate / cosine
    return float(min(max(raw, ALPHA_MIN), cap))


def cosine_exponent(cosine: float, low: float, high: float, cap: float) -> float:
    s = min(max((float(cosine) - low) / (high - low), 0.0), 1.0)
    return float(cap * (ALPHA_MIN / cap) ** s)


class _PriorRetriever(_DualRetriever):
    """Keeps the chunk it returned so the gate can compare it with the VLA's plan."""

    def retrieve(self, embedding):
        prior = super().retrieve(embedding)
        self.last_prior = prior.detach()
        return prior


class _GatedSteerer(RetrievedActionSteerer):
    gate: float = 0.4
    gate_horizon: int = 25
    min_cosine: float | None = None
    pick_key: str = "raw_pick"

    def _sample_actions(self, images, img_masks, lang_tokens, lang_masks, state, noise=None, **kwargs):
        import torch

        model = self.policy.model
        if noise is None:
            noise = model.sample_noise((state.shape[0], model.config.chunk_size, model.config.max_action_dim), state.device)
        base = self._original_sample(images, img_masks, lang_tokens, lang_masks, state, noise=noise)
        steered = super()._sample_actions(images, img_masks, lang_tokens, lang_masks, state, noise=noise, **kwargs)
        prior = self.retriever.last_prior.to(device=base.device, dtype=torch.float32)
        h = self.gate_horizon
        agreement = float(
            torch.nn.functional.cosine_similarity(
                prior[:h, :3].sum(dim=0), base[0, :h, :3].float().sum(dim=0), dim=0
            )
        )
        entry = dict(self.retrieval_log[-1])
        cosine_ok = self.min_cosine is None or float(entry[self.pick_key]["cosine"]) >= self.min_cosine
        keep = agreement >= self.gate and cosine_ok
        entry["gate_agreement"] = agreement
        entry["cosine_ok"] = bool(cosine_ok)
        entry["steered"] = bool(keep)
        self.retrieval_log[-1] = entry
        return steered if keep else base


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--key", choices=["raw", "ema"], default="raw")
    parser.add_argument("--rule", choices=["rb", "cosine"], default="rb")
    parser.add_argument("--alpha-max", type=float, default=4.0)
    parser.add_argument("--gate", type=float, default=0.4)
    parser.add_argument("--gate-horizon", type=int, default=25)
    parser.add_argument("--replan", type=int, default=25)
    parser.add_argument("--min-cosine", type=float, default=None)
    parser.add_argument("--tasks", nargs="*", default=DEFAULT_TASKS)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--policy", default="lerobot/smolvla_metaworld")
    args = parser.parse_args()
    apply_default_env()
    from lerobot.envs import close_envs

    from robot_memory.policy_runtime import load_runtime

    benchmark = results_dir() / "general_task_benchmark"
    rates = _published_rates(benchmark)
    mine = args.tasks[args.worker :: args.workers]
    run_name = f"{args.key}_{args.rule}_cap{args.alpha_max:g}_gate{args.gate:g}_replan{args.replan}"
    if args.min_cosine is not None:
        run_name += f"_cut{args.min_cosine:g}"
    root = benchmark / "ema_conditions_raw" / "borrow_gate" / run_name
    root.mkdir(parents=True, exist_ok=True)
    print(f"worker {args.worker}/{args.workers} {run_name}: {mine}", flush=True)

    comp_bank = _load_shared(benchmark / "compressor_ema" / "banks" / "shared_m50.npz", 50)
    raw_bank = _raw_bank(benchmark, comp_bank)
    module = _load_encoder(
        benchmark / "compressor_ema", "last_h", args.device,
        checkpoint_path=benchmark / "compressor_ema" / "checkpoints" / "general_last_h_ema.pt",
    )
    tap = _Tap(module)
    low, high = COSINE_RANGE["cosine_raw"]

    for task in mine:
        manifest, online_ids, version = _online_ids(task)
        online_ids = online_ids[: args.limit]
        log_path = root / f"{task}.jsonl"
        done = {str(r["episode_id"]) for r in read_jsonl(log_path)} if log_path.exists() else set()
        if set(online_ids) <= done:
            print(f"skip {task}: complete", flush=True)
            continue
        rate = float(rates[task]["base_success_rate"])
        if args.rule == "rb":
            def exponent_for(cosine: float, rate: float = rate) -> float:
                return rb_exponent(rate, cosine, args.alpha_max)
        else:
            def exponent_for(cosine: float) -> float:
                return cosine_exponent(cosine, low, high, args.alpha_max)
        allowed = _allowed(task, "exclude")
        action_mean, action_std = _action_stats(dataset_dir_for(task))
        runtime = load_runtime(task, args.policy, args.device)
        runtime["policy"].config.n_action_steps = args.replan
        try:
            for episode_id in online_ids:
                if episode_id in done:
                    continue
                record = manifest["episodes"][episode_id]
                seed = int(record["seed"])
                kwargs = dict(retrieval_k=1, retrieval_mode="top1", retrieval_temperature=1.0, allowed_tasks=allowed, center=False)
                retriever = _PriorRetriever(
                    _bank_retriever(comp_bank, center_mean=module.center_mean, **kwargs),
                    _bank_retriever(raw_bank, center_mean=None, **kwargs),
                    tap,
                    "raw" if args.key == "raw" else "compressed",
                    score_key="raw" if args.rule == "cosine" else "compressed",
                )
                steerer = _GatedSteerer(
                    runtime["policy"], tap, "last_h", retriever, beta=1.0, schedule="pow:0.5",
                    transform=getattr(module, "transform_net", None), action_mean=action_mean, action_std=action_std,
                    representation=getattr(module, "feature_representation", "vlm_prefix_output"),
                    schedule_from_cosine=exponent_for,
                )
                steerer.gate = args.gate
                steerer.gate_horizon = args.gate_horizon
                steerer.min_cosine = args.min_cosine
                steerer.pick_key = "raw_pick" if args.key == "raw" else "compressed_pick"
                steerer.install()
                try:
                    episode = _rollout(
                        runtime, seed, seed, None,
                        expected_fingerprint=str(record["config_fingerprint"]), fingerprint_version=version, task=task,
                    )
                finally:
                    steerer.uninstall()
                log = steerer.retrieval_log
                if not log:
                    raise SystemExit(f"{task} {episode_id} recorded no retrievals")
                pick = "raw_pick" if args.key == "raw" else "compressed_pick"
                if any(row[pick]["task"] == task for row in log):
                    raise SystemExit(f"{task} retrieved its own memory under the exclude condition")
                episode.pop("retrieval", None)
                episode.update(
                    {
                        "episode_id": episode_id, "noise_seed": seed, "config_fingerprint": str(record["config_fingerprint"]),
                        "base_success_rate": rate, "run": run_name, "key": args.key, "rule": args.rule,
                        "alpha_max": args.alpha_max, "gate": args.gate, "gate_horizon": args.gate_horizon, "replan": args.replan, "min_cosine": args.min_cosine,
                        "n_chunks": len(log),
                        "fraction_steered": _mean([float(row["steered"]) for row in log]),
                        "mean_agreement": _mean([float(row["gate_agreement"]) for row in log]),
                        "fraction_cosine_ok": _mean([float(row["cosine_ok"]) for row in log]),
                        "mean_exponent": _mean([float(row.get("gamma_exponent", float("nan"))) for row in log]),
                        "picks": [
                            {"raw": row["raw_pick"], "compressed": row["compressed_pick"], "exponent": row.get("gamma_exponent"),
                             "agreement": row["gate_agreement"], "cosine_ok": row["cosine_ok"], "steered": row["steered"]}
                            for row in log
                        ],
                    }
                )
                append_unique_jsonl(log_path, episode, "episode_id")
                print(
                    f"{run_name} {task} {episode_id}: success={episode['success']} steps={episode['n_steps']} "
                    f"steered={episode['fraction_steered']:.2f} agree={episode['mean_agreement']:+.2f}",
                    flush=True,
                )
        finally:
            close_envs(runtime["envs"])
    print("BORROW_GATE_WORKER_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
