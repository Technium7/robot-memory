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
  --memory exclude|shared50
                         exclude (default): the evaluated task's memories are removed (held out);
                         shared50: the whole shared 50-episode bank, own task included
  --rule fixed           no cosine-dependent exponent: gamma = t^0.5 for every chunk (compares
                         compressors without depending on their cosine scale)
  --r-gate R             also skip steering on tasks whose published base success rate is >= R
  --random-block P       also skip steering on a random fraction P of chunks (control; seeded per episode
                         and chunk, so it is reproducible and does not touch the policy's noise)
  --self-samples K       sample K extra unsteered chunks with separate seeded noise and log the VLA's
                         self-agreement (mean pairwise direction cosine of the K+1 plain chunks)
  --self-below A         with --self-samples, also skip steering when self-agreement is >= A
                         (steer only when the VLA disagrees with itself)
  --compressor           EMA-style compressor checkpoint to use for the EMA key instead of Xing's;
                         its bank is the raw bank's rows re-embedded by it (same rows and order)
  --fail-model           leave-one-task-out failure predictor (scripts/fit_failure_gate.py); with
                         --steer-below, also skip steering when the predicted base success from the
                         current raw prefix is at or above that value (re-evaluated every chunk)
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


def _install_steer_prefix(k: int) -> None:
    """Steer only the first ``k`` steps of each chunk: later steps keep the VLA's own velocity (Jack's prefix mask)."""
    import robot_memory.flow_steering as fs

    original = fs.guided_velocity

    def masked(v_base, x_t, prior, time, **kw):
        v = original(v_base, x_t, prior, time, **kw)
        if k < v.shape[1]:
            v = v.clone()
            v[:, k:, :] = v_base[:, k:, :]
        return v

    fs.guided_velocity = masked


def _plan_rerank(retriever, k: int, horizon: int):
    """Turn a top-1 CosineRetriever into one that keeps, among the key's top ``k``, the memory whose first
    ``horizon`` steps of summed xyz agree most with ``retriever.plan`` (the unsteered VLA chunk)."""
    import torch

    from robot_memory.retrieved_steering import apply_mean_center

    base_cls = type(retriever)

    class _PlanRerank(base_cls):
        def retrieve(self, embedding):
            query = torch.nn.functional.normalize(embedding.float().reshape(1, -1), dim=-1)
            if self.center_mean is not None:
                query = apply_mean_center(query, self.center_mean)
            self.last_query = query.detach()
            scores = (query @ self.embeddings.to(device=query.device).transpose(0, 1)).reshape(-1)
            if self.allowed_tasks is not None:
                keep = torch.tensor([task in self.allowed_tasks for task in self.task_ids or []], device=scores.device)
                scores = scores.masked_fill(~keep, float("-inf"))
            n = min(int(self.rerank_k), int(torch.isfinite(scores).sum().item()))
            top_scores, top_index = torch.topk(scores, k=n, largest=True, sorted=True)
            top_index = top_index.detach().cpu().long()
            if self.plan is None:
                raise RuntimeError("plan rerank needs the unsteered plan before retrieval")
            motion = self.action_chunks[top_index, : self.horizon, :3].sum(dim=1)
            agreement = torch.nn.functional.cosine_similarity(motion, self.plan.reshape(1, 3).cpu().float(), dim=-1)
            rank = int(agreement.argmax().item())
            index = int(top_index[rank].item())
            self.last_embedding = self.embeddings[index]
            prior = self.action_chunks[index]
            self._remember(torch.tensor([index]), top_scores[rank].detach().float().cpu().reshape(1), torch.ones(1), prior)
            self.last_diagnostics.update({
                "rerank_rank": rank, "plan_agreement": float(agreement[rank]), "top1_plan_agreement": float(agreement[0]),
                "top1_source_task": self.task_ids[int(top_index[0])] if self.task_ids else None, "top1_score": float(top_scores[0]),
            })
            self.plan = None
            return prior

    retriever.__class__ = _PlanRerank
    retriever.rerank_k = int(k)
    retriever.horizon = int(horizon)
    retriever.plan = None
    return retriever


class _GatedSteerer(RetrievedActionSteerer):
    gate: float = 0.4
    gate_horizon: int = 25
    min_cosine: float | None = None
    pick_key: str = "raw_pick"
    fail_gate: tuple | None = None  # (w, b, mean, std) numpy arrays for the evaluated task
    steer_below: float = 1.0
    task_rate: float = 0.0
    r_gate: float | None = None
    random_block: float | None = None
    self_samples: int = 0
    self_below: float | None = None
    episode_seed: int = 0
    rerank: bool = False
    skip_first: int = 0

    def _self_agreement(self, base, images, img_masks, lang_tokens, lang_masks, state) -> float | None:
        import torch

        if self.self_samples <= 0:
            return None
        model = self.policy.model
        chunk = len(self.retrieval_log)
        generator = torch.Generator(device=state.device)
        generator.manual_seed(int(self.episode_seed) * 1009 + chunk)
        shape = (state.shape[0], model.config.chunk_size, model.config.max_action_dim)
        h = self.gate_horizon
        directions = [base[0, :h, :3].float().sum(dim=0)]
        for _ in range(self.self_samples):
            extra = torch.randn(shape, generator=generator, device=state.device, dtype=base.dtype)
            sample = self._original_sample(images, img_masks, lang_tokens, lang_masks, state, noise=extra)
            directions.append(sample[0, :h, :3].float().sum(dim=0))
        d = torch.nn.functional.normalize(torch.stack(directions), dim=-1)
        cos = d @ d.T
        n = cos.shape[0]
        return float((cos.sum() - n) / (n * (n - 1)))

    def _randomly_blocked(self) -> bool:
        import random

        if self.random_block is None:
            return False
        return random.Random(int(self.episode_seed) * 1009 + len(self.retrieval_log)).random() < self.random_block

    def _predicted_success(self) -> float | None:
        import numpy as np
        import torch

        if self.fail_gate is None:
            return None
        w, b, mean, std = self.fail_gate
        z = torch.nn.functional.normalize(self.retriever.tap.last_input.float().reshape(1, -1), dim=-1)[0].cpu().numpy()
        return float(1.0 / (1.0 + np.exp(-(((z - mean) / std) @ w + b))))

    def _sample_actions(self, images, img_masks, lang_tokens, lang_masks, state, noise=None, **kwargs):
        import torch

        model = self.policy.model
        if noise is None:
            noise = model.sample_noise((state.shape[0], model.config.chunk_size, model.config.max_action_dim), state.device)
        if (self.gate <= -1.0 and self.min_cosine is None and self.fail_gate is None and self.r_gate is None
                and self.random_block is None and self.self_samples <= 0 and not self.rerank):
            # Nothing can block steering, so the unsteered sample is never used: skip it.
            steered = super()._sample_actions(images, img_masks, lang_tokens, lang_masks, state, noise=noise, **kwargs)
            entry = dict(self.retrieval_log[-1])
            entry.update({"p_success": None, "needs_help": True, "gate_agreement": float("nan"), "cosine_ok": True, "steered": True})
            self.retrieval_log[-1] = entry
            return steered
        base = self._original_sample(images, img_masks, lang_tokens, lang_masks, state, noise=noise)
        if self.rerank:
            # The gate's unsteered chunk (same noise) is the rerank plan, so the rerank costs no extra sample.
            self.retriever.compressed.plan = base[0, : self.gate_horizon, :3].float().sum(dim=0).detach().cpu()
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
        p_success = self._predicted_success()
        needs_help = p_success is None or p_success < self.steer_below
        rate_ok = self.r_gate is None or self.task_rate < self.r_gate
        blocked = self._randomly_blocked()
        self_agreement = self._self_agreement(base, images, img_masks, lang_tokens, lang_masks, state)
        unsure = self.self_below is None or (self_agreement is not None and self_agreement < self.self_below)
        early = len(self.retrieval_log) <= self.skip_first  # chunk index (1-based) within the first skip_first chunks
        entry["early_blocked"] = bool(early)
        # Plan logging (normalized action space): summed xyz over 25 and 50 steps and mean gripper over 25 steps,
        # for the unsteered plan and the retrieved memory, so endpoint and gripper checks can be tested offline.
        r4 = lambda t: [round(float(x), 4) for x in t]
        entry["plan_log"] = {
            "plan_xyz25": r4(base[0, :25, :3].float().sum(dim=0)), "mem_xyz25": r4(prior[:25, :3].sum(dim=0)),
            "plan_xyz50": r4(base[0, :50, :3].float().sum(dim=0)), "mem_xyz50": r4(prior[:50, :3].sum(dim=0)),
            "plan_grip25": round(float(base[0, :25, 3].float().mean()), 4), "mem_grip25": round(float(prior[:25, 3].mean()), 4),
        }
        keep = not early and agreement >= self.gate and cosine_ok and needs_help and rate_ok and not blocked and unsure
        entry["rate_ok"] = bool(rate_ok)
        entry["random_blocked"] = bool(blocked)
        entry["self_agreement"] = self_agreement
        entry["p_success"] = p_success
        entry["needs_help"] = bool(needs_help)
        entry["gate_agreement"] = agreement
        entry["cosine_ok"] = bool(cosine_ok)
        entry["steered"] = bool(keep)
        self.retrieval_log[-1] = entry
        return steered if keep else base


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--key", choices=["raw", "ema"], default="raw")
    parser.add_argument("--rule", choices=["rb", "cosine", "fixed"], default="rb")
    parser.add_argument("--memory", choices=["exclude", "shared50"], default="exclude")
    parser.add_argument("--alpha-max", type=float, default=4.0)
    parser.add_argument("--gate", type=float, default=0.4)
    parser.add_argument("--gate-horizon", type=int, default=25)
    parser.add_argument("--replan", type=int, default=25)
    parser.add_argument("--min-cosine", type=float, default=None)
    parser.add_argument("--fail-model", default=None)
    parser.add_argument("--compressor", default=None)
    parser.add_argument("--steer-below", type=float, default=0.4)
    parser.add_argument("--r-gate", type=float, default=None)
    parser.add_argument("--random-block", type=float, default=None)
    parser.add_argument("--self-samples", type=int, default=0)
    parser.add_argument("--self-below", type=float, default=None)
    parser.add_argument("--fixed-rate", type=float, default=None,
                        help="use this r for every task in r/b instead of its published base rate (b-only: no task-specific prior)")
    parser.add_argument("--steer-prefix", type=int, default=0,
                        help="steer only the first K steps of each 50-step chunk (0 = the whole chunk)")
    parser.add_argument("--beta", type=float, default=1.0, help="memory weight: gamma(t) = beta * t^alpha")
    parser.add_argument("--skip-first", type=int, default=0,
                        help="never steer the first N chunks of an episode (the approach phase)")
    parser.add_argument("--rerank-k", type=int, default=0,
                        help="rerank the compressed key's top k by direction agreement with the gate's unsteered chunk (needs --key ema)")
    parser.add_argument("--tasks", nargs="*", default=DEFAULT_TASKS)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--offset", type=int, default=0, help="skip the first N online_eval episodes (fresh-episode confirmation)")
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
    key_name = args.key
    if args.compressor is not None:
        key_name = f"comp-{Path(args.compressor).stem.removeprefix('general_last_h_ema_').removeprefix('general_last_h_')}"
    run_name = f"{key_name}_{args.rule}_cap{args.alpha_max:g}_gate{args.gate:g}_replan{args.replan}"
    if args.min_cosine is not None:
        run_name += f"_cut{args.min_cosine:g}"
    if args.fixed_rate is not None:
        run_name += f"_r{args.fixed_rate:g}"
    if args.skip_first > 0:
        run_name += f"_skip{args.skip_first}"
    if args.steer_prefix > 0:
        run_name += f"_prefix{args.steer_prefix}"
        _install_steer_prefix(args.steer_prefix)
    if args.beta != 1.0:
        run_name += f"_beta{args.beta:g}"
    if args.rerank_k > 0:
        if args.key != "ema":
            raise SystemExit("--rerank-k reranks the compressed key; use --key ema")
        run_name += f"_rerank{args.rerank_k}"
    if args.memory != "exclude":
        run_name += f"_{args.memory}"
    if args.r_gate is not None:
        run_name += f"_rgate{args.r_gate:g}"
    if args.random_block is not None:
        run_name += f"_rblock{args.random_block:g}"
    if args.self_below is not None:
        if args.self_samples <= 0:
            raise SystemExit("--self-below needs --self-samples")
        run_name += f"_self{args.self_below:.3f}"
    fail = None
    if args.fail_model is not None:
        import numpy as np

        fail = np.load(args.fail_model)
        run_name += f"_fail{args.steer_below:g}"
    root = benchmark / "ema_conditions_raw" / "borrow_gate" / run_name
    root.mkdir(parents=True, exist_ok=True)
    print(f"worker {args.worker}/{args.workers} {run_name}: {mine}", flush=True)

    comp_bank = _load_shared(benchmark / "compressor_ema" / "banks" / "shared_m50.npz", 50)
    raw_bank = _raw_bank(benchmark, comp_bank)
    checkpoint_path = Path(args.compressor) if args.compressor else benchmark / "compressor_ema" / "checkpoints" / "general_last_h_ema.pt"
    module = _load_encoder(checkpoint_path.parents[1], "last_h", args.device, checkpoint_path=checkpoint_path)
    if args.compressor is not None:
        import torch

        from robot_memory.compressors import compressor_input

        with torch.no_grad():
            z = module(compressor_input(raw_bank["z"].float().to(args.device).unsqueeze(1), "last_h"))
        comp_bank = dict(comp_bank)
        comp_bank["z"] = torch.nn.functional.normalize(z.float(), dim=-1).cpu()
        print(f"re-embedded {len(comp_bank['z'])} bank rows with {checkpoint_path}", flush=True)
    tap = _Tap(module)
    low, high = COSINE_RANGE["cosine_raw"]

    for task in mine:
        manifest, online_ids, version = _online_ids(task)
        online_ids = online_ids[args.offset : args.offset + args.limit]
        log_path = root / f"{task}.jsonl"
        done = {str(r["episode_id"]) for r in read_jsonl(log_path)} if log_path.exists() else set()
        if set(online_ids) <= done:
            print(f"skip {task}: complete", flush=True)
            continue
        rate = float(rates[task]["base_success_rate"]) if args.fixed_rate is None else float(args.fixed_rate)
        if args.rule == "rb":
            def exponent_for(cosine: float, rate: float = rate) -> float:
                return rb_exponent(rate, cosine, args.alpha_max)
        elif args.rule == "fixed":
            exponent_for = None
        else:
            def exponent_for(cosine: float) -> float:
                return cosine_exponent(cosine, low, high, args.alpha_max)
        allowed = _allowed(task, args.memory)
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
                    runtime["policy"], tap, "last_h", retriever, beta=args.beta, schedule="pow:0.5",
                    transform=getattr(module, "transform_net", None), action_mean=action_mean, action_std=action_std,
                    representation=getattr(module, "feature_representation", "vlm_prefix_output"),
                    schedule_from_cosine=exponent_for,
                )
                if args.rerank_k > 0:
                    _plan_rerank(retriever.compressed, args.rerank_k, args.gate_horizon)
                    steerer.rerank = True
                steerer.skip_first = args.skip_first
                steerer.gate = args.gate
                steerer.gate_horizon = args.gate_horizon
                steerer.min_cosine = args.min_cosine
                steerer.pick_key = "raw_pick" if args.key == "raw" else "compressed_pick"
                steerer.task_rate = rate
                steerer.r_gate = args.r_gate
                steerer.random_block = args.random_block
                steerer.self_samples = args.self_samples
                steerer.self_below = args.self_below
                steerer.episode_seed = seed
                if fail is not None:
                    k = list(map(str, fail["tasks"])).index(task)
                    steerer.fail_gate = (fail["w"][k], float(fail["b"][k]), fail["mean"][k], fail["std"][k])
                    steerer.steer_below = args.steer_below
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
                if args.memory == "exclude" and any(row[pick]["task"] == task for row in log):
                    raise SystemExit(f"{task} retrieved its own memory under the exclude condition")
                episode.pop("retrieval", None)
                episode.update(
                    {
                        "episode_id": episode_id, "noise_seed": seed, "config_fingerprint": str(record["config_fingerprint"]),
                        "base_success_rate": rate, "run": run_name, "key": args.key, "rule": args.rule,
                        "alpha_max": args.alpha_max, "gate": args.gate, "gate_horizon": args.gate_horizon, "replan": args.replan, "min_cosine": args.min_cosine,
                        "fail_model": args.fail_model, "memory": args.memory,
                        "r_gate": args.r_gate, "random_block": args.random_block, "self_samples": args.self_samples,
                        "self_below": args.self_below, "compressor": args.compressor, "rerank_k": args.rerank_k, "fixed_rate": args.fixed_rate, "skip_first": args.skip_first, "steer_prefix": args.steer_prefix, "beta": args.beta, "steer_below": args.steer_below if fail is not None else None,
                        "n_chunks": len(log),
                        "fraction_steered": _mean([float(row["steered"]) for row in log]),
                        "mean_agreement": _mean([float(row["gate_agreement"]) for row in log]),
                        "fraction_cosine_ok": _mean([float(row["cosine_ok"]) for row in log]),
                        "fraction_needs_help": _mean([float(row["needs_help"]) for row in log]),
                        "mean_exponent": _mean([float(row.get("gamma_exponent", float("nan"))) for row in log]),
                        "picks": [
                            {"raw": row["raw_pick"], "compressed": row["compressed_pick"], "exponent": row.get("gamma_exponent"),
                             "agreement": row["gate_agreement"], "cosine_ok": row["cosine_ok"], "p_success": row["p_success"],
                             "self_agreement": row.get("self_agreement"), "random_blocked": row.get("random_blocked"),
                             "steered": row["steered"], "rerank_rank": row.get("rerank_rank"),
                             "top1_source_task": row.get("top1_source_task"), "top1_plan_agreement": row.get("top1_plan_agreement"),
                             "early_blocked": row.get("early_blocked"), "plan_log": row.get("plan_log")}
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
