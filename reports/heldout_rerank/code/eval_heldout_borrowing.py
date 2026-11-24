#!/usr/bin/env python3
"""Held-out borrowing: steer every evaluation task with its own memories removed from the bank.

Uses ``eval_ema_conditions._run_condition`` unchanged with ``memory="exclude"``: top-1
retrieval from the shared 50-episode bank restricted to the other 34 evaluation tasks,
flow weight 1, and ``p = clip(r / beta, 0.05, cap)`` with ``beta`` the retrieval cosine of
the given EMA-centered compressor. This is the protocol of the ``exclude_task_m50``
("other tasks") condition in ``ema_conditions``; its cap was 2.

Two additions, neither of which changes a rollout:
  * ``--limit`` evaluates the first N ``online_eval`` episodes of each task (paired with
    the same episodes of earlier runs).
  * Every episode record also gets ``sources``: the source task of each retrieved chunk,
    in order, for borrow maps.

Results go to ``results/general_task_benchmark/heldout_borrowing/<name>/<memory>/<task>.jsonl``.
``--memory shared50`` runs the same protocol with the task's own memories kept in the bank.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402

import eval_ema_conditions as conditions  # noqa: E402
import robot_memory.retrieved_steering as steering  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS  # noqa: E402


class PlanRerankRetriever(steering.CosineRetriever):
    """Top-1 retrieval, except the winner is the top-k candidate whose motion best matches ``plan``.

    ``plan`` is the summed xyz of the unsteered VLA chunk's first ``horizon`` steps (normalized
    action space, same as the bank chunks). The chosen candidate's own cosine is reported as the
    score, so r/b uses the memory that is actually steered with.
    """

    rerank_k: int = 5
    horizon: int = 25
    plan: torch.Tensor | None = None

    def retrieve(self, embedding):
        query = torch.nn.functional.normalize(embedding.float().reshape(1, -1), dim=-1)
        if self.center_mean is not None:
            query = steering.apply_mean_center(query, self.center_mean)
        self.last_query = query.detach()
        scores = (query @ self.embeddings.to(device=query.device).transpose(0, 1)).reshape(-1)
        if self.allowed_tasks is not None:
            keep = torch.tensor([task in self.allowed_tasks for task in self.task_ids or []], device=scores.device)
            scores = scores.masked_fill(~keep, float("-inf"))
        k = min(int(self.rerank_k), int(torch.isfinite(scores).sum().item()))
        top_scores, top_index = torch.topk(scores, k=k, largest=True, sorted=True)
        top_index = top_index.detach().cpu().long()
        motion = self.action_chunks[top_index, : self.horizon, :3].sum(dim=1)
        if self.plan is None:
            raise RuntimeError("plan rerank needs the unsteered plan before retrieval")
        agreement = torch.nn.functional.cosine_similarity(motion, self.plan.reshape(1, 3).cpu().float(), dim=-1)
        rank = int(agreement.argmax().item())
        index = int(top_index[rank].item())
        self.last_embedding = self.embeddings[index]
        prior = self.action_chunks[index]
        self._remember(torch.tensor([index]), top_scores[rank].detach().float().cpu().reshape(1), torch.ones(1), prior)
        self.last_diagnostics.update({
            "rerank_k": k,
            "rerank_rank": rank,
            "plan_agreement": float(agreement[rank]),
            "top1_plan_agreement": float(agreement[0]),
            "top1_source_task": self.task_ids[int(top_index[0])] if self.task_ids else None,
            "top1_score": float(top_scores[0]),
        })
        return prior


class PlanRerankSteerer(steering.RetrievedActionSteerer):
    """Draws one unsteered VLA chunk (own seeded noise) as the plan, then retrieves with the rerank.

    With ``share_prefix`` (default) the VLM prefix is computed once and used for both the plan and the
    steered chunk, so the plan costs only its denoising steps. Without it, the plan calls SmolVLA's own
    ``sample_actions``, which recomputes the prefix.
    """

    share_prefix: bool = True
    plan_source: str = "sample"  # "sample": full unsteered chunk; "first-step": free one-step estimate

    def _first_step_plan(self, images, img_masks, lang_tokens, lang_masks, state, noise, **kwargs):
        """Plan from the steered sample's own first denoising step: no extra VLA compute.

        At t = 1 the velocity is the VLA's own (no memory has been blended in yet), so
        noise - v(noise, 1) is a one-step estimate of the unsteered chunk. The steered
        integration then reuses that same first velocity instead of recomputing it.
        """
        import robot_memory.kv_cache as kv_cache

        model = self.policy.model
        shape = (state.shape[0], model.config.chunk_size, model.config.max_action_dim)
        if noise is None:
            noise = model.sample_noise(shape, state.device)
        else:
            noise = noise.to(device=state.device, dtype=torch.float32)
        original_prefix = kv_cache.pooled_prefix_output
        prefix = original_prefix(model, images, img_masks, lang_tokens, lang_masks, state)
        past_key_values, prefix_pad_masks, _pooled = prefix
        time = torch.ones((shape[0],), dtype=torch.float32, device=state.device)
        first_v = model.denoise_step(prefix_pad_masks=prefix_pad_masks, past_key_values=past_key_values, x_t=noise, timestep=time)
        estimate = noise - first_v
        self.retriever.plan = estimate[0, : self.retriever.horizon, :3].float().sum(dim=0).detach().cpu()
        original_denoise = model.denoise_step
        used = [False]

        def denoise_once_cached(*a, **k):
            if not used[0] and k.get("x_t") is noise and bool((k["timestep"] == 1.0).all()):
                used[0] = True
                return first_v
            return original_denoise(*a, **k)

        kv_cache.pooled_prefix_output = lambda *a, **k: prefix
        model.denoise_step = denoise_once_cached
        try:
            actions = super()._sample_actions(images, img_masks, lang_tokens, lang_masks, state, noise=noise, **kwargs)
        finally:
            kv_cache.pooled_prefix_output = original_prefix
            del model.denoise_step  # back to the class method
        if self.retrieval_log:
            self.retrieval_log[-1]["plan_source"] = "first-step"
            self.retrieval_log[-1]["first_step_reused"] = bool(used[0])
        return actions

    def _sample_actions(self, images, img_masks, lang_tokens, lang_masks, state, noise=None, **kwargs):
        import robot_memory.kv_cache as kv_cache

        if self.plan_source == "first-step":
            return self._first_step_plan(images, img_masks, lang_tokens, lang_masks, state, noise, **kwargs)
        model = self.policy.model
        generator = torch.Generator(device=state.device)
        generator.manual_seed((int(abs(float(state.float().sum())) * 1e4) * 1009 + self.n_chunks) % (2**31))
        shape = (state.shape[0], model.config.chunk_size, model.config.max_action_dim)
        plan_noise = torch.randn(shape, generator=generator, device=state.device, dtype=torch.float32)
        if not self.share_prefix or self.encoder != "last_h" or self.representation == "last_layer_qkv_attention_output":
            plan = self._original_sample(images, img_masks, lang_tokens, lang_masks, state, noise=plan_noise)
            self.retriever.plan = plan[0, : self.retriever.horizon, :3].float().sum(dim=0).detach().cpu()
            return super()._sample_actions(images, img_masks, lang_tokens, lang_masks, state, noise=noise, **kwargs)
        original_prefix = kv_cache.pooled_prefix_output
        prefix = original_prefix(model, images, img_masks, lang_tokens, lang_masks, state)
        past_key_values, prefix_pad_masks, _pooled = prefix
        # Unsteered plan: LeRobot's Euler grid for NOISE_AT_ONE (dt = -1/num_steps, t = 1 + step * dt).
        num_steps = model.config.num_steps
        dt = -1.0 / num_steps
        x_t = plan_noise
        for step in range(num_steps):
            time = torch.full((shape[0],), 1.0 + step * dt, dtype=torch.float32, device=state.device)
            x_t = x_t + dt * model.denoise_step(
                prefix_pad_masks=prefix_pad_masks, past_key_values=past_key_values, x_t=x_t, timestep=time
            )
        self.retriever.plan = x_t[0, : self.retriever.horizon, :3].float().sum(dim=0).detach().cpu()
        kv_cache.pooled_prefix_output = lambda *a, **k: prefix
        try:
            return super()._sample_actions(images, img_masks, lang_tokens, lang_masks, state, noise=noise, **kwargs)
        finally:
            kv_cache.pooled_prefix_output = original_prefix


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="Output folder under heldout_borrowing/.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="EMA-centered compressor checkpoint.")
    parser.add_argument("--bank", type=Path, required=True, help="Shared 50-episode bank embedded with that compressor.")
    parser.add_argument("--cap", type=float, default=2.0)
    parser.add_argument("--memory", choices=["exclude", "shared50"], default="exclude",
                        help="exclude: other 34 tasks only (held-out). shared50: whole shared bank, own task included.")
    parser.add_argument(
        "--fixed-r",
        type=float,
        default=None,
        help="Use this r for every task instead of its published base rate, so the exponent depends on b only.",
    )
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--rerank-k", type=int, default=0,
                        help="If > 0, pick among the key's top-k memories the one whose motion best matches an unsteered VLA plan.")
    parser.add_argument("--plan-horizon", type=int, default=25)
    parser.add_argument("--plan-source", choices=["sample", "first-step"], default="sample",
                        help="sample: full unsteered chunk as the plan. first-step: one-step estimate from the steered sample's first denoising step (no extra compute).")
    parser.add_argument("--recompute-plan-prefix", action="store_true",
                        help="Plan via SmolVLA's own sample_actions (recomputes the VLM prefix). Default shares the prefix.")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    apply_default_env()
    from robot_memory.memory_bank import load_bank
    from robot_memory.policy_runtime import load_runtime

    benchmark = results_dir() / "general_task_benchmark"
    tasks = list(args.tasks) if args.tasks else list(EVAL_TASKS)
    mine = [task for index, task in enumerate(tasks) if index % args.workers == args.worker]

    original_online_ids = conditions._online_ids

    def first_online_ids(task: str):
        manifest, online_ids, version = original_online_ids(task)
        return manifest, online_ids[: args.limit], version

    conditions._online_ids = first_online_ids

    # Keep the source task of every retrieved chunk on the episode record.
    original_fraction = conditions._same_task_fraction
    original_append = conditions.append_unique_jsonl
    last_log: list[dict] = []
    current = [""]

    def fraction_and_keep(log, task):
        last_log[:] = list(log)
        return original_fraction(log, task)

    def append_with_sources(path, row, key):
        row["published_base_rate"] = published[current[0]]
        sources = []
        for entry in last_log:
            names = entry.get("source_tasks") or []
            sources.append(str(names[0]) if names else None)
        row["sources"] = sources
        if any("rerank_rank" in entry for entry in last_log):
            row["rerank"] = [
                {key_: entry.get(key_) for key_ in ("rerank_rank", "plan_agreement", "top1_plan_agreement", "top1_source_task", "first_step_reused")}
                for entry in last_log
            ]
        return original_append(path, row, key)

    conditions._same_task_fraction = fraction_and_keep
    conditions.append_unique_jsonl = append_with_sources

    if args.rerank_k > 0:
        original_bank_retriever = conditions._bank_retriever

        def rerank_bank_retriever(*a, **kw):
            retriever = original_bank_retriever(*a, **kw)
            if type(retriever) is not steering.CosineRetriever:
                raise SystemExit(f"rerank expects a CosineRetriever, got {type(retriever).__name__}")
            retriever.__class__ = PlanRerankRetriever
            retriever.rerank_k = int(args.rerank_k)
            retriever.horizon = int(args.plan_horizon)
            retriever.plan = None
            return retriever

        conditions._bank_retriever = rerank_bank_retriever
        steering.RetrievedActionSteerer = PlanRerankSteerer
        PlanRerankSteerer.share_prefix = not args.recompute_plan_prefix
        PlanRerankSteerer.plan_source = args.plan_source

    module = conditions._load_encoder(args.checkpoint.parents[1], "last_h", args.device, checkpoint_path=args.checkpoint)
    if not getattr(module, "ema_centered", False) or getattr(module, "center_mean", None) is None:
        raise SystemExit(f"{args.checkpoint} did not load an EMA mean for retrieval centering")
    bank = load_bank(args.bank)
    rates = conditions._published_rates(benchmark)
    published = {task: float(row["base_success_rate"]) for task, row in rates.items()}
    if args.fixed_r is not None:
        rates = {task: {**row, "base_success_rate": float(args.fixed_r)} for task, row in rates.items()}
    root = benchmark / "heldout_borrowing" / args.name
    print(
        f"worker {args.worker}/{args.workers} {args.name} cap {args.cap} first {args.limit} "
        f"r={'published' if args.fixed_r is None else args.fixed_r}: {mine}",
        flush=True,
    )
    for task in mine:
        current[0] = task
        _manifest, online_ids, _version = first_online_ids(task)
        if conditions._complete(root / args.memory / f"{task}.jsonl", online_ids) is not None:
            print(f"skip {task}: complete", flush=True)
            continue
        runtime = load_runtime(task, "lerobot/smolvla_metaworld", args.device)
        try:
            episodes = conditions._run_condition(
                condition=args.memory,
                label=f"{'other tasks' if args.memory == 'exclude' else 'shared'} m50 ({args.name})",
                memory=args.memory,
                schedule_kind="default",
                task_row=rates[task],
                root=root,
                runtime=runtime,
                module=module,
                bank=bank,
                exponent_cap=args.cap,
            )
            print(f"{args.name} {task}: {sum(bool(row['success']) for row in episodes)}/{len(episodes)}", flush=True)
        finally:
            from lerobot.envs import close_envs

            close_envs(runtime["envs"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
