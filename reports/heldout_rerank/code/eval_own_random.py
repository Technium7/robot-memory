#!/usr/bin/env python3
"""Random-memory controls for own-task steering (Xing's default_m50 protocol, first --limit online episodes).

Arms (bank = the evaluated task's own memories in the shared 50-episode bank):
  random_own_any_m50      a uniformly random own-task memory window at every replan (random episode, random timestep)
  random_own_matched_m50  a random own-task episode at every replan, at the window whose timestep is nearest the
                          current rollout step (right task, right phase, no learned key)
Steering strength is fixed per task at the default arm's nominal exponent alpha = steering_exponent(r) (the default arm's
own-task cosines are ~0.99, so its r/b is ~r), so only the choice of memory differs from default_m50. The EMA cosine
between the query and the chosen memory is still logged.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import eval_ema_conditions as C  # noqa: E402
import robot_memory.retrieved_steering as steering  # noqa: E402
from robot_memory.adaptive_steering import steering_exponent  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS  # noqa: E402

ARMS = {"random_own_any_m50": "random own-task memory", "random_own_matched_m50": "random own-task episode, matched timestep"}
STATE = {"seed": 0, "mode": "any", "replan": 50}


class RandomOwnRetriever(steering.CosineRetriever):
    def retrieve(self, embedding):
        query = torch.nn.functional.normalize(embedding.float().reshape(1, -1), dim=-1)
        if self.center_mean is not None:
            query = steering.apply_mean_center(query, self.center_mean)
        self.last_query = query.detach()
        scores = (query @ self.embeddings.to(device=query.device).transpose(0, 1)).reshape(-1)
        if not hasattr(self, "_rows"):
            self._rows = np.array([i for i, t in enumerate(self.task_ids) if t in self.allowed_tasks])
            self._rng = np.random.default_rng(int(STATE["seed"]))
            self._chunk = 0
        if STATE["mode"] == "any":
            index = int(self._rng.choice(self._rows))
        else:
            episodes = sorted({self.episode_ids[i] for i in self._rows})
            chosen = episodes[int(self._rng.integers(len(episodes)))]
            rows = np.array([i for i in self._rows if self.episode_ids[i] == chosen])
            step = self._chunk * int(STATE["replan"])
            index = int(rows[np.argmin([abs(int(self.timesteps[i]) - step) for i in rows])])
        self._chunk += 1
        self.last_embedding = self.embeddings[index]
        prior = self.action_chunks[index]
        self._remember(torch.tensor([index]), scores[index].detach().float().cpu().reshape(1), torch.ones(1), prior)
        self.last_diagnostics.update({"random_mode": STATE["mode"], "rollout_chunk": self._chunk - 1})
        return prior


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--cap", type=float, default=4.0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--policy", default="lerobot/smolvla_metaworld")
    args = parser.parse_args()
    apply_default_env()
    from lerobot.envs import close_envs

    from robot_memory.policy_runtime import load_runtime

    original_ids = C._online_ids
    C._online_ids = lambda task: (lambda m, ids, v: (m, ids[: args.limit], v))(*original_ids(task))
    original_bank_retriever = C._bank_retriever

    def random_bank_retriever(*a, **kw):
        retriever = original_bank_retriever(*a, **kw)
        if type(retriever) is not steering.CosineRetriever:
            raise SystemExit(f"expected a CosineRetriever, got {type(retriever).__name__}")
        retriever.__class__ = RandomOwnRetriever
        return retriever

    C._bank_retriever = random_bank_retriever
    original_rollout = C._rollout

    def seeded_rollout(runtime, seed, *a, **kw):
        STATE["seed"] = int(seed) * 7919 + (1 if STATE["mode"] == "matched" else 0)
        return original_rollout(runtime, seed, *a, **kw)

    C._rollout = seeded_rollout

    def fixed_schedule(rate, kind, cap=None):
        nominal = float(steering_exponent(rate, cap=args.cap))
        return ("constant" if nominal <= 0.0 else f"pow:{nominal:.8f}"), nominal, None

    C._schedule_for = fixed_schedule
    benchmark = results_dir() / "general_task_benchmark"
    rates = C._published_rates(benchmark)
    root = benchmark / "ema_conditions"
    bank = C._load_shared(benchmark / "compressor_ema" / "banks" / "shared_m50.npz", 50)
    module = C._load_encoder(benchmark / "compressor_ema", "last_h", args.device,
                             checkpoint_path=benchmark / "compressor_ema" / "checkpoints" / "general_last_h_ema.pt")
    tasks = (list(args.tasks) if args.tasks else list(EVAL_TASKS))[args.worker :: args.workers]
    print(f"worker {args.worker}/{args.workers}: {tasks}", flush=True)
    for task in tasks:
        _m, ids, _v = C._online_ids(task)
        pending = [arm for arm in args.arms if C._complete(root / arm / f"{task}.jsonl", ids) is None]
        if not pending:
            print(f"skip {task}: complete", flush=True)
            continue
        runtime = load_runtime(task, args.policy, args.device)
        STATE["replan"] = int(runtime["policy"].config.n_action_steps)
        try:
            for arm in pending:
                STATE["mode"] = "any" if arm == "random_own_any_m50" else "matched"
                episodes = C._run_condition(condition=arm, label=ARMS[arm], memory="same", schedule_kind="default",
                                            task_row=rates[task], root=root, runtime=runtime, module=module, bank=bank)
                print(f"{arm} {task}: {sum(bool(r['success']) for r in episodes)}/{len(episodes)}", flush=True)
        finally:
            close_envs(runtime["envs"])
    print("OWN_RANDOM_WORKER_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
