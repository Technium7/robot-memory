#!/usr/bin/env python3
"""Raw-prefix retrieval under Xing's EMA-compressor conditions.

Mirrors scripts/eval_ema_conditions.py: the same EMA shared 50-episode bank
rows, the same task filter per condition (``exclude_task_m50`` removes the
evaluated task, so only other tasks' memories can be retrieved), the same
rollout seeds, and the same exponent rule ``clip(r / cosine, 0.05, 2)`` with
``r`` the published base success rate.

At every replanning step both keys are computed from the same observation:
the EMA compressor's centered 64-D output and the L2-normalized 960-D pooled
prefix (the compressor's input, uncentered). Both use the same task filter.
The exponent always comes from the EMA compressor's top-1 cosine, as in
Xing's run, so the steering strength matches his and only the chunk differs.
The raw pick steers. Both picks are logged on every query.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.general_benchmark import append_unique_jsonl, read_jsonl  # noqa: E402
from robot_memory.memory_bank import load_bank  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.shared_memory import subset_bank  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from eval_kv_steering import _bank_retriever, _load_encoder, _rollout  # noqa: E402
from eval_low_success_memory import _action_stats, _mean  # noqa: E402
from eval_ema_conditions import CONDITIONS, _allowed, _complete, _load_shared, _online_ids, _published_rates, _schedule_for  # noqa: E402
from eval_shared_memory_raw import _DualRetriever, _Tap  # noqa: E402

RUNNABLE = {name: (label, memory, kind) for name, label, memory, kind in CONDITIONS if memory in {"shared50", "exclude", "same"}}

# Cosine-only exponent: no base success rate. The cosine is rescaled between the
# 5th and 95th percentile of top-1 cosines from the exclude_task_m50 default run
# (no success labels used), then alpha is log-interpolated from ALPHA_MAX (weak
# steering, worst match) to ALPHA_MIN (near replay, best match). Steering never
# switches off.
COSINE_RANGE = {"cosine_ema": (0.604, 0.960), "cosine_raw": (0.890, 0.981)}
ALPHA_MIN, ALPHA_MAX = 0.05, 2.0


def cosine_only_exponent(cosine: float, low: float, high: float) -> float:
    s = min(max((float(cosine) - low) / (high - low), 0.0), 1.0)
    return ALPHA_MAX * (ALPHA_MIN / ALPHA_MAX) ** s


def _raw_bank(benchmark: Path, reference: dict) -> dict:
    """The raw-key bank with exactly the rows of the EMA shared 50-episode bank, in the same order."""
    import torch

    parts_z, ids, steps = [], [], []
    for task in EVAL_TASKS:
        selected = json.loads((benchmark / "banks" / task / "selected_episodes.json").read_text())
        subset = subset_bank(load_bank(benchmark / "banks_raw" / task / "m300.npz"), selected[:50])
        parts_z.append(subset["z"])
        ids.extend(subset["episode_id"])
        steps.extend(int(t) for t in subset["timestep"])
    if ids != list(reference["episode_id"]) or steps != [int(t) for t in reference["timestep"]]:
        raise SystemExit("raw bank rows differ from the EMA shared bank")
    raw = dict(reference)
    raw["z"] = torch.nn.functional.normalize(torch.cat(parts_z).float(), dim=-1)
    return raw


def _expected_steps(benchmark: Path, task: str) -> float:
    """Shard weight: Xing's step counts on the shared bank when present, else a flat guess."""
    path = benchmark / "shared_memory_m50" / f"{task}.jsonl"
    return float(sum(int(row["n_steps"]) for row in read_jsonl(path))) if path.exists() else 30000.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", choices=sorted(RUNNABLE), default="exclude_task_m50")
    parser.add_argument(
        "--exponent",
        choices=["default", *COSINE_RANGE],
        default="default",
        help="default: Xing's clip(r / EMA cosine, 0.05, 2). cosine_ema / cosine_raw: cosine only, no base rate.",
    )
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None, help="run only the first N online_eval episodes per task")
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--policy", default="lerobot/smolvla_metaworld")
    args = parser.parse_args()
    apply_default_env()
    from lerobot.envs import close_envs

    from robot_memory.policy_runtime import load_runtime
    from robot_memory.retrieved_steering import RetrievedActionSteerer

    label, memory, kind = RUNNABLE[args.condition]
    benchmark = results_dir() / "general_task_benchmark"
    rates = _published_rates(benchmark)
    tasks = list(args.tasks) if args.tasks else list(EVAL_TASKS)
    loads = [0.0] * args.workers
    shards: list[list[str]] = [[] for _ in range(args.workers)]
    for task in sorted(tasks, key=lambda t: -_expected_steps(benchmark, t)):
        index = loads.index(min(loads))
        shards[index].append(task)
        loads[index] += _expected_steps(benchmark, task)
    mine = shards[args.worker]
    run_name = args.condition if args.exponent == "default" else f"{args.condition}_{args.exponent}"
    print(f"worker {args.worker}/{args.workers} {run_name}: {mine}", flush=True)

    comp_bank = _load_shared(benchmark / "compressor_ema" / "banks" / "shared_m50.npz", 50)
    raw_bank = _raw_bank(benchmark, comp_bank)
    module = _load_encoder(
        benchmark / "compressor_ema",
        "last_h",
        args.device,
        checkpoint_path=benchmark / "compressor_ema" / "checkpoints" / "general_last_h_ema.pt",
    )
    if not getattr(module, "ema_centered", False) or getattr(module, "center_mean", None) is None:
        raise SystemExit("EMA checkpoint did not load an ema_mean for retrieval centering")
    tap = _Tap(module)
    root = results_dir() / "general_task_benchmark" / "ema_conditions_raw" / run_name
    root.mkdir(parents=True, exist_ok=True)

    for task in mine:
        manifest, online_ids, version = _online_ids(task)
        online_ids = online_ids[: args.limit]
        log_path = root / f"{task}.jsonl"
        done_ids = {str(row["episode_id"]) for row in read_jsonl(log_path)} if log_path.exists() else set()
        if set(online_ids) <= done_ids:
            print(f"skip {task}: first {len(online_ids)} episodes complete", flush=True)
            continue
        rate = float(rates[task]["base_success_rate"])
        if args.exponent == "default":
            schedule, nominal, schedule_from_cosine = _schedule_for(rate, kind)
        else:
            low, high = COSINE_RANGE[args.exponent]
            nominal = cosine_only_exponent((low + high) / 2, low, high)
            schedule = f"pow:{nominal:.8f}"

            def schedule_from_cosine(cosine: float, low: float = low, high: float = high) -> float:
                return cosine_only_exponent(cosine, low, high)
        allowed = _allowed(task, memory)
        action_mean, action_std = _action_stats(dataset_dir_for(task))
        runtime = load_runtime(task, args.policy, args.device)
        try:
            done = {str(row["episode_id"]) for row in read_jsonl(log_path)} if log_path.exists() else set()
            for episode_id in online_ids:
                if episode_id in done:
                    continue
                record = manifest["episodes"][episode_id]
                seed = int(record["seed"])
                kwargs = dict(retrieval_k=1, retrieval_mode="top1", retrieval_temperature=1.0, allowed_tasks=allowed, center=False)
                retriever = _DualRetriever(
                    _bank_retriever(comp_bank, center_mean=module.center_mean, **kwargs),
                    _bank_retriever(raw_bank, center_mean=None, **kwargs),
                    tap,
                    "raw",
                    score_key="raw" if args.exponent == "cosine_raw" else "compressed",
                )
                steerer = RetrievedActionSteerer(
                    runtime["policy"],
                    tap,
                    "last_h",
                    retriever,
                    beta=1.0,
                    schedule=schedule,
                    transform=getattr(module, "transform_net", None),
                    action_mean=action_mean,
                    action_std=action_std,
                    representation=getattr(module, "feature_representation", "vlm_prefix_output"),
                    schedule_from_cosine=schedule_from_cosine,
                )
                steerer.install()
                try:
                    episode = _rollout(
                        runtime,
                        seed,
                        seed,
                        None,
                        expected_fingerprint=str(record["config_fingerprint"]),
                        fingerprint_version=version,
                        task=task,
                    )
                finally:
                    steerer.uninstall()
                log = steerer.retrieval_log
                if not log:
                    raise SystemExit(f"{task} {episode_id} recorded no retrievals")
                same_raw = _mean([float(row["raw_pick"]["task"] == task) for row in log])
                same_comp = _mean([float(row["compressed_pick"]["task"] == task) for row in log])
                if memory == "exclude" and (same_raw or same_comp):
                    raise SystemExit(f"{task} retrieved its own memory under the exclude condition")
                episode.update(
                    {
                        "episode_id": episode_id,
                        "noise_seed": seed,
                        "config_fingerprint": str(record["config_fingerprint"]),
                        "base_success_rate": rate,
                        "condition": run_name,
                        "exponent_rule": args.exponent,
                        "condition_label": label,
                        "memory": memory,
                        "key": "raw_prefix",
                        "nominal_exponent": nominal,
                        "mean_cosine": _mean([float(row["scores"][0]) for row in log]),
                        "mean_exponent": _mean([float(row.get("gamma_exponent", nominal)) for row in log]),
                        "fraction_same_task": same_raw,
                        "fraction_same_task_compressed": same_comp,
                        "fraction_same_row": _mean([float(row["raw_pick"]["index"] == row["compressed_pick"]["index"]) for row in log]),
                        "fraction_same_episode": _mean(
                            [float(row["raw_pick"]["episode_id"] == row["compressed_pick"]["episode_id"]) for row in log]
                        ),
                        "picks": [
                            {"raw": row["raw_pick"], "compressed": row["compressed_pick"], "exponent": row.get("gamma_exponent", nominal)}
                            for row in log
                        ],
                        "n_steered_chunks": steerer.n_chunks,
                    }
                )
                episode.pop("retrieval", None)
                append_unique_jsonl(log_path, episode, "episode_id")
                print(
                    f"raw {run_name} {task} {episode_id}: success={episode['success']} steps={episode['n_steps']} "
                    f"agree={episode['fraction_same_row']:.2f} exponent={episode['mean_exponent']:.3f}",
                    flush=True,
                )
        finally:
            close_envs(runtime["envs"])
    print("EMA_CONDITIONS_RAW_WORKER_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
