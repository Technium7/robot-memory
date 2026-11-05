#!/usr/bin/env python3
"""Compare our prefix compressor with the Last-KV compressor on one task.

All retrieval conditions share one memory of successful expert demos, kept apart
from the training demos, and run on the same test scenes, flow noise, schedule,
and beta. Only the retrieval key differs. ``xing_prefix`` uses the Last-KV recipe
on prefix features, which separates the effect of the feature from the recipe.

Stages:
    python scripts/extract_hidden_states.py --stride 4 --denoise-steps --output data/compressor_compare ...
    python scripts/compare_compressors.py train
    python scripts/compare_compressors.py run

Finished episodes are skipped on restart.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.paths import apply_default_env, data_dir, results_dir  # noqa: E402
from robot_memory.survey import paired_comparison, wilson_interval  # noqa: E402

TASK = "push-wall-v3"
CONDITIONS = ("unsteered", "raw_prefix", "raw_kv", "ours", "xing_kv", "xing_prefix", "random", "oracle")
COMPARISONS = (
    ("xing_kv", "unsteered"),
    ("ours", "unsteered"),
    ("xing_prefix", "unsteered"),
    ("raw_kv", "unsteered"),
    ("raw_prefix", "unsteered"),
    ("oracle", "unsteered"),
    ("random", "unsteered"),
    ("xing_kv", "raw_kv"),
    ("ours", "raw_prefix"),
    ("xing_prefix", "raw_prefix"),
    ("xing_kv", "ours"),
    ("xing_kv", "xing_prefix"),
    ("raw_kv", "raw_prefix"),
)
QUERY = {"raw_prefix": "prefix", "ours": "prefix", "xing_prefix": "prefix", "random": "prefix", "raw_kv": "last_kv", "xing_kv": "last_kv"}
HORIZON = 16
SPLITS = {
    "train": (60000, 200),
    "val": (60200, 40),
    "memory": (60240, 50),
    "retrieval_test": (60400, 40),
}
TEST_START = 60300
TEST_SCENES = 100


def _load_split(root: Path, name: str, normalizer) -> dict:
    """Load rows with HORIZON real future actions, so every recipe sees the same rows."""
    import numpy as np
    import torch

    from robot_memory.flow_steering import normalize_env_actions

    start, count = SPLITS[name]
    rows = {"prefix": [], "last_kv": [], "chunks": [], "windows": [], "steps": [], "episodes": [], "scenes": []}
    for seed in range(start, start + count):
        path = root / TASK / f"seed_{seed}_noise_0.npz"
        if not path.exists():
            continue
        demo = np.load(path)
        if not demo["success"]:
            raise SystemExit(f"{path} is a failed demo")
        keep = demo["steps"] + HORIZON <= len(demo["actions"])
        normalized = normalize_env_actions(torch.as_tensor(demo["actions"]), normalizer).cpu()
        rows["prefix"].append(torch.as_tensor(demo["prefix"][keep]))
        rows["last_kv"].append(torch.as_tensor(demo["last_kv"][keep]))
        rows["chunks"].append(torch.as_tensor(demo["action_chunks"][keep]))
        steps = demo["steps"][keep].tolist()
        rows["windows"].append(torch.stack([normalized[step : step + HORIZON] for step in steps]))
        rows["steps"] += steps
        rows["episodes"] += [f"seed_{seed}"] * len(steps)
        rows["scenes"].append(demo["scene"])
    if not rows["steps"]:
        raise SystemExit(f"No demos for split {name} under {root}")
    for key in ("prefix", "last_kv", "chunks", "windows"):
        rows[key] = torch.cat(rows[key]).to(dtype=torch.float32)
    return rows


def _train_ours(split: dict, device: str, seed: int):
    """Our recipe: 50-step raw-action DTW, fixed temperatures, and fixed length."""
    import torch

    from robot_memory.compressor import Compressor, contrastive_loss, dtw_distances

    torch.manual_seed(seed)
    chunks = split["chunks"].to(device)
    blocks = torch.split(chunks, 128)
    distances = torch.cat([torch.cat([dtw_distances(a, b) for b in blocks], dim=1) for a in blocks], dim=0)
    inputs = split["prefix"].to(device)
    model = Compressor(inputs.shape[1], 64, 256).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(2000):
        batch = torch.randperm(len(inputs), device=device)[:128]
        loss = contrastive_loss(model(inputs[batch]), distances[batch][:, batch], 0.1, 0.1)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.cpu().eval()


def _train_xing(train: dict, val: dict, feature: str, device: str, seed: int):
    """The Last-KV recipe from configs/kv_compressor.yaml, on either feature."""
    from robot_memory.compressors import LastKVCompressor
    from robot_memory.train_loop import SplitTensors, TrainConfig, median_dtw, train_compressor

    def tensors(split):
        return SplitTensors(split[feature][:, None], split["windows"], split["episodes"], split["steps"])

    train_split, val_split = tensors(train), tensors(val)
    width = train[feature].shape[1]
    tau_a = median_dtw(train["windows"], sample=128, seed=seed)
    common = {"seed": seed, "tau_a": tau_a, "min_timestep_gap": HORIZON, "device": device}
    sweep = {}
    for tau_z in (0.05, 0.1, 0.2, 0.5):
        config = TrainConfig(tau_z=tau_z, max_epochs=5, early_stopping_patience=5, **common)
        sweep[tau_z] = train_compressor(LastKVCompressor(layer_dim=width), "last_kv", train_split, val_split, config)["best_val_mean_dtw"]
    tau_z = min(sweep, key=sweep.get)
    model = LastKVCompressor(layer_dim=width)
    result = train_compressor(model, "last_kv", train_split, val_split, TrainConfig(tau_z=tau_z, **common))
    return model.cpu().eval(), {"tau_a": tau_a, "tau_z": tau_z, "sweep": sweep, "best_epoch": result["best_epoch"]}


def _keys(models: dict, split: dict) -> dict:
    import torch

    keys = {"raw_prefix": split["prefix"], "raw_kv": split["last_kv"]}
    with torch.no_grad():
        keys["ours"] = models["ours"](split["prefix"])
        keys["xing_kv"] = models["xing_kv"](split["last_kv"])
        keys["xing_prefix"] = models["xing_prefix"](split["prefix"])
    return keys


def _offline(models: dict, memory: dict, queries: dict, seed: int) -> dict:
    import torch

    from robot_memory.compressor import dtw_distances, retrieve
    from robot_memory.dtw import dtw_between

    def score(index):
        return {
            "dtw_16_normalized": float(torch.stack([dtw_between(queries["windows"][i : i + 1], memory["windows"][j : j + 1])[0, 0] for i, j in enumerate(index.tolist())]).mean()),
            "dtw_50_raw": float(torch.stack([dtw_distances(queries["chunks"][i : i + 1], memory["chunks"][j : j + 1])[0, 0] for i, j in enumerate(index.tolist())]).mean()),
        }

    memory_keys, query_keys = _keys(models, memory), _keys(models, queries)
    report = {name: score(retrieve(query_keys[name], memory_keys[name])) for name in memory_keys}
    generator = torch.Generator().manual_seed(seed)
    report["random"] = score(torch.randint(len(memory["steps"]), (len(queries["steps"]),), generator=generator))
    return report


def _train(args, output: Path) -> int:
    import torch
    from lerobot.envs import close_envs
    from run_oracle_steering import _load_runtime

    runtime = _load_runtime(TASK, args.policy, args.device)
    normalizer = runtime["normalizer"]
    close_envs(runtime["envs"])
    root = args.data or (data_dir() / "compressor_compare")
    splits = {name: _load_split(root, name, normalizer) for name in SPLITS}
    models, details = {}, {}
    models["ours"] = _train_ours(splits["train"], args.device, args.seed)
    models["xing_kv"], details["xing_kv"] = _train_xing(splits["train"], splits["val"], "last_kv", args.device, args.seed)
    models["xing_prefix"], details["xing_prefix"] = _train_xing(splits["train"], splits["val"], "prefix", args.device, args.seed)
    for name, model in models.items():
        torch.save(model, output / f"{name}.pt")
    report = {
        "rows": {name: len(split["steps"]) for name, split in splits.items()},
        "recipes": details,
        "offline": _offline(models, splits["memory"], splits["retrieval_test"], args.seed),
    }
    (output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


def _run_worker(args, output: Path) -> int:
    import numpy as np
    import torch
    from lerobot.envs import close_envs
    from run_oracle_steering import _load_runtime, _pad_normalized, _rollout_seed

    from robot_memory.expert_demo import record_expert_demo
    from robot_memory.flow_steering import OracleActionSteerer
    from robot_memory.retrieval_steering import ActionMemory, RetrievalSteerer

    path = output / f"shard_{args.shard}.jsonl"
    done = {(r["condition"], r["seed"]) for r in _load_records(path)}
    seeds = [s for s in range(args.seed_start, args.seed_start + args.scenes) if (s - args.seed_start) % args.workers == args.shard]
    # Closing the demo's environment disturbs the shared render context, so every
    # demo is recorded before the rollout environment exists.
    demos = {seed: record_expert_demo(task=TASK, seed=seed) for seed in seeds if ("oracle", seed) not in done}
    runtime = _load_runtime(TASK, args.policy, args.device)
    policy = runtime["policy"]
    policy.config.n_action_steps = args.n_action_steps
    memory = _load_split(args.data or (data_dir() / "compressor_compare"), "memory", runtime["normalizer"])
    bank_scenes = {tuple(np.round(scene, 6).tolist()) for scene in memory["scenes"]}
    for seed, demo in demos.items():
        scene = np.concatenate([demo["scene"]["obj_init_pos"], demo["scene"]["_target_pos"]])
        if tuple(np.round(scene, 6).tolist()) in bank_scenes:
            raise SystemExit(f"Test scene {seed} is also in the memory bank")
    models = {name: torch.load(args.models / f"{name}.pt", weights_only=False) for name in ("ours", "xing_kv", "xing_prefix")}
    keys = _keys(models, memory)
    tasks = [TASK] * len(memory["steps"])
    banks = {name: ActionMemory(key, memory["chunks"], tasks, memory["steps"]) for name, key in keys.items()}
    max_dim = policy.config.max_action_dim

    def selector(condition, seed):
        def finish(bank, index, similarity):
            prior = _pad_normalized(bank.chunks[index], runtime["normalizer"], max_dim)
            return prior, {"index": index, "similarity": similarity, "memory_step": bank.steps[index]}

        if condition == "random":
            generator = torch.Generator().manual_seed(seed)
            bank = banks["raw_prefix"]
            return lambda query: finish(bank, bank.random_from_task(TASK, generator), None)
        bank = banks[condition]
        model = models.get(condition)

        def select(query):
            with torch.no_grad():
                key = query if model is None else model(query[None].cpu())[0]
            return finish(bank, *bank.nearest(key))

        return select

    try:
        for seed in seeds:
            for condition in args.conditions:
                if (condition, seed) in done:
                    continue
                steerer = None
                if condition == "oracle":
                    prior = _pad_normalized(demos[seed]["actions"], runtime["normalizer"], max_dim)
                    steerer = OracleActionSteerer(policy, prior, beta=args.beta, schedule=args.schedule)
                elif condition != "unsteered":
                    steerer = RetrievalSteerer(policy, selector(condition, seed), beta=args.beta, schedule=args.schedule, query=QUERY[condition])
                if steerer is not None:
                    steerer.install()
                start = time.perf_counter()
                try:
                    episode = _rollout_seed(runtime, seed, None, torch_seed=seed)
                finally:
                    if steerer is not None:
                        steerer.uninstall()
                record = {
                    "condition": condition,
                    "seed": seed,
                    "n_action_steps": args.n_action_steps,
                    "success": episode["success"],
                    "n_steps": episode["n_steps"],
                    "max_reward": episode["max_reward"],
                    "expert_success": None if condition != "oracle" else demos[seed]["success"],
                    "plans": getattr(steerer, "plans", []),
                    "wall_s": time.perf_counter() - start,
                }
                with path.open("a") as handle:
                    handle.write(json.dumps(record) + "\n")
                print(f"{condition} {seed} success={record['success']} steps={record['n_steps']}", flush=True)
    finally:
        close_envs(runtime["envs"])
    return 0


def _load_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _summarize(records: list[dict]) -> dict:
    failed = sorted({r["seed"] for r in records if r["condition"] == "oracle" and not r["expert_success"]})
    records = [r for r in records if r["seed"] not in failed]

    def outcomes(condition):
        return {r["seed"]: r["success"] for r in records if r["condition"] == condition}

    conditions = {}
    for condition in CONDITIONS:
        members = [r for r in records if r["condition"] == condition]
        if not members:
            continue
        successes = sum(r["success"] for r in members)
        similar = [p["similarity"] for r in members for p in r["plans"] if p.get("similarity") is not None]
        conditions[condition] = {
            "successes": successes,
            "episodes": len(members),
            "ci95": list(wilson_interval(successes, len(members))),
            "mean_steps": sum(r["n_steps"] for r in members) / len(members),
            "mean_similarity": sum(similar) / len(similar) if similar else None,
        }
    return {
        "dropped_failed_expert_scenes": failed,
        "conditions": conditions,
        "paired": {
            f"{a}_vs_{b}": paired_comparison(outcomes(b), outcomes(a))
            for a, b in COMPARISONS
            if a in conditions and b in conditions
        },
    }


def main() -> int:
    global TASK
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train", "run"])
    parser.add_argument("--task", default=TASK)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--models", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seed-start", type=int, default=TEST_START)
    parser.add_argument("--scenes", type=int, default=TEST_SCENES)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--schedule", default="square")
    parser.add_argument("--n-action-steps", type=int, default=50)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--omp-threads", type=int, default=2)
    parser.add_argument("--render-threads", type=int, default=4)
    parser.add_argument("--policy", default="lerobot/smolvla_metaworld")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--shard", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    apply_default_env()
    TASK = args.task

    output = args.output or (results_dir() / "compressor_compare")
    output.mkdir(parents=True, exist_ok=True)
    args.models = args.models or output
    if args.stage == "train":
        return _train(args, output)
    if args.shard is not None:
        return _run_worker(args, output)

    environment = {**os.environ, "OMP_NUM_THREADS": str(args.omp_threads), "LP_NUM_THREADS": str(args.render_threads)}
    forwarded = [
        "--task", args.task, "--output", str(output), "--models", str(args.models), "--seed-start", str(args.seed_start),
        "--scenes", str(args.scenes), "--beta", str(args.beta), "--schedule", args.schedule,
        "--n-action-steps", str(args.n_action_steps), "--conditions", *args.conditions,
        "--workers", str(args.workers), "--policy", args.policy, "--device", args.device,
        *(["--data", str(args.data)] if args.data else []),
    ]  # fmt: skip
    logs = output / "logs"
    logs.mkdir(exist_ok=True)
    processes = []
    for shard in range(args.workers):
        with (logs / f"shard_{shard}.log").open("a") as log:
            processes.append(
                subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), "run", "--shard", str(shard), *forwarded],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=environment,
                )
            )
    codes = [process.wait() for process in processes]
    records = [record for shard in range(args.workers) for record in _load_records(output / f"shard_{shard}.jsonl")]
    summary = _summarize(records)
    summary["settings"] = {key: str(value) for key, value in vars(args).items()}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if any(codes):
        print(f"Worker exit codes: {codes}. Rerun the same command to resume.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
