#!/usr/bin/env python3
"""Finetune the published EMA compressor on peg-insert memory and score larger peg banks.

Gradients use the first 50 ``memory_pool`` episodes of ``peg-insert-side-v3``.
Those episodes are also allowed in the retrieval bank: a deployed memory can
be the same demonstrations the compressor was adapted on. Checkpoint selection
uses ``compressor_val``, which stays out of the bank and out of ``online_eval``.

Evaluation is peg-only top-1 steering at 50, 100, 200, and 300 memory episodes.
The banks are nested prefixes of the published 300-episode peg bank, re-embedded
with the finetuned weights. Action chunks and window times stay the published ones.
The schedule matches the current EMA table: flow weight 1 and
``p = clip(r / beta, 0.05, 4)`` with ``r`` the published base rate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.features import load_windows  # noqa: E402
from robot_memory.general_benchmark import append_unique_jsonl, deterministic_memory_ids, read_jsonl  # noqa: E402
from robot_memory.manifest import file_sha256, load_manifest  # noqa: E402
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.reporting import wilson_interval  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from robot_memory.train_loop import SplitTensors  # noqa: E402
from eval_ema_conditions import _online_ids, _published_rates, _schedule_for, load_bank  # noqa: E402
from eval_kv_steering import _bank_retriever, _load_encoder, _rollout  # noqa: E402
from eval_low_success_memory import _action_stats, _mean  # noqa: E402
from eval_schedule_grid import _complete  # noqa: E402
from eval_shared_memory import _same_task_fraction  # noqa: E402

TASK = "peg-insert-side-v3"
SIZES = (50, 100, 200, 300)
FINETUNE_EPISODES = 50
LEARNING_RATE = 1e-4
CHECKPOINT_NAME = "peg_insert_ema_ft"


def output_dir(benchmark: Path) -> Path:
    return benchmark / "peg_ema_finetune"


def checkpoint_path(root: Path) -> Path:
    return root / "checkpoints" / f"{CHECKPOINT_NAME}.pt"


def _subset(split: SplitTensors, episode_ids: list[str]) -> SplitTensors:
    wanted = set(episode_ids)
    indexes = [index for index, episode_id in enumerate(split.episode_ids) if episode_id in wanted]
    found = {split.episode_ids[index] for index in indexes}
    missing = [episode_id for episode_id in episode_ids if episode_id not in found]
    if missing:
        raise SystemExit(f"missing feature windows for {missing[:5]}")
    return SplitTensors(
        features=split.features[indexes],
        actions=split.actions[indexes],
        episode_ids=[split.episode_ids[index] for index in indexes],
        timesteps=[split.timesteps[index] for index in indexes],
        tasks=[split.tasks[index] for index in indexes] if split.tasks else None,
    )


def _load_splits(manifest: dict, count: int = FINETUNE_EPISODES) -> tuple[SplitTensors, SplitTensors, list[str]]:
    dataset = dataset_dir_for(TASK)
    finetune_ids = deterministic_memory_ids(manifest, count)
    blocked = set(manifest["roles"]["compressor_val"]) | set(manifest["roles"]["online_eval"])
    overlap = [episode_id for episode_id in finetune_ids if episode_id in blocked]
    if overlap:
        raise SystemExit(f"finetune episodes leak into val or online_eval: {overlap[:5]}")
    pool = load_windows(
        dataset,
        manifest,
        "memory_pool",
        allowed=("memory_pool",),
        feature_dirname="features_last_h",
    )
    train = _subset(pool, finetune_ids)
    val = load_windows(
        dataset,
        manifest,
        "compressor_val",
        allowed=("compressor_val",),
        feature_dirname="features_last_h",
    )
    print(
        f"finetune windows {train.features.shape[0]} from {len(set(train.episode_ids))} episodes; "
        f"val windows {val.features.shape[0]} from {len(set(val.episode_ids))} episodes",
        flush=True,
    )
    return train, val, finetune_ids


def _val_dtw(module, encoder: str, val: SplitTensors, ema_mean, device: str) -> float:
    import torch

    from robot_memory.compressors import compressor_input
    from robot_memory.dtw import pairwise_dtw
    from robot_memory.embedding_geometry import EmaEmbeddingCenter
    from robot_memory.train_loop import evaluate_retrieval

    module.eval()
    center = EmaEmbeddingCenter(torch.tensor(ema_mean, dtype=torch.float32))
    with torch.no_grad():
        embeddings = center.center(module(compressor_input(val.features.to(device), encoder)))
        metrics = evaluate_retrieval(
            embeddings,
            val.actions.to(device),
            val.episode_ids,
            pairwise_dtw(val.actions.to(device)),
        )
    return float(metrics["val_mean_dtw"])


def finetune(
    benchmark: Path,
    device: str,
    n_episodes: int = FINETUNE_EPISODES,
    destination: Path | None = None,
) -> Path:
    import torch

    from robot_memory.compressors import build_compressor, mlp_hidden_layers_from_checkpoint
    from robot_memory.train_loop import TrainConfig, train_compressor

    destination = destination or checkpoint_path(output_dir(benchmark))
    root = destination.parent.parent
    if destination.exists():
        print(f"reuse finetuned checkpoint {destination}", flush=True)
        return destination
    source_path = benchmark / "compressor_ema" / "checkpoints" / "general_last_h_ema.pt"
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    if not source.get("ema_centered") or not source.get("ema_mean"):
        raise SystemExit(f"{source_path} is not an EMA-centered checkpoint")
    temperatures = json.loads((benchmark / "compressor_ema" / "temperatures.json").read_text())
    if temperatures.get("tau_z") != 0.2:
        raise SystemExit("published EMA temperatures are not tau_z 0.2")
    manifest = load_manifest(dataset_dir_for(TASK) / "manifest.json")
    train, val, finetune_ids = _load_splits(manifest, n_episodes)
    module = build_compressor(
        source["encoder"],
        n_layers=source["n_layers"],
        layer_dim=source["layer_dim"],
        embedding_dim=source["embedding_dim"],
        mlp_hidden_layers=mlp_hidden_layers_from_checkpoint(source),
    )
    module.load_state_dict(source["state_dict"])
    module.to(device)
    initial_dtw = _val_dtw(module, source["encoder"], val, source["ema_mean"], device)
    print(f"published EMA val DTW on peg compressor_val: {initial_dtw:.4f}", flush=True)
    result = train_compressor(
        module,
        source["encoder"],
        train,
        val,
        TrainConfig(
            batch_size=64,
            learning_rate=LEARNING_RATE,
            weight_decay=1e-4,
            max_epochs=50,
            early_stopping_patience=15,
            embedding_dim=int(source["embedding_dim"]),
            seed=42,
            tau_a=float(temperatures["tau_a"]),
            tau_z=float(temperatures["tau_z"]),
            min_timestep_gap=16,
            device=device,
            loss_name="soft",
            ema_centered=True,
            ema_momentum=float(source.get("ema_momentum", 0.99)),
        ),
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "encoder": source["encoder"],
        "state_dict": result["state_dict"],
        "layer_dim": source["layer_dim"],
        "n_layers": source["n_layers"],
        "embedding_dim": source["embedding_dim"],
        "best_epoch": result["best_epoch"],
        "best_val_mean_dtw": result["best_val_mean_dtw"],
        "initial_val_mean_dtw": initial_dtw,
        "tau_a": result["tau_a"],
        "tau_z": result["tau_z"],
        "seed": result["seed"],
        "center_mean": None,
        "ema_centered": True,
        "ema_momentum": result["ema_momentum"],
        "ema_mean": result["ema_mean"],
        "mlp_hidden_layers": int(source.get("mlp_hidden_layers", 1)),
        "objective": "peg_insert_memory_finetune_ema_centered",
        "representation": source.get("representation", "vlm_prefix_output"),
        "init_checkpoint": str(source_path),
        "init_checkpoint_sha256": file_sha256(source_path),
        "finetune_task": TASK,
        "finetune_role": "memory_pool",
        "finetune_episodes": finetune_ids,
        "finetune_episode_count": len(finetune_ids),
        "selection_role": "compressor_val",
        "learning_rate": LEARNING_RATE,
        "memory_overlap_allowed": True,
        "history": result["history"],
    }
    torch.save(payload, destination)
    meta = {
        key: value
        for key, value in payload.items()
        if key not in {"state_dict", "history"}
    }
    meta["sha256"] = file_sha256(destination)
    destination.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    log_path = root / "train" / f"{destination.stem}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as handle:
        for row in result["history"]:
            handle.write(json.dumps({key: value for key, value in row.items() if key != "ema_mean"}) + "\n")
    print(
        f"finetuned epoch {result['best_epoch']} val DTW {result['best_val_mean_dtw']:.4f} "
        f"(published {initial_dtw:.4f})",
        flush=True,
    )
    return destination


def _reference_bank(benchmark: Path) -> dict:
    path = benchmark / "compressor_ema" / "banks" / "m300" / f"{TASK}.npz"
    if not path.exists():
        raise SystemExit(f"missing published peg bank {path}")
    bank = load_bank(path)
    return bank


def _subset_bank(bank: dict, episode_ids: list[str]) -> dict:
    wanted = set(episode_ids)
    present = set(bank["episode_id"])
    missing = [episode_id for episode_id in episode_ids if episode_id not in present]
    if missing:
        raise SystemExit(f"published peg bank is missing {missing[:5]}")
    indexes = [index for index, episode_id in enumerate(bank["episode_id"]) if episode_id in wanted]
    timestep = bank["timestep"]
    subset = {
        "z": bank["z"][indexes],
        "action_chunk": bank["action_chunk"][indexes],
        "timestep": timestep[indexes],
        "episode_id": [bank["episode_id"][index] for index in indexes],
        "task_id": [TASK] * len(indexes),
    }
    if list(dict.fromkeys(subset["episode_id"])) and set(subset["episode_id"]) != wanted:
        raise SystemExit("peg bank subset dropped or added an episode")
    return subset


def build_banks(
    benchmark: Path,
    device: str,
    weights: Path,
    root: Path | None = None,
    finetune_count: int = FINETUNE_EPISODES,
) -> dict[int, dict]:
    from robot_memory.features import load_episode_arrays
    from robot_memory.memory_bank import reembed_bank, save_bank

    root = root or output_dir(benchmark)
    manifest = load_manifest(dataset_dir_for(TASK) / "manifest.json")
    prefix = deterministic_memory_ids(manifest, max(SIZES))
    reference = _reference_bank(benchmark)
    if set(reference["episode_id"]) != set(prefix):
        raise SystemExit("published peg m300 bank is not the first 300 memory-pool episodes")
    digest = file_sha256(weights)
    module = _load_encoder(root, "last_h", device, checkpoint_path=weights)
    dataset = dataset_dir_for(TASK)
    episodes = {}
    for episode_id in prefix:
        episode = load_episode_arrays(dataset, episode_id, "features_last_h")
        episode["task"] = TASK
        episodes[episode_id] = episode
    banks = {}
    for size in SIZES:
        path = root / "banks" / f"m{size}.npz"
        selected = prefix[:size]
        if path.exists():
            existing = load_bank(path)
            meta = existing.get("metadata") or {}
            if (
                meta.get("checkpoint_sha256") == digest
                and set(existing["episode_id"]) == set(selected)
                and len(existing["episode_id"]) > 0
            ):
                banks[size] = existing
                print(f"reuse m{size}: {len(set(existing['episode_id']))} episodes", flush=True)
                continue
        reference_subset = _subset_bank(reference, selected)
        arrays = reembed_bank(module, "last_h", reference_subset, episodes, device=device)
        arrays["task_id"] = [TASK] * len(arrays["episode_id"])
        save_bank(
            path,
            arrays,
            {
                "task": TASK,
                "episodes": size,
                "encoder": "last_h",
                "ema_centered": True,
                "checkpoint_sha256": digest,
                "nested_prefix": True,
                "finetune_episode_count": finetune_count,
                "bank_is_subset_of_finetune": size <= finetune_count,
            },
            manifest,
        )
        banks[size] = load_bank(path)
        print(f"embedded m{size}: {size} episodes, {len(arrays['episode_id'])} windows", flush=True)
    return banks


def _evaluate_size(size: int, bank: dict, root: Path, runtime, module, task_row: dict) -> list[dict]:
    from robot_memory.retrieved_steering import RetrievedActionSteerer

    manifest, online_ids, version = _online_ids(TASK)
    log_path = root / "rollouts" / f"m{size}" / f"{TASK}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    finished = _complete(log_path, online_ids)
    if finished is not None:
        return finished
    rate = float(task_row["base_success_rate"])
    schedule, exponent, schedule_from_cosine = _schedule_for(rate, "default")
    action_mean, action_std = _action_stats(dataset_dir_for(TASK))
    done = {str(row["episode_id"]) for row in (read_jsonl(log_path) if log_path.exists() else [])}
    for episode_id in online_ids:
        if episode_id in done:
            continue
        record = manifest["episodes"][episode_id]
        seed = int(record["seed"])
        retriever = _bank_retriever(
            bank,
            retrieval_k=1,
            retrieval_mode="top1",
            retrieval_temperature=1.0,
            allowed_tasks=[TASK],
            center=False,
            center_mean=getattr(module, "center_mean", None),
        )
        steerer = RetrievedActionSteerer(
            runtime["policy"],
            module,
            "last_h",
            retriever,
            beta=1.0,
            schedule=schedule,
            transform=None,
            action_mean=action_mean,
            action_std=action_std,
            representation=getattr(module, "feature_representation", "vlm_prefix_output"),
            schedule_from_cosine=schedule_from_cosine,
        )
        if steerer.beta != 1.0 or steerer.schedule_from_cosine is None:
            raise SystemExit(f"m{size} did not keep cosine-dependent steering at beta 1")
        steerer.install()
        try:
            episode = _rollout(
                runtime,
                seed,
                seed,
                None,
                expected_fingerprint=str(record["config_fingerprint"]),
                fingerprint_version=version,
                task=TASK,
            )
        finally:
            steerer.uninstall()
        cosines = []
        exponents = []
        for row in steerer.retrieval_log:
            if "retrieval_cosine" in row:
                cosines.append(float(row["retrieval_cosine"]))
            elif row.get("scores"):
                cosines.append(float(row["scores"][0]))
            exponents.append(float(row.get("gamma_exponent", exponent)))
        if not cosines:
            raise SystemExit(f"m{size} {episode_id} recorded no cosine")
        episode.update(
            {
                "episode_id": episode_id,
                "noise_seed": seed,
                "config_fingerprint": str(record["config_fingerprint"]),
                "base_success_rate": rate,
                "condition": f"m{size}",
                "memory_episodes": size,
                "nominal_exponent": exponent,
                "mean_cosine": _mean(cosines),
                "mean_exponent": _mean(exponents),
                "fraction_same_task": _same_task_fraction(steerer.retrieval_log, TASK),
                "n_steered_chunks": steerer.n_chunks,
            }
        )
        if episode["fraction_same_task"] != 1.0:
            raise SystemExit(f"m{size} {episode_id} retrieved a non-peg chunk")
        append_unique_jsonl(log_path, episode, "episode_id")
        print(
            f"m{size} {episode_id}: success={episode['success']} cosine={episode['mean_cosine']:.3f}",
            flush=True,
        )
    finished = _complete(log_path, online_ids)
    if finished is None:
        raise SystemExit(f"{log_path} is still incomplete")
    return finished


def _write_report(root: Path, task_row: dict, episodes_by_size: dict[int, list[dict]], weights: Path) -> None:
    import torch

    checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    rows = []
    for size in SIZES:
        if size not in episodes_by_size:
            continue
        episodes = episodes_by_size[size]
        successes = sum(bool(row["success"]) for row in episodes)
        low, high = wilson_interval(successes, len(episodes))
        rows.append(
            {
                "memory_episodes": size,
                "n_success": successes,
                "n_episodes": len(episodes),
                "success_rate": successes / len(episodes),
                "wilson_low": low,
                "wilson_high": high,
                "mean_exponent": _mean([float(row["mean_exponent"]) for row in episodes]),
                "mean_cosine": _mean([float(row["mean_cosine"]) for row in episodes]),
                "fraction_same_task": _mean([float(row["fraction_same_task"]) for row in episodes]),
            }
        )
    payload = {
        "task": TASK,
        "base_successes": int(task_row["base_successes"]),
        "base_episodes": int(task_row["base_episodes"]),
        "finetune_episodes": FINETUNE_EPISODES,
        "finetune_role": "memory_pool",
        "selection_role": "compressor_val",
        "learning_rate": LEARNING_RATE,
        "best_epoch": checkpoint.get("best_epoch"),
        "best_val_mean_dtw": checkpoint.get("best_val_mean_dtw"),
        "initial_val_mean_dtw": checkpoint.get("initial_val_mean_dtw"),
        "tau_a": checkpoint.get("tau_a"),
        "tau_z": checkpoint.get("tau_z"),
        "schedule": "clip(base_success_rate / retrieval_cosine, 0.05, 4)",
        "rows": rows,
    }
    (root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    lines = [
        "# Peg-insert finetune of the EMA compressor",
        "",
        "The published 50-task EMA compressor is finetuned on the first 50 `memory_pool` episodes of `peg-insert-side-v3`.",
        "Those episodes remain in every retrieval bank. `compressor_val` selects the checkpoint and is not stored.",
        "`online_eval` is the same 100 episodes as the published peg runs.",
        "Banks are nested peg-only prefixes of the published 300-episode bank: 50, then 100, 200, and 300.",
        "Action chunks and window times are unchanged. Retrieval is top-1, flow weight 1, and `p = clip(r / beta, 0.05, 4)` with `r = 0.37`.",
        f"Learning rate is {LEARNING_RATE:g}. Temperatures stay the published EMA values.",
        "",
        f"Published peg `compressor_val` DTW before finetune: {checkpoint.get('initial_val_mean_dtw'):.4f}.",
        f"Best finetune epoch {checkpoint.get('best_epoch')} val DTW: {checkpoint.get('best_val_mean_dtw'):.4f}.",
        "",
        "| Peg memory episodes | Success | Mean exponent | Mean cosine |",
        "|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['memory_episodes']} | {row['n_success']}/100 | {row['mean_exponent']:.3f} | {row['mean_cosine']:.3f} |"
        )
    lines.extend(
        [
            "",
            f"Base on these episodes: {task_row['base_successes']}/100.",
            "The unfinetuned EMA compressor, under this same schedule, scores 34/100 when restricted to the 50-episode peg bank and 48/100 on the pooled 300-episode bank, where every retrieved chunk was already peg.",
            "The earlier 3-task compressor on a peg-only bank at `t^0.5` scored 39, 50, 55, and 62 at 50, 100, 200, and 300 episodes. That schedule holds the chunk longer than the exponent used here.",
            "",
        ]
    )
    path = reports_dir() / "general_task_benchmark" / "peg_ema_finetune.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    print(path, flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--policy", default="lerobot/smolvla_metaworld")
    args = parser.parse_args()
    apply_default_env()
    from robot_memory.policy_runtime import load_runtime

    benchmark = results_dir() / "general_task_benchmark"
    root = output_dir(benchmark)
    root.mkdir(parents=True, exist_ok=True)
    weights = finetune(benchmark, args.device)
    banks = build_banks(benchmark, args.device, weights)
    rates = _published_rates(benchmark)
    task_row = rates[TASK]
    module = _load_encoder(root, "last_h", args.device, checkpoint_path=weights)
    if getattr(module, "center_mean", None) is None:
        raise SystemExit("finetuned checkpoint did not load an EMA mean")
    runtime = load_runtime(TASK, args.policy, args.device)
    episodes_by_size = {}
    try:
        for size in SIZES:
            episodes = _evaluate_size(size, banks[size], root, runtime, module, task_row)
            successes = sum(bool(row["success"]) for row in episodes)
            episodes_by_size[size] = episodes
            print(f"m{size}: {successes}/100", flush=True)
            _write_report(root, task_row, episodes_by_size, weights)
    finally:
        from lerobot.envs import close_envs

        close_envs(runtime["envs"])
    _write_report(root, task_row, episodes_by_size, weights)
    print("PEG_EMA_FINETUNE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
