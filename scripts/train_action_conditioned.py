#!/usr/bin/env python3
"""Train the action-conditioned retrieval key and embed the shared bank.

The scene input is the stored 960-D VLM prefix. The action input is the
cached first-step prediction, recovered as expert minus residual. The
contrastive target is the expert chunk, not the prediction. Cross-task pairs
stay in the loss. Same-episode pairs are removed.

Ten episodes per task are held out of the gradient steps. The checkpoint is
the epoch with the lowest cross-task retrieval DTW on those episodes.
Online-eval episodes are not in this bank and are not used.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.action_conditioned import (  # noqa: E402
    MODES,
    ActionConditionedCompressor,
    cross_task_contrastive_loss,
    direction_distance,
    normalized_dtw_matrix,
    predicted_action_prefix,
)
from robot_memory.dtw import paired_dtw  # noqa: E402
from robot_memory.heldout import DIAGNOSTIC_TASKS  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.memory_bank import load_bank  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from robot_memory.train_loop import make_hierarchical_task_batches, set_seed  # noqa: E402

ACTION_STEPS = 16
HELD_OUT_PER_TASK = 10
VAL_WINDOWS_PER_TASK = 16


def _output_root() -> Path:
    return results_dir() / "cross_task_residual" / "action_conditioned"


def _assemble(device: str) -> dict:
    cache_path = _output_root() / "rows.pt"
    if cache_path.exists():
        print(f"reuse {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)
    bank_path = results_dir() / "general_task_benchmark" / "banks" / "shared_m50.npz"
    residual_path = results_dir() / "cross_task_residual" / "residual_bank" / "first_step_n1.npz"
    bank = load_bank(bank_path)
    delta = np.load(residual_path)["delta"].astype(np.float32)
    expert = bank["action_chunk"][:, :, :4].numpy().astype(np.float32)
    if delta.shape != expert.shape:
        raise SystemExit(f"residual shape {delta.shape} != expert commands {expert.shape}")
    if not np.isfinite(delta).all():
        raise SystemExit("residual bank has non-finite values")
    count = expert.shape[0]
    scene = np.empty((count, 960), dtype=np.float32)
    grouped: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for index, (task, episode, timestep) in enumerate(
        zip(bank["task_id"], bank["episode_id"], bank["timestep"].tolist(), strict=True)
    ):
        grouped.setdefault((str(task), str(episode)), []).append((index, int(timestep)))
    for task in DIAGNOSTIC_TASKS:
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        online = set(manifest["roles"]["online_eval"])
        bank_episodes = {episode for key_task, episode in grouped if key_task == task}
        overlap = online & bank_episodes
        if overlap:
            raise SystemExit(f"{task} online_eval episodes are in the memory bank: {sorted(overlap)[:3]}")
    loaded = 0
    for (task, episode_id), rows in grouped.items():
        path = dataset_dir_for(task) / "features_last_h" / f"{episode_id}.npz"
        if not path.exists():
            raise SystemExit(f"missing prefix features {path}")
        data = np.load(path)
        timesteps = [int(value) for value in data["timestep"].tolist()]
        lookup = {timestep: row for row, timestep in enumerate(timesteps)}
        features = np.asarray(data["u"], dtype=np.float32)
        for index, timestep in rows:
            if timestep not in lookup:
                raise SystemExit(f"{episode_id} has no prefix row at timestep {timestep}")
            vector = features[lookup[timestep]]
            if vector.ndim == 2:
                vector = vector[-1]
            if vector.shape != (960,):
                raise SystemExit(f"{episode_id} prefix shape {vector.shape}, expected (960,)")
            scene[index] = vector
        loaded += 1
        if loaded % 100 == 0:
            print(f"loaded prefixes {loaded}/{len(grouped)}", flush=True)
    predicted = predicted_action_prefix(torch.from_numpy(expert), torch.from_numpy(delta), ACTION_STEPS)
    payload = {
        "scene": torch.from_numpy(scene),
        "predicted": predicted.contiguous(),
        "expert": torch.from_numpy(expert[:, :ACTION_STEPS]).contiguous(),
        "episode_id": [str(value) for value in bank["episode_id"]],
        "task_id": [str(value) for value in bank["task_id"]],
        "timestep": [int(value) for value in bank["timestep"].tolist()],
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    print(f"wrote {cache_path} rows={count}", flush=True)
    return payload


def _split(rows: dict) -> tuple[list[int], list[int], list[int]]:
    by_task: dict[str, list[str]] = {}
    for task, episode in zip(rows["task_id"], rows["episode_id"], strict=True):
        by_task.setdefault(task, [])
        if episode not in by_task[task]:
            by_task[task].append(episode)
    generator = np.random.default_rng(0)
    held_out: set[str] = set()
    for task, episodes in sorted(by_task.items()):
        ordered = sorted(episodes)
        count = min(HELD_OUT_PER_TASK, max(1, len(ordered) // 5))
        chosen = generator.choice(len(ordered), size=count, replace=False)
        held_out.update(ordered[int(index)] for index in chosen)
    train = [index for index, episode in enumerate(rows["episode_id"]) if episode not in held_out]
    val_all = [index for index, episode in enumerate(rows["episode_id"]) if episode in held_out]
    per_task: dict[str, list[int]] = {}
    for index in val_all:
        per_task.setdefault(rows["task_id"][index], []).append(index)
    queries: list[int] = []
    query_rng = np.random.default_rng(1)
    for task, indices in sorted(per_task.items()):
        take = min(VAL_WINDOWS_PER_TASK, len(indices))
        picked = query_rng.choice(len(indices), size=take, replace=False)
        queries.extend(indices[int(item)] for item in picked)
    return train, queries, sorted(held_out)


def _normalizer(expert: torch.Tensor, train: list[int], device: str) -> dict[str, float]:
    generator = np.random.default_rng(2)
    take = min(256, len(train))
    chosen = [train[int(index)] for index in generator.choice(len(train), size=take, replace=False)]
    actions = expert[chosen].to(device)
    dtw = normalized_dtw_matrix(actions)
    direction = direction_distance(actions)
    eye = torch.eye(actions.shape[0], dtype=torch.bool, device=device)
    return {
        "dtw": float(dtw[~eye].mean().clamp_min(1e-6).item()),
        "direction": float(direction[~eye].mean().clamp_min(1e-6).item()),
    }


@torch.no_grad()
def _embed(module, rows: dict, indices: list[int], device: str) -> torch.Tensor:
    module.eval()
    outputs = []
    for start in range(0, len(indices), 1024):
        chunk = indices[start : start + 1024]
        selector = torch.tensor(chunk, dtype=torch.long)
        scene = rows["scene"][selector].to(device)
        actions = rows["predicted"][selector].to(device)
        if module.mode == "scene":
            embedding = module(scene=scene)
        elif module.mode == "action":
            embedding = module(actions=actions)
        else:
            embedding = module(scene=scene, actions=actions)
        outputs.append(embedding.detach().cpu())
    return torch.cat(outputs, dim=0)


def _retrieval_dtw(module, rows: dict, train: list[int], queries: list[int], device: str) -> float:
    train_z = _embed(module, rows, train, device)
    query_z = _embed(module, rows, queries, device)
    scores = query_z @ train_z.transpose(0, 1)
    train_tasks = [rows["task_id"][index] for index in train]
    chosen = []
    for row, task in enumerate(rows["task_id"][index] for index in queries):
        allowed = [column for column, other in enumerate(train_tasks) if other != task]
        if not allowed:
            raise RuntimeError(f"no cross-task reference for {task}")
        local = scores[row, allowed].argmax().item()
        chosen.append(train[allowed[int(local)]])
    left = rows["expert"][queries]
    right = rows["expert"][chosen]
    return float(paired_dtw(left, right).mean().item())


def _train_mode(mode: str, rows: dict, train: list[int], queries: list[int], stats: dict, device: str, epochs: int, patience: int) -> Path:
    root = _output_root() / mode
    root.mkdir(parents=True, exist_ok=True)
    checkpoint_path = root / "checkpoint.pt"
    if checkpoint_path.exists():
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if payload.get("complete") and payload.get("mode") == mode:
            if not (root / "bank.npz").exists():
                _write_bank(mode, payload["state_dict"], rows, device)
            print(f"reuse {checkpoint_path} val_dtw={payload.get('val_dtw')}", flush=True)
            return checkpoint_path
    temperatures = json.loads(
        (results_dir() / "general_task_benchmark" / "compressor" / "temperatures.json").read_text()
    )
    tau_a = float(temperatures["tau_a"])
    tau_z = float(temperatures["tau_z"])
    set_seed(0)
    module = ActionConditionedCompressor(mode=mode, action_steps=ACTION_STEPS).to(device)
    optimizer = torch.optim.AdamW(module.parameters(), lr=1e-3, weight_decay=1e-4)
    train_episodes = [rows["episode_id"][index] for index in train]
    train_timesteps = [rows["timestep"][index] for index in train]
    train_tasks = [rows["task_id"][index] for index in train]
    best = float("inf")
    best_state = None
    best_epoch = 0
    waits = 0
    history = []
    windows_per_task = 16
    for epoch in range(epochs):
        started = time.perf_counter()
        try:
            batches = make_hierarchical_task_batches(
                train_episodes,
                train_timesteps,
                train_tasks,
                np.random.default_rng(1000 + epoch),
                16,
                tasks_per_batch=4,
                windows_per_task=windows_per_task,
                rotation=epoch,
            )
        except ValueError:
            windows_per_task = 8
            batches = make_hierarchical_task_batches(
                train_episodes,
                train_timesteps,
                train_tasks,
                np.random.default_rng(1000 + epoch),
                16,
                tasks_per_batch=4,
                windows_per_task=windows_per_task,
                rotation=epoch,
            )
        module.train()
        losses = []
        for batch in batches:
            selector = torch.tensor([train[index] for index in batch], dtype=torch.long)
            scene = rows["scene"][selector].to(device)
            actions = rows["predicted"][selector].to(device)
            expert = rows["expert"][selector].to(device)
            episodes = [rows["episode_id"][int(index)] for index in selector.tolist()]
            if mode == "scene":
                embedding = module(scene=scene)
            elif mode == "action":
                embedding = module(actions=actions)
            else:
                embedding = module(scene=scene, actions=actions)
            loss, _distances, _used = cross_task_contrastive_loss(
                embedding,
                expert,
                tau_z=tau_z,
                tau_a=tau_a,
                episode_ids=episodes,
                kind="direction",
                normalizer=stats,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        val_dtw = _retrieval_dtw(module, rows, train, queries, device)
        row = {
            "epoch": epoch,
            "loss": float(np.mean(losses)),
            "val_dtw": val_dtw,
            "windows_per_task": windows_per_task,
            "seconds": time.perf_counter() - started,
        }
        history.append(row)
        print(
            f"{mode} epoch {epoch} loss {row['loss']:.4f} val_dtw {val_dtw:.4f} "
            f"batches {len(batches)} {row['seconds']:.1f}s",
            flush=True,
        )
        if val_dtw < best - 1e-4:
            best = val_dtw
            best_epoch = epoch
            waits = 0
            best_state = {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}
            torch.save(_payload(mode, best_state, best, best_epoch, stats, tau_a, tau_z, history, complete=False), checkpoint_path)
        else:
            waits += 1
            if waits >= patience:
                print(f"{mode} early stop at epoch {epoch}", flush=True)
                break
    if best_state is None:
        raise SystemExit(f"{mode} produced no checkpoint")
    torch.save(_payload(mode, best_state, best, best_epoch, stats, tau_a, tau_z, history, complete=True), checkpoint_path)
    _write_bank(mode, best_state, rows, device)
    print(f"wrote {checkpoint_path} val_dtw={best:.4f}", flush=True)
    return checkpoint_path


def _payload(mode, state, val_dtw, epoch, stats, tau_a, tau_z, history, complete: bool) -> dict:
    return {
        "mode": mode,
        "state_dict": state,
        "scene_dim": 960,
        "action_steps": ACTION_STEPS,
        "action_dim": 4,
        "embed_dim": 64,
        "val_dtw": float(val_dtw),
        "epoch": int(epoch),
        "normalizer": stats,
        "tau_a": tau_a,
        "tau_z": tau_z,
        "distance_kind": "direction",
        "held_out_episodes_per_task": HELD_OUT_PER_TASK,
        "history": history,
        "complete": complete,
    }


def _write_bank(mode: str, state: dict, rows: dict, device: str) -> None:
    reference = load_bank(results_dir() / "general_task_benchmark" / "banks" / "shared_m50.npz")
    module = ActionConditionedCompressor(mode=mode, action_steps=ACTION_STEPS).to(device)
    module.load_state_dict(state)
    indices = list(range(len(rows["episode_id"])))
    embedding = _embed(module, rows, indices, device)
    if embedding.shape[0] != len(reference["episode_id"]):
        raise SystemExit("fused bank row count does not match the shared bank")
    out = _output_root() / mode / "bank.npz"
    np.savez_compressed(
        out,
        z=embedding.numpy().astype(np.float16),
        action_chunk=reference["action_chunk"].numpy().astype(np.float32),
        timestep=np.asarray(reference["timestep"], dtype=np.int32),
        episode_id=np.asarray(reference["episode_id"]),
        task_id=np.asarray(reference["task_id"]),
    )
    meta = {
        "name": f"action_conditioned_{mode}",
        "mode": mode,
        "n_entries": int(embedding.shape[0]),
        "action_steps": ACTION_STEPS,
        "distance_kind": "direction",
        "reference_bank": "general_task_benchmark/banks/shared_m50.npz",
        "includes_checkpoint_heldout_episodes": True,
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {out}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--modes", nargs="+", default=list(MODES))
    parser.add_argument("--max-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=6)
    args = parser.parse_args()
    apply_default_env()
    for mode in args.modes:
        if mode not in MODES:
            raise SystemExit(f"unknown mode {mode}")
    rows = _assemble(args.device)
    rows.pop("action_chunk", None)
    train, queries, held_out = _split(rows)
    split_path = _output_root() / "split.json"
    split_path.write_text(
        json.dumps(
            {
                "train_rows": len(train),
                "query_rows": len(queries),
                "held_out_episodes": len(held_out),
                "held_out_per_task": HELD_OUT_PER_TASK,
                "seed": 0,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        f"train rows {len(train)} retrieval queries {len(queries)} held-out episodes {len(held_out)}",
        flush=True,
    )
    stats = _normalizer(rows["expert"], train, args.device)
    print(f"distance normalizer {stats}", flush=True)
    for mode in args.modes:
        _train_mode(mode, rows, train, queries, stats, args.device, args.max_epochs, args.patience)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
