#!/usr/bin/env python3
"""Train a trajectory-level correction head on a frozen Last-H compressor.

Pairs are retrieval-conditioned: each compressor_train window retrieves the
nearest same-task memory from a different episode, preferring a similar
progress and gripper state. The target is the demonstrated end-effector
displacement in agent_pos.npy, not a per-step action offset. The query future
is a training target only.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from robot_memory.paths import apply_default_env

ROOT = Path(__file__).resolve().parents[1]
DATASETS = (
    ROOT / "data" / "kv_push_wall",
    ROOT / "data" / "tasks" / "peg-insert-side-v3",
    ROOT / "data" / "tasks" / "bin-picking-v3",
)
CHUNK = 50
MIN_LENGTH = 8
PROGRESS_TOLERANCE = 0.15
GRIPPER_SPLIT = 0.6


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compressor", type=Path, required=True)
    parser.add_argument("--mode", choices=("rigid", "translation", "rotation"), required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    apply_default_env()
    train(args)
    return 0


def train(args) -> None:
    from robot_memory.compressors import build_compressor, mlp_hidden_layers_from_checkpoint
    from robot_memory.features import load_windows
    from robot_memory.kv_cache import freeze_module
    from robot_memory.manifest import file_sha256, load_manifest
    from robot_memory.memory_bank import embed_rows
    from robot_memory.trajectory_correction import (
        ENV_ACTION_SCALE,
        TrajectoryCorrectionNet,
        oracle_alignment,
        smoothstep_weights,
        trajectory_reconstruction_loss,
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    checkpoint = torch.load(args.compressor, map_location="cpu", weights_only=False)
    module = build_compressor(
        checkpoint["encoder"],
        n_layers=checkpoint["n_layers"],
        layer_dim=checkpoint["layer_dim"],
        embedding_dim=checkpoint["embedding_dim"],
        mlp_hidden_layers=mlp_hidden_layers_from_checkpoint(checkpoint),
    )
    module.load_state_dict(checkpoint["state_dict"])
    freeze_module(module)
    module.to(args.device)
    center = checkpoint.get("ema_mean")
    center_mean = None if center is None else torch.tensor(center, dtype=torch.float32)
    frozen_weights = {name: value.detach().cpu().clone() for name, value in module.named_parameters()}
    frozen_center = None if center_mean is None else center_mean.clone()

    manifests = [load_manifest(path / "manifest.json") for path in DATASETS]
    train_parts = [
        load_windows(path, manifest, "compressor_train", allowed=("compressor_train",), feature_dirname="features_last_h")
        for path, manifest in zip(DATASETS, manifests, strict=True)
    ]
    val_parts = [
        load_windows(path, manifest, "compressor_val", allowed=("compressor_val",), feature_dirname="features_last_h")
        for path, manifest in zip(DATASETS, manifests, strict=True)
    ]
    states = _episode_states(DATASETS, manifests)
    norms = {
        str(manifest.get("task")): json.loads((path / "features_last_h" / "index.json").read_text())["action_norm"]
        for path, manifest in zip(DATASETS, manifests, strict=True)
    }
    print("embedding train and val", flush=True)
    train_z = _embed(module, checkpoint["encoder"], train_parts, args.device, center_mean)
    val_z = _embed(module, checkpoint["encoder"], val_parts, args.device, center_mean)
    train_rows = _rows(train_parts, states)
    val_rows = _rows(val_parts, states)
    print(f"retrieving {len(train_rows)} train and {len(val_rows)} val pairs", flush=True)
    train_pairs, train_phase = _pairs(train_rows, train_z, train_rows, train_z, states)
    val_pairs, val_phase = _pairs(val_rows, val_z, train_rows, train_z, states)
    if len(train_pairs) < 2 or len(val_pairs) < 2:
        raise SystemExit(
            "agent_pos trajectories did not yield retrieval pairs. "
            "Refusing to fall back to per-step command-shift labels."
        )
    disp_scale = _displacement_scale(train_pairs)
    head = TrajectoryCorrectionNet(int(checkpoint["embedding_dim"]), mode=args.mode)
    head.action_scale = ENV_ACTION_SCALE
    head.to(args.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    best_score = math.inf
    best_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
    best_epoch = -1
    patience = 0
    history = []
    for epoch in range(args.epochs):
        head.train()
        order = np.random.default_rng(args.seed + epoch).permutation(len(train_pairs))
        losses = []
        for start in range(0, len(order), args.batch_size):
            batch = order[start : start + args.batch_size]
            if len(batch) < 2:
                continue
            loss = _batch_loss(head, train_pairs, batch, disp_scale, args.device, trajectory_reconstruction_loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        score, metrics = _evaluate(head, val_pairs, disp_scale, args.device, trajectory_reconstruction_loss)
        history.append({"epoch": epoch, "loss": float(np.mean(losses)) if losses else None, **metrics})
        print(
            f"epoch {epoch} loss {history[-1]['loss']:.4f} val_traj {metrics['trajectory_error']:.4f} "
            f"final {metrics['final_error_m']:.4f}",
            flush=True,
        )
        if score + 1e-6 < best_score:
            best_score = score
            best_epoch = epoch
            patience = 0
            best_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
        else:
            patience += 1
            if patience >= args.patience:
                break
    head.load_state_dict(best_state)
    head.eval()
    for name, value in module.named_parameters():
        if not torch.equal(frozen_weights[name], value.detach().cpu()):
            raise RuntimeError(f"frozen compressor parameter changed: {name}")
    if frozen_center is not None and not torch.equal(frozen_center, center_mean):
        raise RuntimeError("EMA mean changed during correction training")
    offline = _offline_report(
        head,
        val_pairs,
        val_phase,
        disp_scale,
        norms,
        states,
        args.device,
        oracle_alignment,
        smoothstep_weights,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    plot_dir = ROOT / "reports" / "ema_geometric_correction" / "plots" / args.name
    _save_plots(plot_dir, offline["examples"])
    payload = {
        "encoder": checkpoint["encoder"],
        "embedding_dim": int(checkpoint["embedding_dim"]),
        "state_dict": best_state,
        "best_epoch": best_epoch,
        "best_val_trajectory_error": best_score,
        "history": history,
        "compressor_checkpoint": str(args.compressor),
        "compressor_sha256": file_sha256(args.compressor),
        "ema_centered": bool(checkpoint.get("ema_centered", False)),
        "ema_mean": checkpoint.get("ema_mean"),
        "trajectory_correction": {
            "mode": args.mode,
            "translation_limit": [float(value) for value in head.translation_limit.tolist()],
            "rotation_limit": float(head.rotation_limit),
            "use_gate": True,
            "action_scale": ENV_ACTION_SCALE,
            "action_clip": [-1.0, 1.0],
            "action_abs_limit": 12.0,
            "path_limit_m": 1.5,
            "displacement_scale_m": [float(value) for value in disp_scale.tolist()],
            "supervision": "agent_pos displacement relative to the window start",
            "query_future_used_at_inference": False,
        },
    }
    checkpoint_path = args.output / "checkpoints" / f"{args.name}.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, checkpoint_path)
    payload_sha = file_sha256(checkpoint_path)
    offline_public = {key: value for key, value in offline.items() if key != "examples"}
    offline_public["examples"] = [
        {key: value for key, value in example.items() if key != "plot"} for example in offline["examples"]
    ]
    meta = {
        "name": args.name,
        "mode": args.mode,
        "best_epoch": best_epoch,
        "best_val_trajectory_error": best_score,
        "sha256": payload_sha,
        "compressor_sha256": payload["compressor_sha256"],
        "ema_centered": payload["ema_centered"],
        "n_train_pairs": len(train_pairs),
        "n_val_pairs": len(val_pairs),
        "train_phase_mismatch": train_phase,
        "val_phase_mismatch": val_phase,
        "displacement_scale_m": payload["trajectory_correction"]["displacement_scale_m"],
        "offline": offline_public,
        "online_ready": bool(offline["online_ready"]),
        "history": history,
    }
    (args.output / "offline.json").write_text(json.dumps(meta, indent=2) + "\n")
    checkpoint_path.with_suffix(".json").write_text(json.dumps({k: v for k, v in meta.items() if k != "history"}, indent=2) + "\n")
    print(
        f"{args.name} epoch {best_epoch} val {best_score:.4f} "
        f"online_ready {offline['online_ready']} sha {payload_sha[:12]}",
        flush=True,
    )


def _embed(module, encoder, parts, device, center_mean):
    from robot_memory.embedding_geometry import apply_mean_center
    from robot_memory.memory_bank import embed_rows

    rows = [embed_rows(module, encoder, part.features, device) for part in parts]
    embeddings = torch.cat(rows, dim=0)
    if center_mean is not None:
        embeddings = apply_mean_center(embeddings, center_mean)
    return embeddings


def _rows(parts, states):
    rows = []
    for part in parts:
        for episode, timestep, task in zip(part.episode_ids, part.timesteps, part.tasks, strict=True):
            state = states[episode]
            length = min(CHUNK, int(state["pos"].shape[0]) - int(timestep) - 1)
            rows.append(
                {
                    "episode": episode,
                    "timestep": int(timestep),
                    "task": task,
                    "length": int(length),
                    "progress": float(timestep) / max(int(state["pos"].shape[0]) - 1, 1),
                    "grip_open": bool(float(state["grip"][int(timestep)]) > GRIPPER_SPLIT),
                }
            )
    return rows


def _episode_states(datasets, manifests):
    states = {}
    for dataset, manifest in zip(datasets, manifests, strict=True):
        needed = set(manifest["roles"]["compressor_train"]) | set(manifest["roles"]["compressor_val"])
        for episode_id in needed:
            pos = np.load(dataset / "episodes" / episode_id / "agent_pos.npy")
            actions = np.load(dataset / "features_last_h" / f"{episode_id}.npz")["actions_norm"]
            states[episode_id] = {
                "pos": pos[:, :3].astype(np.float32),
                "grip": pos[:, 3].astype(np.float32),
                "actions": actions[:, :4].astype(np.float32),
                "task": str(manifest.get("task")),
            }
    return states


def _pairs(queries, query_z, memories, memory_z, states):
    by_task: dict[str, list[int]] = {}
    for index, row in enumerate(memories):
        by_task.setdefault(row["task"], []).append(index)
    chosen = []
    mismatch = 0
    considered = 0
    for task, memory_index in by_task.items():
        query_index = [index for index, row in enumerate(queries) if row["task"] == task]
        if not query_index or not memory_index:
            continue
        qz = query_z[query_index]
        mz = memory_z[memory_index]
        scores = qz @ mz.transpose(0, 1)
        q_ep = np.asarray([queries[index]["episode"] for index in query_index])
        m_ep = np.asarray([memories[index]["episode"] for index in memory_index])
        different = torch.tensor(q_ep[:, None] != m_ep[None, :], device=scores.device)
        q_prog = torch.tensor([queries[index]["progress"] for index in query_index], device=scores.device)
        m_prog = torch.tensor([memories[index]["progress"] for index in memory_index], device=scores.device)
        q_grip = torch.tensor([queries[index]["grip_open"] for index in query_index], device=scores.device)
        m_grip = torch.tensor([memories[index]["grip_open"] for index in memory_index], device=scores.device)
        phase = different & ((q_prog[:, None] - m_prog[None, :]).abs() <= PROGRESS_TOLERANCE)
        phase = phase & (q_grip[:, None] == m_grip[None, :])
        plain = scores.masked_fill(~different, float("-inf"))
        filtered = scores.masked_fill(~phase, float("-inf"))
        plain_choice = plain.argmax(dim=-1)
        filtered_choice = filtered.argmax(dim=-1)
        has_phase = torch.isfinite(filtered).any(dim=-1)
        for row, query_at in enumerate(query_index):
            considered += 1
            plain_at = int(plain_choice[row])
            phase_ok = bool(phase[row, plain_at].item())
            if not phase_ok:
                mismatch += 1
            memory_at = int(filtered_choice[row] if bool(has_phase[row]) else plain_at)
            if not math.isfinite(float(plain[row, memory_at])):
                continue
            pair = _make_pair(queries[query_at], memories[memory_index[memory_at]], qz[row], mz[memory_at], states)
            if pair is None:
                continue
            pair["cosine"] = float(scores[row, memory_at].detach().cpu())
            pair["unconstrained_phase_match"] = phase_ok
            chosen.append(pair)
    fraction = 0.0 if considered == 0 else mismatch / considered
    return chosen, {"n": considered, "fraction_unconstrained_phase_mismatch": fraction}


def _make_pair(query, memory, z_query, z_memory, states):
    from robot_memory.trajectory_correction import smoothstep_weights

    length = min(int(query["length"]), int(memory["length"]))
    if length < MIN_LENGTH:
        return None
    query_disp = _displacement(states[query["episode"]]["pos"], query["timestep"], length)
    memory_disp = _displacement(states[memory["episode"]]["pos"], memory["timestep"], length)
    weights = smoothstep_weights(length, device="cpu", dtype=torch.float32)[1:]
    return {
        "z_query": z_query.detach().cpu(),
        "z_memory": z_memory.detach().cpu(),
        "query_disp": torch.from_numpy(query_disp),
        "memory_disp": torch.from_numpy(memory_disp),
        "weights": weights,
        "length": length,
        "query_episode": query["episode"],
        "memory_episode": memory["episode"],
        "query_timestep": query["timestep"],
        "memory_timestep": memory["timestep"],
        "task": query["task"],
    }


def _displacement(pos, start, length):
    future = pos[start : start + length + 1]
    return future[1:] - future[:1]


def _displacement_scale(pairs):
    values = [pair["query_disp"].reshape(-1, 3) for pair in pairs]
    stacked = torch.cat(values, dim=0)
    scale = stacked.std(dim=0, unbiased=False).clamp_min(1e-3)
    return scale


def _batch_loss(head, pairs, indexes, disp_scale, device, loss_fn):
    z_query, z_memory, memory_disp, query_disp, weights, mask = _collate(pairs, indexes, device)
    translation, theta, _gate = head(z_query, z_memory)
    loss, _predicted = loss_fn(translation, theta, memory_disp, query_disp, weights, mask, disp_scale.to(device))
    return loss


def _collate(pairs, indexes, device):
    lengths = [pairs[int(index)]["length"] for index in indexes]
    width = max(lengths)
    count = len(indexes)
    memory_disp = torch.zeros(count, width, 3, device=device)
    query_disp = torch.zeros(count, width, 3, device=device)
    weights = torch.zeros(count, width, device=device)
    mask = torch.zeros(count, width, device=device)
    z_query = []
    z_memory = []
    for row, index in enumerate(indexes):
        pair = pairs[int(index)]
        length = pair["length"]
        memory_disp[row, :length] = pair["memory_disp"].to(device)
        query_disp[row, :length] = pair["query_disp"].to(device)
        weights[row, :length] = pair["weights"].to(device)
        mask[row, :length] = 1.0
        z_query.append(pair["z_query"])
        z_memory.append(pair["z_memory"])
    return torch.stack(z_query).to(device), torch.stack(z_memory).to(device), memory_disp, query_disp, weights, mask


@torch.no_grad()
def _evaluate(head, pairs, disp_scale, device, loss_fn):
    head.eval()
    errors = []
    finals = []
    translations = []
    angles = []
    for start in range(0, len(pairs), 64):
        indexes = list(range(start, min(start + 64, len(pairs))))
        z_query, z_memory, memory_disp, query_disp, weights, mask = _collate(pairs, indexes, device)
        translation, theta, _gate = head(z_query, z_memory)
        loss, predicted = loss_fn(translation, theta, memory_disp, query_disp, weights, mask, disp_scale.to(device))
        errors.append(float(loss.detach().cpu()))
        last = mask.long().sum(dim=1) - 1
        batch = torch.arange(mask.shape[0], device=device)
        final = (predicted[batch, last] - query_disp[batch, last]).norm(dim=-1)
        finals.append(final.detach().cpu())
        translations.append(translation.detach().cpu())
        angles.append(theta.detach().cpu())
    translation_all = torch.cat(translations, dim=0)
    angle_all = torch.cat(angles, dim=0)
    limit = head.translation_limit.detach().cpu()
    saturated = (translation_all.abs() >= 0.98 * limit).any(dim=-1) | (angle_all.abs() >= 0.98 * float(head.rotation_limit))
    return float(np.mean(errors)), {
        "trajectory_error": float(np.mean(errors)),
        "final_error_m": float(torch.cat(finals).mean()),
        "translation_norm_m": float(translation_all.norm(dim=-1).mean()),
        "rotation_abs_rad": float(angle_all.abs().mean()),
        "fraction_saturated": float(saturated.float().mean()),
    }


@torch.no_grad()
def _offline_report(head, pairs, phase, disp_scale, norms, states, device, oracle_alignment, smoothstep_weights):
    from robot_memory.trajectory_correction import apply_trajectory_correction, rotate_z_points

    head.eval()
    before = []
    after = []
    final_before = []
    final_after = []
    oracle_after = []
    translations = []
    angles = []
    saturated = []
    exceed_before = []
    exceed_after = []
    fallback = []
    cosine = []
    examples = []
    order = np.argsort([pair["cosine"] for pair in pairs])
    example_at = {int(order[int(index)]) for index in np.linspace(0, len(order) - 1, num=6)}
    for row, pair in enumerate(pairs):
        z_query = pair["z_query"].to(device).unsqueeze(0)
        z_memory = pair["z_memory"].to(device).unsqueeze(0)
        translation, theta, _gate = head(z_query, z_memory)
        translation = translation[0].cpu()
        theta = theta[0].cpu()
        memory_disp = pair["memory_disp"]
        query_disp = pair["query_disp"]
        weights = pair["weights"]
        predicted = rotate_z_points(memory_disp, theta) + weights[:, None] * translation
        before.append(float((memory_disp - query_disp).norm(dim=-1).mean()))
        after.append(float((predicted - query_disp).norm(dim=-1).mean()))
        final_before.append(float((memory_disp[-1] - query_disp[-1]).norm()))
        final_after.append(float((predicted[-1] - query_disp[-1]).norm()))
        oracle_t, oracle_theta = oracle_alignment(memory_disp, query_disp, weights, torch.ones(pair["length"]))
        oracle_path = rotate_z_points(memory_disp, oracle_theta) + weights[:, None] * oracle_t
        oracle_after.append(float((oracle_path - query_disp).norm(dim=-1).mean()))
        translations.append(translation)
        angles.append(float(theta))
        limit = head.translation_limit.cpu()
        hit = bool((translation.abs() >= 0.98 * limit).any()) or abs(float(theta)) >= 0.98 * float(head.rotation_limit)
        saturated.append(hit)
        raw = _raw_actions(pair, states, norms)
        _corrected, info = apply_trajectory_correction(
            raw,
            translation,
            theta,
            valid_length=pair["length"],
            translation_limit=limit,
            rotation_limit=float(head.rotation_limit),
        )
        exceed_before.append(info["original_fraction_abs_above_one"])
        exceed_after.append(info["fraction_abs_above_one"] if not info["fallback"] else info["original_fraction_abs_above_one"])
        fallback.append(bool(info["fallback"]))
        cosine.append(pair["cosine"])
        if row in example_at:
            examples.append(
                {
                    "cosine": pair["cosine"],
                    "task": pair["task"],
                    "translation_m": [float(value) for value in translation.tolist()],
                    "theta_rad": float(theta),
                    "fallback": bool(info["fallback"]),
                    "plot": {
                        "query": query_disp.numpy(),
                        "memory": memory_disp.numpy(),
                        "corrected": predicted.numpy(),
                    },
                }
            )
    translation_all = torch.stack(translations)
    summary = {
        "trajectory_error_before_m": float(np.mean(before)),
        "trajectory_error_after_m": float(np.mean(after)),
        "final_error_before_m": float(np.mean(final_before)),
        "final_error_after_m": float(np.mean(final_after)),
        "oracle_trajectory_error_m": float(np.mean(oracle_after)),
        "translation_norm_mean_m": float(translation_all.norm(dim=-1).mean()),
        "translation_norm_p95_m": float(torch.quantile(translation_all.norm(dim=-1), 0.95)),
        "rotation_abs_mean_rad": float(np.mean(np.abs(angles))),
        "rotation_abs_p95_rad": float(np.quantile(np.abs(angles), 0.95)),
        "fraction_saturated": float(np.mean(saturated)),
        "fraction_fallback": float(np.mean(fallback)),
        "fraction_commands_outside_clip_before": float(np.mean(exceed_before)),
        "fraction_commands_outside_clip_after": float(np.mean(exceed_after)),
        "phase_mismatch": phase,
        "cosine_bins": _cosine_bins(cosine, before, after),
        "examples": examples,
    }
    clip_increase = summary["fraction_commands_outside_clip_after"] - summary["fraction_commands_outside_clip_before"]
    summary["online_ready"] = bool(summary["fraction_fallback"] < 0.20 and clip_increase < 0.15)
    summary["validity_note"] = (
        "Commands are denormalized expert actions. Meta-World clips those to [-1, 1] "
        "and scales XYZ by 0.01 m. The correction is one smooth translation of the "
        "cumulative displacement, not a shift on every step. Fallback rejects a "
        "saturated bound, a raw command beyond 12, or a correction that moves the "
        "command endpoint by more than 1.5 m."
    )
    return summary


def _raw_actions(pair, states, norms):
    state = states[pair["memory_episode"]]
    norm = norms[pair["task"]]
    mean = np.asarray(norm["mean"][:4], dtype=np.float32)
    std = np.asarray(norm["std"][:4], dtype=np.float32)
    start = pair["memory_timestep"]
    window = state["actions"][start : start + pair["length"]]
    raw = window * std + mean
    return torch.from_numpy(raw)


def _cosine_bins(cosine, before, after):
    cosine = np.asarray(cosine)
    before = np.asarray(before)
    after = np.asarray(after)
    edges = [0.0, 0.5, 0.8, 0.9, 0.95, 1.01]
    rows = []
    for low, high in zip(edges, edges[1:], strict=False):
        keep = (cosine >= low) & (cosine < high)
        rows.append(
            {
                "cosine_low": low,
                "cosine_high": high,
                "n": int(keep.sum()),
                "error_before_m": None if not keep.any() else float(before[keep].mean()),
                "error_after_m": None if not keep.any() else float(after[keep].mean()),
            }
        )
    return rows


def _save_plots(directory: Path, examples: list[dict]) -> None:
    if not examples:
        return
    directory.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for index, example in enumerate(examples):
        figure = plt.figure(figsize=(6, 5))
        axis = figure.add_subplot(111, projection="3d")
        for key, style in (("query", "-"), ("memory", "--"), ("corrected", "-")):
            path = example["plot"][key]
            axis.plot(path[:, 0], path[:, 1], path[:, 2], linestyle=style, label=key)
        axis.set_xlabel("x m")
        axis.set_ylabel("y m")
        axis.set_zlabel("z m")
        axis.legend()
        axis.set_title(f"cosine {example['cosine']:.3f} {example['task']}")
        figure.tight_layout()
        figure.savefig(directory / f"pair_{index}.png", dpi=120)
        plt.close(figure)


if __name__ == "__main__":
    raise SystemExit(main())
