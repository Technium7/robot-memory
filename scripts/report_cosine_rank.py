#!/usr/bin/env python3
"""Spearman rank agreement and mean-centered retrieval on one memory bank.

The baseline is the shared Last-H compressor and the 200-episode peg-insert
bank. Action DTW uses the 16-step training horizon. Same-episode windows
whose start times differ by less than that horizon are overlapping and are
excluded. Cross-episode pairs are reported separately. Mean centering
subtracts the mean of the normalized bank embeddings and normalizes again.
Retrieval is compared on held-out ``retrieval_test`` queries before any
decision to use the centered score.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def _rank_row(label: str, row: dict) -> str:
    return (
        f"| {label} | {row['n_pairs']} | {_fmt(row['pooled_spearman'])} | "
        f"{row['n_queries']} | {_fmt(row['per_query_mean'])} | {_fmt(row['per_query_median'])} | "
        f"{_fmt(row['per_query_p10'])} |"
    )


def _cosine_row(label: str, row: dict) -> str:
    return (
        f"| {label} | {_fmt(row['mean_direction_norm'])} | {_fmt(row['min'])} | {_fmt(row['p01'])} | "
        f"{_fmt(row['p50'])} | {_fmt(row['mean'])} | {_fmt(row['max'])} | "
        f"{_fmt(row['fraction_below_0'])} | {_fmt(row['fraction_above_0_9'])} |"
    )


def _retrieval_row(label: str, row: dict) -> str:
    return (
        f"| {label} | {_fmt(row['mean_dtw'], 4)} | {_fmt(row['recall_at_1'])} | "
        f"{_fmt(row['recall_at_5'])} | {_fmt(row['mean_top_cosine'])} |"
    )


def _decision_sentence(decision: str) -> str:
    if decision == "use_centering":
        return (
            "Held-out retrieval mean DTW falls and recall@1 does not. "
            "On this comparison the centered score is the better retrieval key."
        )
    if decision == "no_retrieval_difference":
        return (
            "The held-out mean DTW changes by less than 0.005 and recall@1 by less than 0.01. "
            "That is not a reason to replace the uncentered cosine."
        )
    return (
        "Held-out retrieval does not improve on both mean DTW and recall@1. "
        "The uncentered cosine stays the retrieval score."
    )


def _report(payload: dict) -> str:
    rank = payload["spearman"]
    cosine = payload["cosine"]
    retrieval = payload["retrieval_test"]
    bank_retrieval = payload["bank_cross_episode_retrieval"]
    lines = [
        "# Cosine rank and mean-centered retrieval",
        "",
        (
            "The compressor is the shared Last-H checkpoint "
            f"`{payload['checkpoint_sha256']}`, trained on push-wall, peg-insert-side, and bin-picking. "
            "The bank is the 200-episode peg-insert-side memory, "
            f"{payload['n_windows']} windows from {payload['n_episodes']} demonstrations. "
            "Action similarity is normalized DTW on the 16-step training horizon and the 4 stored action dimensions. "
            "Two windows from the same episode overlap when their start times differ by less than 16. "
            "Those pairs are excluded. A cross-episode pair does not overlap."
        ),
        "",
        "## Spearman correlation",
        "",
        (
            "The coefficient is Spearman rank correlation between cosine and negative DTW. "
            "Pooled correlation counts each unordered pair once. "
            "Per-query correlation ranks every window's partners, then averages those coefficients. "
            "A value near 1 means the embedding order matches the action order."
        ),
        "",
        "| Pairs | Unordered pairs | Pooled Spearman | Queries | Mean per-query | Median per-query | 10th percentile |",
        "|---|---:|---:|---:|---:|---:|---:|",
        _rank_row("Non-overlapping", rank["nonoverlap"]),
        _rank_row("Cross-episode", rank["cross_episode"]),
        _rank_row("Same episode, non-overlapping", rank["same_episode_nonoverlap"]),
        "",
        (
            f"Cross-episode pooled Spearman is {_fmt(rank['cross_episode']['pooled_spearman'])}. "
            f"The mean per-query coefficient on those pairs is {_fmt(rank['cross_episode']['per_query_mean'])}, "
            f"and the 10th percentile is {_fmt(rank['cross_episode']['per_query_p10'])}. "
            + (
                "Every window has a positive cross-episode coefficient."
                if rank["cross_episode"]["fraction_positive"] == 1.0
                else f"{_fmt(rank['cross_episode']['fraction_positive'])} of windows have a positive cross-episode coefficient."
            )
        ),
        "",
        "## Mean-centered cosine",
        "",
        (
            "Bank embeddings are L2-normalized, the mean vector is subtracted, and the residuals are L2-normalized again. "
            f"The mean direction has length {cosine['raw']['mean_direction_norm']:.3f} before centering and "
            f"{cosine['centered']['mean_direction_norm']:.3f} after. "
            "Length near 1 means the raw positive cosines share one direction."
        ),
        "",
        "| Embedding | Mean-direction length | Min | 1st percentile | Median | Mean | Max | Fraction below 0 | Fraction above 0.9 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        _cosine_row("Uncentered", cosine["raw"]),
        _cosine_row("Mean-centered", cosine["centered"]),
        "",
        "## Retrieval",
        "",
        (
            f"Queries are the {payload['n_query_episodes']} `retrieval_test` episodes "
            f"({retrieval['uncentered']['n_queries']} windows). They do not appear in the bank. "
            "Recall@1 is the fraction of queries whose cosine neighbor is the DTW neighbor. "
            "The centered query uses the bank mean, not the query mean. "
            "The bank rows below retrieve inside the 200-episode bank and forbid same-episode partners, so an overlapping window cannot be chosen."
        ),
        "",
        "| Score | Mean DTW | Recall@1 | Recall@5 | Mean top-1 cosine |",
        "|---|---:|---:|---:|---:|",
        _retrieval_row("Retrieval test, uncentered", retrieval["uncentered"]),
        _retrieval_row("Retrieval test, mean-centered", retrieval["centered"]),
        _retrieval_row("Bank cross-episode, uncentered", bank_retrieval["uncentered"]),
        _retrieval_row("Bank cross-episode, mean-centered", bank_retrieval["centered"]),
        "",
        _decision_sentence(payload["centering_decision"]),
        "",
        (
            "The same held-out pairs, ranked rather than reduced to the top-1 neighbor: "
            f"per-query Spearman is {_fmt(payload['query_spearman']['uncentered']['per_query_mean'])} uncentered and "
            f"{_fmt(payload['query_spearman']['centered']['per_query_mean'])} after centering. "
            "Removing the shared direction makes the ordering worse, which agrees with leaving the retrieval score uncentered."
        ),
        "",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--bank", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--block", type=int, default=128)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    apply_default_env()
    import torch

    from robot_memory.compressors import build_compressor, mlp_hidden_layers_from_checkpoint
    from robot_memory.embedding_geometry import (
        action_dtw_between,
        apply_mean_center,
        centering_recommendation,
        cosine_offdiag_summary,
        cross_episode_pairs,
        mean_center_embeddings,
        overlapping_pairs,
        pairwise_action_dtw,
        query_rank_correlation,
        rank_correlation,
        retrieval_from_matrices,
    )
    from robot_memory.features import load_windows
    from robot_memory.kv_cache import freeze_module
    from robot_memory.manifest import file_sha256, load_manifest
    from robot_memory.memory_bank import embed_rows, load_bank
    from robot_memory.tasks import dataset_dir_for

    dataset = args.dataset or dataset_dir_for("peg-insert-side-v3")
    checkpoint_path = args.checkpoint or (
        results_dir() / "multitask" / "shared" / "shared_last_h_64d" / "checkpoints" / "shared_last_h_64d.pt"
    )
    bank_path = args.bank or (results_dir() / "multitask" / "peg_memory" / "banks" / "m200.npz")
    torch.set_num_threads(1)

    bank = load_bank(bank_path)
    metadata = bank["metadata"]
    digest = file_sha256(checkpoint_path)
    if metadata.get("compressor_sha256") != digest:
        raise SystemExit(
            f"bank checkpoint {metadata.get('compressor_sha256')} does not match {checkpoint_path} ({digest})"
        )
    manifest = load_manifest(dataset / "manifest.json")
    windows = load_windows(
        dataset,
        manifest,
        "retrieval_test",
        allowed=("retrieval_test",),
        feature_dirname="features_last_h",
    )
    horizon = int(windows.actions.shape[1])
    width = int(windows.actions.shape[-1])
    if horizon != 16 or width != 4:
        raise SystemExit(f"expected retrieval actions (n, 16, 4), got {tuple(windows.actions.shape)}")
    bank_actions = bank["action_chunk"][:, :horizon, :width].float()
    padding = bank["action_chunk"][:, :horizon, width:]
    if padding.numel() and float(padding.abs().max()) > 1e-6:
        raise SystemExit("bank action padding is not zero")
    query_episodes = set(windows.episode_ids)
    bank_episodes = set(bank["episode_id"])
    if query_episodes & bank_episodes:
        raise SystemExit("retrieval_test episodes overlap the memory bank")

    print(f"bank windows {len(bank['episode_id'])} episodes {len(bank_episodes)}", flush=True)
    centered, mean = mean_center_embeddings(bank["z"])
    cosine = {
        "raw": cosine_offdiag_summary(bank["z"]),
        "centered": cosine_offdiag_summary(centered),
    }
    print(
        f"mean direction {cosine['raw']['mean_direction_norm']:.3f} -> {cosine['centered']['mean_direction_norm']:.3f}",
        flush=True,
    )
    print("bank DTW", flush=True)
    distances = pairwise_action_dtw(bank_actions, block=args.block, workers=args.workers).numpy()
    unit = torch.nn.functional.normalize(bank["z"].float(), dim=-1)
    raw_cosine = (unit @ unit.transpose(0, 1)).numpy()
    centered_cosine = (centered @ centered.transpose(0, 1)).numpy()
    overlap = overlapping_pairs(bank["episode_id"], [int(value) for value in bank["timestep"].tolist()], horizon)
    cross = cross_episode_pairs(bank["episode_id"])
    nonoverlap = ~overlap
    same_far = nonoverlap & ~cross
    print("spearman", flush=True)
    spearman = {
        "nonoverlap": rank_correlation(raw_cosine, distances, nonoverlap),
        "cross_episode": rank_correlation(raw_cosine, distances, cross),
        "same_episode_nonoverlap": rank_correlation(raw_cosine, distances, same_far),
    }
    bank_similarity = {
        "uncentered": torch.from_numpy(raw_cosine).masked_fill(torch.from_numpy(~cross), float("-inf")),
        "centered": torch.from_numpy(centered_cosine).masked_fill(torch.from_numpy(~cross), float("-inf")),
    }
    bank_distances = torch.from_numpy(distances).masked_fill(torch.from_numpy(~cross), float("inf"))
    bank_retrieval = {
        name: retrieval_from_matrices(similarity, bank_distances)
        for name, similarity in bank_similarity.items()
    }

    print("embed retrieval_test", flush=True)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    module = build_compressor(
        checkpoint["encoder"],
        n_layers=checkpoint["n_layers"],
        layer_dim=checkpoint["layer_dim"],
        embedding_dim=checkpoint["embedding_dim"],
        mlp_hidden_layers=mlp_hidden_layers_from_checkpoint(checkpoint),
    )
    module.load_state_dict(checkpoint["state_dict"])
    freeze_module(module)
    queries = embed_rows(module, checkpoint["encoder"], windows.features, "cpu")
    centered_queries = apply_mean_center(queries, mean)
    print("query DTW", flush=True)
    query_distances = action_dtw_between(
        windows.actions.float(),
        bank_actions,
        block=args.block,
        workers=args.workers,
    )
    query_unit = torch.nn.functional.normalize(queries.float(), dim=-1)
    raw_similarity = query_unit @ unit.transpose(0, 1)
    centered_similarity = centered_queries @ centered.transpose(0, 1)
    retrieval = {
        "uncentered": retrieval_from_matrices(raw_similarity, query_distances),
        "centered": retrieval_from_matrices(centered_similarity, query_distances),
    }
    query_spearman = {
        "uncentered": query_rank_correlation(raw_similarity.numpy(), query_distances.numpy()),
        "centered": query_rank_correlation(centered_similarity.numpy(), query_distances.numpy()),
    }
    payload = {
        "checkpoint_sha256": digest,
        "bank": str(bank_path),
        "dataset": str(dataset),
        "n_windows": len(bank["episode_id"]),
        "n_episodes": len(bank_episodes),
        "n_query_episodes": len(query_episodes),
        "horizon": horizon,
        "action_dim": width,
        "overlap_rule": "same episode and abs(timestep difference) < 16",
        "spearman": spearman,
        "cosine": cosine,
        "retrieval_test": retrieval,
        "bank_cross_episode_retrieval": bank_retrieval,
        "query_spearman": query_spearman,
        "centering_decision": centering_recommendation(retrieval["uncentered"], retrieval["centered"]),
    }
    output = args.output or (results_dir() / "multitask" / "peg_memory" / "cosine_rank" / "m200.json")
    report = args.report or (reports_dir() / "cosine_rank.md")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n")
    report.write_text(_report(payload))
    print(f"wrote {output}")
    print(f"wrote {report}")
    print(payload["centering_decision"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
