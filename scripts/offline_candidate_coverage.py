#!/usr/bin/env python3
"""How much of the cross-task oracle sits inside the current top-M candidates.

Queries are expert windows from the shared 50-episode bank. The evaluated
task is removed. Distances use the existing normalized DTW on the first five
commands. Results go to ``results/cross_task_intent_retrieval`` and do not
replace the published oracle tables.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.action_metrics import chunk_distance_record  # noqa: E402
from robot_memory.embedding_geometry import apply_mean_center, checkpoint_retrieval_center  # noqa: E402
from robot_memory.heldout import DIAGNOSTIC_TASKS, candidate_mask  # noqa: E402
from robot_memory.intent_retrieval import (  # noqa: E402
    SIGNAL_LAMBDAS,
    combined_retrieval_score,
    fit_standardizer,
    is_near_oracle,
    oracle_distance_recovery,
    prefix_signals,
    signal_preset,
)
from robot_memory.oracle_retrieval import dtw_distances, select_query_rows  # noqa: E402
from robot_memory.paths import apply_default_env, data_dir, reports_dir, results_dir  # noqa: E402

CANDIDATE_SIZES = (1, 3, 5, 10, 20, 50, 100)
SHORTLIST = 100
HORIZON = 5


def _load_banks():
    root = results_dir() / "general_task_benchmark"
    actions = np.load(root / "banks" / "shared_m50.npz", allow_pickle=False)
    cross = np.load(root / "compressor_ema_cross_task" / "banks" / "shared_m50.npz", allow_pickle=False)
    if not np.array_equal(actions["episode_id"], cross["episode_id"]):
        raise SystemExit("cross-task bank episode ids are not aligned with the action bank")
    if not np.array_equal(actions["timestep"], cross["timestep"]):
        raise SystemExit("cross-task bank timesteps are not aligned with the action bank")
    checkpoint = torch.load(
        root / "compressor_ema_cross_task" / "checkpoints" / "general_last_h_ema_cross_task.pt",
        map_location="cpu",
        weights_only=False,
    )
    center, source = checkpoint_retrieval_center(checkpoint)
    return actions, cross, center, source


def _action_norm() -> tuple[torch.Tensor, torch.Tensor]:
    signature = None
    for task in DIAGNOSTIC_TASKS:
        payload = json.loads((data_dir() / "tasks" / task / "features_last_h" / "index.json").read_text())["action_norm"]
        if signature is None:
            signature = payload
        elif payload != signature:
            raise SystemExit(f"{task} action normalization does not match the other diagnostic tasks")
    assert signature is not None
    return torch.tensor(signature["mean"][:4], dtype=torch.float32), torch.tensor(signature["std"][:4], dtype=torch.float32)


def _dtw_all(query: torch.Tensor, bank: torch.Tensor, block: int) -> torch.Tensor:
    pieces = []
    batched = query.unsqueeze(0)
    for start in range(0, bank.shape[0], block):
        pieces.append(dtw_distances(batched, bank[start : start + block]).reshape(-1))
    return torch.cat(pieces, dim=0)


def _scalars(query: torch.Tensor, chosen: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> dict:
    record = chunk_distance_record(query, chosen, mean=mean, std=std)
    return {
        "dtw": record["dtw"],
        "per_step_l2": record["per_step_l2"],
        "xyz_displacement_l2": record["xyz_displacement_l2"],
        "direction_cosine": record["direction_cosine"],
        "gripper_abs": record["gripper_abs"],
        "physical_xyz_displacement_m": record["physical_xyz_displacement_m"],
    }


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _quantiles(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    low, mid, high = np.quantile(array, [0.1, 0.5, 0.9])
    return {"p10": float(low), "p50": float(mid), "p90": float(high)}


def analyze_task(
    task: str,
    query_rows: list[int],
    actions: torch.Tensor,
    embeddings: torch.Tensor,
    task_ids: list[str],
    episode_ids: list[str],
    mean: torch.Tensor,
    std: torch.Tensor,
    *,
    device: str,
    block: int,
) -> dict:
    bank = actions[:, :HORIZON, :4].to(device)
    embedded = embeddings.to(device)
    allowed_list = candidate_mask(task_ids, task, same_task=False)
    allowed = torch.tensor(allowed_list, dtype=torch.bool, device=device)
    rows = []
    for number, query_index in enumerate(query_rows, start=1):
        scores = embedded[query_index] @ embedded.transpose(0, 1)
        scores = scores.masked_fill(~allowed, float("-inf"))
        available = int(torch.isfinite(scores).sum().item())
        top_scores, top_index = torch.topk(scores, k=min(SHORTLIST, available), largest=True, sorted=True)
        distances = _dtw_all(bank[query_index], bank, block)
        distances = distances.masked_fill(~allowed, float("inf"))
        global_index = int(torch.argmin(distances).item())
        global_distance = float(distances[global_index].item())
        global_rank = int((scores > scores[global_index]).sum().item()) + 1
        top_cpu = top_index.detach().cpu()
        top_distance = distances.index_select(0, top_index).detach().cpu()
        query = actions[query_index, :HORIZON, :4]
        candidates = actions.index_select(0, top_cpu)[:, :HORIZON, :4]
        signals = prefix_signals(query, candidates, mean, std, horizon=HORIZON)
        by_m = {}
        for size in CANDIDATE_SIZES:
            width = min(int(size), int(top_cpu.numel()))
            local = int(torch.argmin(top_distance[:width]).item())
            chosen = int(top_cpu[local].item())
            selected = float(top_distance[local].item())
            top1 = float(top_distance[0].item())
            recovery = oracle_distance_recovery(top1, selected, global_distance)
            exact = chosen == global_index
            tie = bool((top_distance[:width] <= global_distance + 1e-6).any().item())
            scalars = _scalars(query, actions[chosen, :HORIZON, :4], mean, std)
            by_m[str(size)] = {
                **scalars,
                "recovery": recovery["recovery"],
                "zero_denominator": recovery["zero_denominator"],
                "exact_recall": exact,
                "tie_recall": tie,
                "near_oracle": is_near_oracle(selected, global_distance),
                "selected_cosine_rank": local + 1,
                "selected_index": chosen,
            }
        direction = []
        for value, valid in zip(signals["direction"].tolist(), signals["direction_valid"].tolist(), strict=True):
            direction.append(None if not valid else float(value))
        rows.append(
            {
                "query_index": int(query_index),
                "episode_id": episode_ids[query_index],
                "global_dtw": global_distance,
                "global_rank": global_rank,
                "global_index": global_index,
                "global_source": task_ids[global_index],
                "top1_dtw": float(top_distance[0].item()),
                "by_m": by_m,
                "shortlist": {
                    "index": [int(value) for value in top_cpu.tolist()],
                    "cosine": [float(value) for value in top_scores.detach().cpu().tolist()],
                    "dtw": [float(value) for value in top_distance.tolist()],
                    "l2": [float(value) for value in signals["l2"].tolist()],
                    "direction": direction,
                    "displacement": [float(value) for value in signals["displacement"].tolist()],
                    "gripper": [float(value) for value in signals["gripper"].tolist()],
                },
            }
        )
        if number % 10 == 0 or number == len(query_rows):
            print(f"  {task} {number}/{len(query_rows)}", flush=True)
    return {"task": task, "n_queries": len(rows), "queries": rows}


def _fit_stats(payloads: list[dict], calibration_episodes: dict[str, set[str]]) -> dict:
    pooled = {"cosine": [], "l2": [], "direction": [], "displacement": [], "gripper": []}
    for payload in payloads:
        keep = calibration_episodes[payload["task"]]
        for row in payload["queries"]:
            if row["episode_id"] not in keep:
                continue
            short = row["shortlist"]
            pooled["cosine"].extend(short["cosine"])
            pooled["l2"].extend(short["l2"])
            pooled["direction"].extend(value for value in short["direction"] if value is not None)
            pooled["displacement"].extend(short["displacement"])
            pooled["gripper"].extend(short["gripper"])
    return {key: fit_standardizer(torch.tensor(values, dtype=torch.float32)) for key, values in pooled.items()}


def _signal_choice(row: dict, stats: dict, name: str, lambdas: dict | None, size: int) -> dict:
    preset = signal_preset(name if lambdas is None else "cosine_direction_displacement")
    use_cosine = preset["use_cosine"] if lambdas is None else True
    weights = preset["lambdas"] if lambdas is None else lambdas
    if name == "direction":
        use_cosine = False
        weights = {"l2": 0.0, "direction": 1.0, "displacement": 0.0}
    elif name == "l2":
        use_cosine = False
        weights = {"l2": 1.0, "direction": 0.0, "displacement": 0.0}
    elif name == "cosine":
        use_cosine = True
        weights = {"l2": 0.0, "direction": 0.0, "displacement": 0.0}
    short = row["shortlist"]
    width = min(size, len(short["dtw"]))
    direction = torch.tensor([0.0 if value is None else value for value in short["direction"][:width]])
    valid = torch.tensor([value is not None for value in short["direction"][:width]])
    cosine = torch.tensor(short["cosine"][:width])
    signals = {
        "l2": torch.tensor(short["l2"][:width]),
        "direction": direction,
        "direction_valid": valid,
        "displacement": torch.tensor(short["displacement"][:width]),
    }
    scores = combined_retrieval_score(cosine, signals, stats, weights, use_cosine=use_cosine)
    if name == "direction":
        scores = scores.masked_fill(~valid, float("-inf"))
    if not torch.isfinite(scores).any():
        chosen = 0
    else:
        chosen = int(torch.argmax(scores).item())
    selected = float(short["dtw"][chosen])
    recovery = oracle_distance_recovery(float(short["dtw"][0]), selected, float(row["global_dtw"]))
    return {"dtw": selected, "recovery": recovery["recovery"], "zero_denominator": recovery["zero_denominator"]}


def _grid_lambdas(payloads: list[dict], stats: dict, episodes: dict[str, set[str]]) -> dict:
    best = None
    for l2 in (0.0, 0.5, 1.0, 2.0):
        for direction in (0.0, 0.5, 1.0, 2.0):
            for displacement in (0.0, 0.5, 1.0, 2.0):
                lambdas = {"l2": l2, "direction": direction, "displacement": displacement}
                values = []
                for payload in payloads:
                    keep = episodes[payload["task"]]
                    for row in payload["queries"]:
                        if row["episode_id"] not in keep:
                            continue
                        choice = _signal_choice(row, stats, "grid", lambdas, 20)
                        if choice["recovery"] is not None:
                            values.append(choice["recovery"])
                score = _mean(values)
                if score is None:
                    continue
                if best is None or score > best["calibration_recovery"]:
                    best = {"lambdas": lambdas, "calibration_recovery": score, "n": len(values)}
    return best or {"lambdas": {"l2": 1.0, "direction": 1.0, "displacement": 1.0}, "calibration_recovery": None, "n": 0}


def _summarize(payloads: list[dict], stats: dict, heldout_episodes: dict[str, set[str]], lambdas: dict) -> dict:
    summary = {"by_m": {}, "signals": {}, "ranks": []}
    for size in CANDIDATE_SIZES:
        per_task = []
        for payload in payloads:
            rows = payload["queries"]
            per_task.append(
                {
                    "task": payload["task"],
                    "n": len(rows),
                    "dtw": _mean([row["by_m"][str(size)]["dtw"] for row in rows]),
                    "per_step_l2": _mean([row["by_m"][str(size)]["per_step_l2"] for row in rows]),
                    "xyz_displacement_l2": _mean([row["by_m"][str(size)]["xyz_displacement_l2"] for row in rows]),
                    "direction_cosine": _mean(
                        [
                            row["by_m"][str(size)]["direction_cosine"]
                            for row in rows
                            if row["by_m"][str(size)]["direction_cosine"] is not None
                        ]
                    ),
                    "gripper_abs": _mean([row["by_m"][str(size)]["gripper_abs"] for row in rows]),
                    "physical_xyz_m": _mean([row["by_m"][str(size)]["physical_xyz_displacement_m"] for row in rows]),
                    "recovery": _mean(
                        [
                            row["by_m"][str(size)]["recovery"]
                            for row in rows
                            if row["by_m"][str(size)]["recovery"] is not None
                        ]
                    ),
                    "zero_denominator_fraction": _mean(
                        [1.0 if row["by_m"][str(size)]["zero_denominator"] else 0.0 for row in rows]
                    ),
                    "exact_recall": _mean([1.0 if row["by_m"][str(size)]["exact_recall"] else 0.0 for row in rows]),
                    "tie_recall": _mean([1.0 if row["by_m"][str(size)]["tie_recall"] else 0.0 for row in rows]),
                    "near_oracle": _mean([1.0 if row["by_m"][str(size)]["near_oracle"] else 0.0 for row in rows]),
                }
            )
        summary["by_m"][str(size)] = {
            "per_task": per_task,
            "macro_dtw": _mean([row["dtw"] for row in per_task]),
            "macro_per_step_l2": _mean([row["per_step_l2"] for row in per_task]),
            "macro_xyz": _mean([row["xyz_displacement_l2"] for row in per_task]),
            "macro_direction": _mean([row["direction_cosine"] for row in per_task if row["direction_cosine"] is not None]),
            "macro_gripper": _mean([row["gripper_abs"] for row in per_task]),
            "macro_physical_xyz_m": _mean([row["physical_xyz_m"] for row in per_task]),
            "macro_recovery": _mean([row["recovery"] for row in per_task if row["recovery"] is not None]),
            "macro_exact_recall": _mean([row["exact_recall"] for row in per_task]),
            "macro_tie_recall": _mean([row["tie_recall"] for row in per_task]),
            "macro_near_oracle": _mean([row["near_oracle"] for row in per_task]),
            "macro_zero_denominator": _mean([row["zero_denominator_fraction"] for row in per_task]),
        }
    ranks = [row["global_rank"] for payload in payloads for row in payload["queries"]]
    summary["global_rank"] = {"n": len(ranks), "quantiles": _quantiles([float(value) for value in ranks]), "mean": _mean([float(value) for value in ranks])}
    summary["global_by_task"] = [
        {"task": payload["task"], "dtw": _mean([row["global_dtw"] for row in payload["queries"]])}
        for payload in payloads
    ]
    summary["global_dtw"] = _mean([row["dtw"] for row in summary["global_by_task"]])
    names = list(SIGNAL_LAMBDAS) + ["calibrated"]
    for name in names:
        values = []
        dtw_values = []
        for payload in payloads:
            keep = heldout_episodes[payload["task"]]
            for row in payload["queries"]:
                if row["episode_id"] not in keep:
                    continue
                if name == "calibrated":
                    choice = _signal_choice(row, stats, "grid", lambdas, 20)
                else:
                    choice = _signal_choice(row, stats, name, None, 20)
                if choice["recovery"] is not None:
                    values.append(choice["recovery"])
                dtw_values.append(choice["dtw"])
        summary["signals"][name] = {
            "heldout_recovery_m20": _mean(values),
            "heldout_dtw_m20": _mean(dtw_values),
            "n": len(dtw_values),
        }
    return summary


def _fmt(value, digits=3) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def _write_report(summary: dict, stats_meta: dict, path: Path) -> None:
    lines = [
        "# Oracle candidate coverage",
        "",
        "Memory-held-out expert windows from the shared 50-episode bank, two windows per episode.",
        "The candidate set is the current cross-task EMA compressor, with the same mean centering used at retrieval.",
        "The selected memory minimizes five-step DTW inside that set. The global column is the minimum over every other task.",
        "Normalized recovery is `(d_top1 - d_oracle@M) / (d_top1 - d_global)`. A zero denominator is counted separately and is not divided.",
        "A near-oracle candidate is within 0.02 absolute DTW or 10% of the global distance, whichever allowance is larger.",
        "Signal reranking below uses the expert prefix as a privileged stand-in for the VLA intention. It is an upper bound, not an online result.",
        "Standardizers and the calibrated weights are fit on the first 80% of bank episodes per task. The signal table is the remaining episodes.",
        "",
        f"Global oracle DTW, macro across tasks: {_fmt(summary['global_dtw'])}.",
        f"Cosine rank of that oracle memory: mean {_fmt(summary['global_rank']['mean'], 1)}, "
        f"quantiles {_fmt(summary['global_rank']['quantiles']['p10'], 1)} / "
        f"{_fmt(summary['global_rank']['quantiles']['p50'], 1)} / "
        f"{_fmt(summary['global_rank']['quantiles']['p90'], 1)}.",
        "",
        "| M | DTW | Per-step L2 | XYZ displacement | Direction | Gripper | Physical XYZ (m) | Recovery | Exact recall | Tie recall | Near oracle |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for size in CANDIDATE_SIZES:
        block = summary["by_m"][str(size)]
        lines.append(
            "| {size} | {dtw} | {l2} | {xyz} | {direction} | {grip} | {meters} | {recovery} | {exact} | {tie} | {near} |".format(
                size=size,
                dtw=_fmt(block["macro_dtw"]),
                l2=_fmt(block["macro_per_step_l2"]),
                xyz=_fmt(block["macro_xyz"]),
                direction=_fmt(block["macro_direction"]),
                grip=_fmt(block["macro_gripper"]),
                meters=_fmt(block["macro_physical_xyz_m"], 4),
                recovery=_fmt(block["macro_recovery"]),
                exact=_fmt(block["macro_exact_recall"]),
                tie=_fmt(block["macro_tie_recall"]),
                near=_fmt(block["macro_near_oracle"]),
            )
        )
    lines.extend(
        [
            "",
            "## Per-task DTW",
            "",
            "| Task | " + " | ".join(f"M={size}" for size in CANDIDATE_SIZES) + " | Global |",
            "|---|" + "|".join(["---:"] * (len(CANDIDATE_SIZES) + 1)) + "|",
        ]
    )
    for task_index, payload_task in enumerate(summary["by_m"]["1"]["per_task"]):
        cells = [_fmt(summary["by_m"][str(size)]["per_task"][task_index]["dtw"]) for size in CANDIDATE_SIZES]
        lines.append(
            f"| {payload_task['task']} | "
            + " | ".join(cells)
            + f" | {_fmt(summary['global_by_task'][task_index]['dtw'])} |"
        )
    lines.extend(["", "## Privileged signal reranking inside the top 20", ""])
    lines.append("| Signal | Held-out recovery | Held-out DTW |")
    lines.append("|---|---:|---:|")
    for name, block in summary["signals"].items():
        lines.append(
            f"| {name} | {_fmt(block['heldout_recovery_m20'])} | {_fmt(block['heldout_dtw_m20'])} |"
        )
    lines.extend(
        [
            "",
            f"Calibrated weights from the training episodes: `{json.dumps(stats_meta['lambdas'])}`.",
            f"Calibration recovery of those weights: {_fmt(stats_meta.get('calibration_recovery'))}.",
            "",
            "These numbers describe the memory bank. They do not say whether steering with the restricted oracle raises success.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def _write_figure(summary: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sizes = list(CANDIDATE_SIZES)
    dtw = [summary["by_m"][str(size)]["macro_dtw"] for size in sizes]
    recovery = [summary["by_m"][str(size)]["macro_recovery"] for size in sizes]
    figure, axes = plt.subplots(1, 2, figsize=(8.2, 3.4))
    axes[0].plot(sizes, dtw, marker="o")
    axes[0].axhline(summary["global_dtw"], color="0.4", linestyle="--", label="global oracle")
    axes[0].set_xlabel("Candidate set size")
    axes[0].set_ylabel("Five-step DTW")
    axes[0].set_title("Best candidate in the cosine shortlist")
    axes[0].legend(frameon=False)
    axes[1].plot(sizes, recovery, marker="o")
    axes[1].set_xlabel("Candidate set size")
    axes[1].set_ylabel("Oracle-distance recovery")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].set_title("Gap closed relative to the global oracle")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="*", default=list(DIAGNOSTIC_TASKS))
    parser.add_argument("--windows-per-episode", type=int, default=2)
    parser.add_argument("--block", type=int, default=4096)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    apply_default_env()
    out_dir = results_dir() / "cross_task_intent_retrieval" / "offline_coverage"
    out_dir.mkdir(parents=True, exist_ok=True)
    actions_np, cross_np, center, center_source = _load_banks()
    task_ids = [str(value) for value in actions_np["task_id"].tolist()]
    episode_ids = [str(value) for value in actions_np["episode_id"].tolist()]
    timesteps = [int(value) for value in actions_np["timestep"].tolist()]
    actions = torch.from_numpy(np.asarray(actions_np["action_chunk"], dtype=np.float32))
    embeddings = torch.nn.functional.normalize(torch.from_numpy(np.asarray(cross_np["z"], dtype=np.float32)), dim=-1)
    if center is not None:
        embeddings = apply_mean_center(embeddings, center)
    mean, std = _action_norm()
    payloads = []
    for task in args.tasks:
        path = out_dir / f"{task}.json"
        if path.exists() and not args.force:
            payloads.append(json.loads(path.read_text()))
            print(f"reuse {path}", flush=True)
            continue
        query_rows = select_query_rows(task_ids, episode_ids, timesteps, task, args.windows_per_episode)
        print(f"{task} queries {len(query_rows)}", flush=True)
        payload = analyze_task(
            task,
            query_rows,
            actions,
            embeddings,
            task_ids,
            episode_ids,
            mean,
            std,
            device=args.device,
            block=int(args.block),
        )
        path.write_text(json.dumps(payload) + "\n")
        payloads.append(payload)
    calibration = {}
    heldout = {}
    for payload in payloads:
        episodes = sorted({row["episode_id"] for row in payload["queries"]})
        cut = max(1, int(round(0.8 * len(episodes))))
        if cut >= len(episodes):
            cut = len(episodes) - 1
        calibration[payload["task"]] = set(episodes[:cut])
        heldout[payload["task"]] = set(episodes[cut:])
    stats = _fit_stats(payloads, calibration)
    chosen = _grid_lambdas(payloads, stats, calibration)
    summary = _summarize(payloads, stats, heldout, chosen["lambdas"])
    meta = {
        "center_source": center_source,
        "horizon": HORIZON,
        "candidate_sizes": list(CANDIDATE_SIZES),
        "near_oracle_abs": 0.02,
        "near_oracle_rel": 0.10,
        "stats": stats,
        "lambdas": chosen["lambdas"],
        "calibration_recovery": chosen["calibration_recovery"],
        "calibration_episodes": {task: sorted(values) for task, values in calibration.items()},
        "heldout_episodes": {task: sorted(values) for task, values in heldout.items()},
        "summary": summary,
    }
    (out_dir / "summary.json").write_text(json.dumps(meta) + "\n")
    report = reports_dir() / "cross_task_intent_retrieval" / "oracle_candidate_coverage.md"
    _write_report(summary, meta, report)
    try:
        _write_figure(summary, report.parent / "figures" / "oracle_coverage_vs_m.png")
    except Exception as exc:  # noqa: BLE001 - a missing plotting dependency should not drop the table
        print(f"figure skipped: {exc}", flush=True)
    print(f"wrote {report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
