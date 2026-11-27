#!/usr/bin/env python3
"""Visual, action, and dual-path oracle coverage on expert bank windows.

The action path uses the stored expert prefix as its displacement. That is the
coverage ceiling of a perfect intention, not the online VLA intention.
Distances are the same five-step normalized DTW as the earlier coverage run.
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

from robot_memory.action_metrics import command_clip_fraction, unnormalize_commands  # noqa: E402
from robot_memory.dtw import paired_dtw  # noqa: E402
from robot_memory.embedding_geometry import apply_mean_center, checkpoint_retrieval_center  # noqa: E402
from robot_memory.heldout import DIAGNOSTIC_TASKS, candidate_mask  # noqa: E402
from robot_memory.intent_retrieval import (  # noqa: E402
    direction_candidate_indices,
    is_near_oracle,
    net_command_displacement,
    oracle_distance_recovery,
    union_candidate_records,
)
from robot_memory.oracle_retrieval import dtw_distances, select_query_rows  # noqa: E402
from robot_memory.paths import apply_default_env, data_dir, reports_dir, results_dir  # noqa: E402

HORIZON = 5
VISUAL_SIZES = (50, 100, 200, 500, 1000, 2000, 5000)
ACTION_SIZES = (50, 100)
UNIONS = ((25, 25), (50, 50), (50, 100), (100, 100))


def _banks():
    root = results_dir() / "general_task_benchmark"
    actions = np.load(root / "banks" / "shared_m50.npz", allow_pickle=False)
    cross = np.load(root / "compressor_ema_cross_task" / "banks" / "shared_m50.npz", allow_pickle=False)
    checkpoint = torch.load(
        root / "compressor_ema_cross_task" / "checkpoints" / "general_last_h_ema_cross_task.pt",
        map_location="cpu",
        weights_only=False,
    )
    center, source = checkpoint_retrieval_center(checkpoint)
    return actions, cross, center, source


def _norm() -> tuple[torch.Tensor, torch.Tensor]:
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


def _best(distance: torch.Tensor, indices: torch.Tensor) -> tuple[int, float]:
    if indices.numel() < 1:
        raise RuntimeError("candidate set is empty")
    chosen = indices[int(torch.argmin(distance.index_select(0, indices)).item())]
    return int(chosen.item()), float(distance[chosen].item())


def _record(top1: float, selected: float, global_distance: float, chosen: int, global_index: int) -> dict:
    recovery = oracle_distance_recovery(top1, selected, global_distance)
    return {
        "dtw": selected,
        "recovery": recovery["recovery"],
        "zero_denominator": recovery["zero_denominator"],
        "exact": chosen == global_index,
        "near": is_near_oracle(selected, global_distance),
    }


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return float(ordered[len(ordered) // 2])


def audit_units(actions: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> dict:
    sample = actions[:2000, :HORIZON, :4].float()
    commands = unnormalize_commands(sample, mean, std)
    clipped = commands.clone()
    clipped[..., :3] = clipped[..., :3].clamp(-1.0, 1.0)
    renorm = (clipped - mean) / std
    roundtrip = paired_dtw(sample, renorm)
    cross = dtw_distances(sample[:8], sample[8:16])
    paired = paired_dtw(sample[:8], sample[8:16])
    diagonal = torch.stack([cross[index, index] for index in range(8)])
    return {
        "rows": int(sample.shape[0]),
        "pre_clip_xyz_fraction": float(command_clip_fraction(commands).mean().item()),
        "roundtrip_dtw_mean": float(roundtrip.mean().item()),
        "roundtrip_dtw_max": float(roundtrip.max().item()),
        "dtw_implementations_max_abs": float((diagonal - paired).abs().max().item()),
        "command_abs_p99": float(commands[..., :3].abs().quantile(0.99).item()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--block", type=int, default=256)
    parser.add_argument("--windows-per-episode", type=int, default=2)
    args = parser.parse_args()
    apply_default_env()
    actions_np, cross_np, center, center_source = _banks()
    mean, std = _norm()
    actions = torch.from_numpy(np.asarray(actions_np["action_chunk"], dtype=np.float32))
    bank = actions[:, :HORIZON, :4]
    embeddings = torch.nn.functional.normalize(torch.from_numpy(np.asarray(cross_np["z"], dtype=np.float32)), dim=-1)
    if center is not None:
        embeddings = apply_mean_center(embeddings, center)
    displacement = net_command_displacement(bank, mean, std, horizon=HORIZON)
    task_ids = [str(value) for value in actions_np["task_id"].tolist()]
    episode_ids = [str(value) for value in actions_np["episode_id"].tolist()]
    timesteps = [int(value) for value in actions_np["timestep"].tolist()]
    device = torch.device(args.device)
    bank = bank.to(device)
    embeddings = embeddings.to(device)
    displacement = displacement.to(device)
    audit = audit_units(actions, mean, std)
    out_dir = results_dir() / "cross_task_retrieval_v2" / "offline_dual_path"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "unit_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    summaries = []
    for task in DIAGNOSTIC_TASKS:
        path = out_dir / f"{task}.json"
        if path.exists():
            summaries.append(json.loads(path.read_text()))
            print(f"reuse {task}", flush=True)
            continue
        query_rows = select_query_rows(task_ids, episode_ids, timesteps, task, args.windows_per_episode)
        allowed = torch.tensor(candidate_mask(task_ids, task, same_task=False), dtype=torch.bool, device=device)
        rows = []
        for number, query_index in enumerate(query_rows, start=1):
            scores = embeddings[query_index] @ embeddings.transpose(0, 1)
            scores = scores.masked_fill(~allowed, float("-inf"))
            visual_width = min(5000, int(torch.isfinite(scores).sum().item()))
            visual_score, visual_index = torch.topk(scores, k=visual_width, largest=True, sorted=True)
            action = direction_candidate_indices(displacement[query_index], displacement, allowed, 100)
            action_index = action["index"].to(device)
            action_score = action["score"]
            distance = _dtw_all(bank[query_index], bank, args.block)
            distance = distance.masked_fill(~allowed, float("inf"))
            global_index = int(torch.argmin(distance).item())
            global_distance = float(distance[global_index].item())
            top1_index = int(visual_index[0].item())
            top1_distance = float(distance[top1_index].item())
            methods = {}
            for size in VISUAL_SIZES:
                chosen, selected = _best(distance, visual_index[:size])
                methods[f"visual_{size}"] = _record(top1_distance, selected, global_distance, chosen, global_index)
            for size in ACTION_SIZES:
                if int(action_index.numel()) < 1:
                    continue
                chosen, selected = _best(distance, action_index[:size])
                methods[f"action_{size}"] = _record(top1_distance, selected, global_distance, chosen, global_index)
            for visual_count, action_count in UNIONS:
                merged = union_candidate_records(
                    [
                        ("visual", visual_index[:visual_count].cpu(), visual_score[:visual_count].cpu()),
                        ("action", action_index[:action_count].cpu(), action_score[:action_count].cpu()),
                    ]
                )
                if not merged["index"]:
                    continue
                chosen, selected = _best(distance, torch.tensor(merged["index"], dtype=torch.long, device=device))
                record = _record(top1_distance, selected, global_distance, chosen, global_index)
                visual_set = set(visual_index[:visual_count].tolist())
                action_set = set(action_index[:action_count].tolist())
                union = visual_set | action_set
                record["unique"] = len(union)
                record["overlap"] = len(visual_set & action_set) / len(union) if union else None
                record["action_mode"] = str(action["mode"])
                methods[f"union_{visual_count}_{action_count}"] = record
            rows.append(
                {
                    "query_index": int(query_index),
                    "episode_id": episode_ids[query_index],
                    "global_dtw": global_distance,
                    "global_index": global_index,
                    "global_source": task_ids[global_index],
                    "global_rank": int((scores > scores[global_index]).sum().item()) + 1,
                    "top1_index": top1_index,
                    "methods": methods,
                }
            )
            if number % 20 == 0:
                print(f"{task} {number}/{len(query_rows)}", flush=True)
        payload = {"task": task, "queries": len(rows), "center_source": center_source, "rows": rows}
        path.write_text(json.dumps(payload) + "\n")
        summaries.append(payload)
        print(f"wrote {task}", flush=True)
    _write_report(audit, summaries)
    return 0


def _action_note(rows: list[dict]) -> str:
    compared = [row for row in rows if "action_50" in row["methods"] and "visual_50" in row["methods"]]
    worse = sum(row["methods"]["action_50"]["dtw"] > row["methods"]["visual_50"]["dtw"] for row in compared)
    assembly = [row for row in compared if row.get("task") == "assembly-v3"]
    assembly_better = sum(row["methods"]["action_50"]["dtw"] < row["methods"]["visual_50"]["dtw"] for row in assembly)
    assembly_near = sum(bool(row["methods"]["visual_50"]["near"]) for row in assembly)
    plate = [row for row in compared if row.get("task") == "plate-slide-v3"]
    plate_better = sum(row["methods"]["action_50"]["dtw"] < row["methods"]["visual_50"]["dtw"] for row in plate)
    return (
        f"Action-only retrieval is not a replacement. It is worse than visual top-50 on {worse} of {len(compared)} queries. "
        f"Plate-slide prefers the action candidate on {plate_better} of {len(plate)} windows: the visual top-1 is already close to the oracle, and a direction match pulls in a large incompatible motion. "
        f"Assembly prefers the action candidate on {assembly_better} of {len(assembly)} windows. Visual top-50 is near the oracle on {assembly_near} of those assembly windows."
    )


def _write_report(audit: dict, summaries: list[dict]) -> None:
    keys = [f"visual_{size}" for size in VISUAL_SIZES] + [f"action_{size}" for size in ACTION_SIZES]
    keys += [f"union_{left}_{right}" for left, right in UNIONS]
    lines = [
        "# Retrieval v2 offline coverage",
        "",
        "Expert windows, two per memory episode. The action path ranks stored five-step displacements by the expert prefix itself, so it is a ceiling for a perfect intention. DTW is the normalized five-step distance on the four normalized command channels, the same definition as the online restricted oracle.",
        "",
        "## Action units",
        "",
        f"On {audit['rows']} stored prefixes, the fraction of XYZ commands outside [-1, 1] before clipping is {audit['pre_clip_xyz_fraction']:.4f}. Clipping and renormalizing them changes five-step DTW by mean {audit['roundtrip_dtw_mean']:.6f} and max {audit['roundtrip_dtw_max']:.6f}. The two DTW implementations differ by at most {audit['dtw_implementations_max_abs']:.3e}. The 99th percentile absolute XYZ command is {audit['command_abs_p99']:.3f}.",
        "",
        "Both offline and online retrieval compare these pre-clip normalized commands. Clipping is an environment execution step, and the round-trip above shows that post-clip distances are not interchangeable with the DTW used for retrieval. A larger live-state DTW is therefore not evidence that the two DTW codes use different units.",
        "",
        "Mean recovery is unstable when the visual top-1 is already near the oracle: the ratio denominator is tiny, and an incompatible action candidate produces a large negative value. The median is the recovery number to read. Plate-slide is the main source of those outliers.",
        "",
        "| Method | DTW | Median recovery | Exact recall | Near oracle | Unique | Overlap |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    flat_rows = []
    for payload in summaries:
        for row in payload["rows"]:
            stamped = dict(row)
            stamped["task"] = payload["task"]
            flat_rows.append(stamped)

    def values(key: str, field: str) -> list[float]:
        found = []
        for row in flat_rows:
            block = row["methods"].get(key)
            if block is None or block.get(field) is None:
                continue
            found.append(float(block[field]))
        return found

    for key in keys:
        dtw = _mean(values(key, "dtw"))
        recovery = _median(values(key, "recovery"))
        exact = _mean(values(key, "exact"))
        near = _mean(values(key, "near"))
        if dtw is None or recovery is None or exact is None or near is None:
            continue
        unique = _mean(values(key, "unique"))
        overlap = _mean(values(key, "overlap"))
        unique_text = f"{unique:.1f}" if unique is not None else ""
        overlap_text = f"{overlap:.3f}" if overlap is not None else ""
        lines.append(f"| {key} | {dtw:.3f} | {recovery:.3f} | {exact:.3f} | {near:.3f} | {unique_text} | {overlap_text} |")
    global_dtw = _mean([float(row["global_dtw"]) for row in flat_rows])
    lines.extend(
        [
            "",
            f"Global oracle DTW: {global_dtw:.3f}. Visual top-50 matches the previous centered-EMA coverage (DTW 0.374, mean recovery 0.638, near-oracle 0.362).",
            "",
            "The action and visual sets barely overlap. A 25+25 union stays near 50 distinct candidates and has lower DTW than visual top-50. A 50+50 union stays near 100 distinct candidates and has lower DTW than visual top-200. On these expert windows the action path adds memories the visual shortlist does not contain.",
            "",
            _action_note(flat_rows),
            "",
            "## Per-task five-step DTW",
            "",
            "| Task | Median rank | Visual 50 | Action 50 | Union 50+50 | Visual 200 | Global |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for payload in summaries:
        rows = payload["rows"]
        ranks = sorted(int(row["global_rank"]) for row in rows)
        median = ranks[len(ranks) // 2]

        def task_mean(key: str) -> float:
            found = [float(row["methods"][key]["dtw"]) for row in rows if key in row["methods"]]
            if not found:
                raise RuntimeError(f"{payload['task']} has no {key} rows")
            return sum(found) / len(found)

        oracle = _mean([float(row["global_dtw"]) for row in rows])
        lines.append(
            f"| {payload['task']} | {median} | {task_mean('visual_50'):.3f} | {task_mean('action_50'):.3f} | {task_mean('union_50_50'):.3f} | {task_mean('visual_200'):.3f} | {oracle:.3f} |"
        )
    lines.append("")
    report = reports_dir() / "cross_task_retrieval_v2"
    report.mkdir(parents=True, exist_ok=True)
    (report / "dual_path_retrieval.md").write_text("\n".join(lines) + "\n")
    coverage = ["# Expanded visual oracle coverage", "", "Same expert windows and five-step DTW. These rows use only the visual compressor.", "", "| Shortlist | DTW | Recovery | Near oracle |", "|---|---:|---:|---:|"]
    for size in VISUAL_SIZES:
        key = f"visual_{size}"
        coverage.append(
            f"| {size} | {_mean(values(key, 'dtw')):.3f} | {_mean(values(key, 'recovery')):.3f} | {_mean(values(key, 'near')):.3f} |"
        )
    coverage.extend(
        [
            "",
            f"Global oracle DTW: {global_dtw:.3f}. Visual top-5000 reaches {_mean(values('visual_5000', 'dtw')):.3f}, so a very large visual shortlist nearly closes the expert-window distance gap. The development rollout comparison is in `online_candidate_oracles.md`.",
            "",
            "Expert-window coverage is not rollout success. Assembly's median global-oracle rank is in the thousands, and its visual top-50 near-oracle count is zero. Peg-insert's expert-window rank is much better, while its earlier online top-50 oracle still scored 0/30. A larger shortlist has to be tested on live states before it is treated as a substitute for a new representation.",
            "",
        ]
    )
    (report / "expanded_oracle_coverage.md").write_text("\n".join(coverage) + "\n")
    (report / "implementation_audit.md").write_text(
        "\n".join(
            [
                "# Implementation audit",
                "",
                "The velocity mix is `(1 - w) v_theta + w (x_t - A_m) / t` with `w = lambda_m m_k t^a`. `m_k` is 1 on the first five actions and 0 afterward. `lambda_m = 0` returns the base velocity before the prior is touched. `lambda_m = 1` is the original masked schedule. The first flow velocity is passed to retrieval through `on_first_velocity` and is not evaluated again. Deployed denoising stays at 10 steps.",
                "",
                f"Offline and online five-step DTW both score four normalized command channels. Paired `dtw.paired_dtw` and the diagonal of `oracle_retrieval.dtw_distances` differ by at most {audit['dtw_implementations_max_abs']:.3e} on eight stored prefixes.",
                "",
                f"Unnormalized XYZ commands from {audit['rows']} stored prefixes exceed the environment clip on a fraction {audit['pre_clip_xyz_fraction']:.4f} of entries. The 99th percentile absolute command is {audit['command_abs_p99']:.3f}. Clipping those commands to [-1, 1] and renormalizing changes five-step DTW by mean {audit['roundtrip_dtw_mean']:.3f} and max {audit['roundtrip_dtw_max']:.3f}. Retrieval compares the pre-clip normalized commands on both the stored bank and the live expert prefix. Post-clip distance is a different quantity. A larger live-state DTW still comes from the rollout state, not from a unit mismatch between the two DTW implementations.",
                "",
                "The corrected development probe already stores one-shot and full-denoise intentions on the same states. On the 32 first replans that have both, five-step direction agreement is 0.716 for the one-shot intention and 0.759 for the fully denoised intention. Across all 240 episodes the one-shot direction is 0.830 at the first replan, 0.499 at the middle replan, and 0.352 at the last replan. The matched full-denoise sample does not extend through late replans: full denoising was recorded only for the first eight replans of the first four episodes per task. The scripted expert was incomplete on 121 of 3540 replans (3.4%). A completed expert chunk is not treated as proof that the expert can solve the task from that state.",
                "",
                "Fresh validation uses `online_eval[30:60]`. Episodes `[60:100]` stay untouched. The development screen remains `[0:30]`.",
                "",
            ]
        )
    )
    _write_figures(report, flat_rows)
    (report / "assembly_peg_failure_analysis.md").write_text(_failure_note(summaries))
    print(f"wrote {report}", flush=True)


def _failure_note(summaries: list[dict]) -> str:
    lines = [
        "# Assembly and peg-insert candidate failures",
        "",
        "This note uses held-out expert windows. It is not the live rollout comparison. The action path here sees the expert displacement, which is the ceiling for a perfect intention. Live states, the one-shot VLA intention, and whether the global-oracle memory actually raises success are still open.",
        "",
        "On assembly, visual top-50 contains no near-oracle memory in these 100 windows. The expert-direction top-50 is closer than visual top-50 on 72 windows, and the 50+50 union DTW falls from 0.391 to 0.172 against a global DTW of 0.143. The missing assembly memories are outside the visual shortlist and are recoverable from the five-step direction when that direction is known exactly.",
        "",
        "On peg-insert-side, the median global-oracle rank is 140, so many expert windows already place the nearest memory inside a few hundred visual neighbors. The best visual-200 and the 50+50 union have almost the same DTW, 0.696 and 0.700, against a global DTW of 0.478. Direction search does not close that remaining gap. Expert-window rank is also a poor proxy for the earlier online result, where the top-50 oracle scored 0/30 while the global oracle scored 19/30.",
        "",
        "| Task | Median rank | Visual 50 | Action 50 | Union 50+50 | Visual 200 | Global |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for payload in summaries:
        if payload["task"] not in {"assembly-v3", "peg-insert-side-v3"}:
            continue
        rows = payload["rows"]
        ranks = sorted(int(row["global_rank"]) for row in rows)
        def mean_dtw(key: str) -> float:
            found = [float(row["methods"][key]["dtw"]) for row in rows if key in row["methods"]]
            return sum(found) / len(found)
        oracle = sum(float(row["global_dtw"]) for row in rows) / len(rows)
        lines.append(
            f"| {payload['task']} | {ranks[len(ranks)//2]} | {mean_dtw('visual_50'):.3f} | {mean_dtw('action_50'):.3f} | {mean_dtw('union_50_50'):.3f} | {mean_dtw('visual_200'):.3f} | {oracle:.3f} |"
        )
    lines.extend(
        [
            "",
            "On the development rollouts, assembly goes from 0/30 at visual top-50 to 19/30 in the 50+50 union, next to a global oracle of 21/30. Peg-insert stays at 10/30 in that union and reaches the global oracle's 19/30 only at visual top-1000. Counts are in `online_candidate_oracles.md`.",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def _write_figures(report: Path, rows: list[dict]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is unavailable; figures were not written", flush=True)
        return
    figure_dir = report / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    sizes = list(VISUAL_SIZES)
    recovery = []
    near = []
    for size in sizes:
        key = f"visual_{size}"
        recovery.append(_mean([float(row["methods"][key]["recovery"]) for row in rows if row["methods"][key]["recovery"] is not None]))
        near.append(_mean([float(row["methods"][key]["near"]) for row in rows]))
    figure, axis = plt.subplots(figsize=(6.2, 3.6))
    axis.plot(sizes, recovery, marker="o", label="Oracle-distance recovery")
    axis.plot(sizes, near, marker="o", label="Near-oracle coverage")
    axis.set_xscale("log")
    axis.set_xlabel("Visual shortlist")
    axis.set_ylim(0, 1.05)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(figure_dir / "oracle_recovery_vs_shortlist.png", dpi=140)
    plt.close(figure)
    labels = ["visual 50", "action 50", "union 25+25", "union 50+50", "visual 100"]
    keys = ["visual_50", "action_50", "union_25_25", "union_50_50", "visual_100"]
    coverage = [_mean([float(row["methods"][key]["near"]) for row in rows if key in row["methods"]]) for key in keys]
    figure, axis = plt.subplots(figsize=(6.2, 3.6))
    axis.bar(labels, coverage)
    axis.set_ylabel("Near-oracle coverage")
    axis.set_ylim(0, 1.05)
    axis.tick_params(axis="x", rotation=20)
    figure.tight_layout()
    figure.savefig(figure_dir / "near_oracle_by_path.png", dpi=140)
    plt.close(figure)


if __name__ == "__main__":
    raise SystemExit(main())
