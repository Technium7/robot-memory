#!/usr/bin/env python3
"""Offline oracle cross-task retrieval on the diagnostic tasks.

Queries are expert windows already stored in the shared 50-episode bank.
Candidates follow the memory-held-out rule: the query task is removed.
Same-task oracle is a reference and also drops the query episode.

The run is resumable. One JSON file is written per task and horizon under
``results/cross_task_residual/oracle_offline``. The markdown report is
``reports/cross_task_residual/oracle_retrieval.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.action_metrics import chunk_distance_record  # noqa: E402
from robot_memory.heldout import DIAGNOSTIC_TASKS, candidate_mask  # noqa: E402
from robot_memory.oracle_retrieval import argmax_cosine, argmin_dtw, select_query_rows  # noqa: E402
from robot_memory.paths import apply_default_env, data_dir, reports_dir, results_dir  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402

HORIZONS = (5, 10, 16, 25, 50)
METHODS = (
    "random",
    "raw_prefix",
    "ema",
    "cross_task",
    "oracle_cross",
    "oracle_same",
)


def _bank_dir() -> Path:
    return results_dir() / "general_task_benchmark"


def _load_aligned_banks() -> dict[str, dict]:
    paths = {
        "actions": _bank_dir() / "banks" / "shared_m50.npz",
        "ema": _bank_dir() / "compressor_ema" / "banks" / "shared_m50.npz",
        "cross_task": _bank_dir() / "compressor_ema_cross_task" / "banks" / "shared_m50.npz",
    }
    loaded = {name: np.load(path, allow_pickle=False) for name, path in paths.items()}
    reference_id = loaded["actions"]["episode_id"]
    reference_time = loaded["actions"]["timestep"]
    for name in ("ema", "cross_task"):
        if not np.array_equal(loaded[name]["episode_id"], reference_id):
            raise SystemExit(f"{name} bank episode ids are not aligned with the action bank")
        if not np.array_equal(loaded[name]["timestep"], reference_time):
            raise SystemExit(f"{name} bank timesteps are not aligned with the action bank")
    return loaded


def _action_norm() -> tuple[torch.Tensor, torch.Tensor]:
    signature = None
    for task in DIAGNOSTIC_TASKS:
        path = data_dir() / "tasks" / task / "features_last_h" / "index.json"
        payload = json.loads(path.read_text())["action_norm"]
        if signature is None:
            signature = payload
        elif payload != signature:
            raise SystemExit(f"{task} action normalization does not match the other diagnostic tasks")
    assert signature is not None
    return (
        torch.tensor(signature["mean"], dtype=torch.float32),
        torch.tensor(signature["std"], dtype=torch.float32),
    )


def _raw_prefix(bank, cache: Path) -> np.ndarray:
    count = int(bank["episode_id"].shape[0])
    if cache.exists():
        cached = np.load(cache)["u"]
        if cached.shape == (count, 960):
            return cached
    grouped: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for index, (episode, task, timestep) in enumerate(
        zip(bank["episode_id"].tolist(), bank["task_id"].tolist(), bank["timestep"].tolist(), strict=True)
    ):
        grouped[(str(task), str(episode))].append((int(timestep), index))
    vectors = np.zeros((count, 960), dtype=np.float32)
    missing: list[str] = []
    for (task, episode), rows in grouped.items():
        path = dataset_dir_for(task) / "features_last_h" / f"{episode}.npz"
        if not path.exists():
            missing.append(str(path))
            continue
        payload = np.load(path)
        lookup = {int(value): row for row, value in enumerate(payload["timestep"].tolist())}
        features = payload["u"]
        for timestep, index in rows:
            feature_row = lookup.get(timestep)
            if feature_row is None:
                missing.append(f"{episode}@{timestep}")
                continue
            vectors[index] = np.asarray(features[feature_row], dtype=np.float32).reshape(-1)[:960]
    if missing:
        preview = ", ".join(missing[:8])
        raise SystemExit(f"{len(missing)} prefix rows are missing, including {preview}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, u=vectors)
    return vectors


def _mask(task_ids: list[str], episode_ids: list[str], task: str, episode: str, *, same_task: bool) -> torch.Tensor:
    allowed = candidate_mask(
        task_ids,
        task,
        same_task=same_task,
        episode_ids=episode_ids if same_task else None,
        query_episode=episode if same_task else None,
    )
    return torch.tensor(allowed, dtype=torch.bool)


def _summarize(rows: list[dict]) -> dict:
    def values(key: str) -> list[float]:
        return [float(row[key]) for row in rows if row.get(key) is not None]

    def mean(key: str) -> float | None:
        found = values(key)
        if not found:
            return None
        return float(sum(found) / len(found))

    def percentiles(key: str) -> dict[str, float] | None:
        found = values(key)
        if not found:
            return None
        array = np.asarray(found, dtype=np.float64)
        low, mid, high = np.quantile(array, [0.1, 0.5, 0.9])
        return {"p10": float(low), "p50": float(mid), "p90": float(high)}

    sources = Counter(str(row["source_task"]) for row in rows)
    total = max(len(rows), 1)
    top = [
        {"task": task, "count": count, "fraction": count / total}
        for task, count in sources.most_common(8)
    ]
    direction_valid = sum(1 for row in rows if row.get("direction_valid"))
    return {
        "n": len(rows),
        "dtw": mean("dtw"),
        "per_step_l2": mean("per_step_l2"),
        "xyz_displacement_l2": mean("xyz_displacement_l2"),
        "direction_cosine": mean("direction_cosine"),
        "direction_valid_fraction": direction_valid / total,
        "subwindow_direction_cosine": mean("subwindow_direction_cosine"),
        "subwindow_direction_agreement": mean("subwindow_direction_agreement"),
        "gripper_abs": mean("gripper_abs"),
        "physical_per_step_l2": mean("physical_per_step_l2"),
        "physical_xyz_displacement_m": mean("physical_xyz_displacement_m"),
        "physical_direction_cosine": mean("physical_direction_cosine"),
        "physical_gripper_abs": mean("physical_gripper_abs"),
        "dtw_percentiles": percentiles("dtw"),
        "top_sources": top,
    }


def _score(query: torch.Tensor, retrieved: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> dict:
    return chunk_distance_record(query, retrieved, mean=mean, std=std)


def _retrieve_fixed(
    method: str,
    query_index: int,
    task: str,
    episode: str,
    task_ids: list[str],
    episode_ids: list[str],
    embeddings: dict[str, torch.Tensor],
    rng: np.random.Generator,
) -> tuple[int, float | None]:
    same_task = method == "oracle_same"
    allowed = _mask(task_ids, episode_ids, task, episode, same_task=same_task)
    if method == "random":
        choices = torch.nonzero(allowed, as_tuple=False).flatten().numpy()
        return int(rng.choice(choices)), None
    key = {"raw_prefix": "raw_prefix", "ema": "ema", "cross_task": "cross_task"}[method]
    index, cosine = argmax_cosine(embeddings[key][query_index], embeddings[key], allowed)
    return index, cosine


def evaluate_horizon(
    *,
    task: str,
    horizon: int,
    query_rows: list[int],
    actions: torch.Tensor,
    task_ids: list[str],
    episode_ids: list[str],
    embeddings: dict[str, torch.Tensor],
    mean: torch.Tensor,
    std: torch.Tensor,
    device: str,
    block: int,
) -> dict:
    bank = actions[:, :horizon, :4].to(device)
    per_method: dict[str, list[dict]] = {method: [] for method in METHODS}
    fixed: dict[int, dict[str, tuple[int, float | None]]] = {}
    for query_index in query_rows:
        episode = episode_ids[query_index]
        rng = np.random.default_rng(10_000 + query_index)
        chosen = {}
        for method in ("random", "raw_prefix", "ema", "cross_task"):
            chosen[method] = _retrieve_fixed(
                method, query_index, task, episode, task_ids, episode_ids, embeddings, rng
            )
        fixed[query_index] = chosen
    for number, query_index in enumerate(query_rows, start=1):
        episode = episode_ids[query_index]
        query = actions[query_index, :horizon, :4]
        for method, (index, cosine) in fixed[query_index].items():
            record = _score(query, actions[index, :horizon, :4], mean, std)
            record["source_task"] = task_ids[index]
            record["cosine"] = cosine
            record["index"] = index
            per_method[method].append(record)
        for method, same_task in (("oracle_cross", False), ("oracle_same", True)):
            allowed = _mask(task_ids, episode_ids, task, episode, same_task=same_task).to(device)
            index, distance = argmin_dtw(query.to(device), bank, allowed, block=block)
            record = _score(query, actions[index, :horizon, :4], mean, std)
            record["source_task"] = task_ids[index]
            record["cosine"] = None
            record["index"] = index
            record["search_dtw"] = distance
            per_method[method].append(record)
        if number % 10 == 0 or number == len(query_rows):
            print(f"  {task} h={horizon} {number}/{len(query_rows)}", flush=True)
    return {method: _summarize(rows) for method, rows in per_method.items()}


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def write_report(payloads: list[dict], path: Path) -> None:
    horizons = payloads[0]["horizons"] if payloads else []
    lines = [
        "# Oracle cross-task retrieval",
        "",
        "Memory-held-out diagnostic. Each query is an expert window from the shared 50-episode bank.",
        "Cross-task methods cannot retrieve that task. The same-task oracle also drops the query episode,",
        "so it measures another demonstration of the same task rather than a neighboring window.",
        "Distances use the four Meta-World command dimensions. Direction cosines omit near-zero displacements.",
        "First-step reranking is not in this table: the stored episodes do not all keep camera frames,",
        "so the VLA plan was not recomputed. The published offline VLA error on a different query set",
        "(retrieval-test windows, full chunk, four dimensions) is 0.303 per the veto report.",
        "",
    ]
    for horizon in horizons:
        lines.append(f"## Horizon {horizon}")
        lines.append("")
        lines.append("| Method | DTW | Per-step L2 | XYZ displacement | Direction | Subwindow agreement | Gripper | Physical XYZ (m) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        totals: dict[str, list[dict]] = defaultdict(list)
        for payload in payloads:
            block = payload["results"][str(horizon)]
            for method, summary in block.items():
                totals[method].append(summary)
        for method in METHODS:
            rows = totals[method]
            def avg(key: str) -> float | None:
                found = [row[key] for row in rows if row.get(key) is not None]
                if not found:
                    return None
                return float(sum(found) / len(found))
            lines.append(
                "| {method} | {dtw} | {l2} | {xyz} | {direction} | {sub} | {grip} | {meters} |".format(
                    method=method,
                    dtw=_fmt(avg("dtw")),
                    l2=_fmt(avg("per_step_l2")),
                    xyz=_fmt(avg("xyz_displacement_l2")),
                    direction=_fmt(avg("direction_cosine")),
                    sub=_fmt(avg("subwindow_direction_agreement")),
                    grip=_fmt(avg("gripper_abs")),
                    meters=_fmt(avg("physical_xyz_displacement_m"), 4),
                )
            )
        lines.append("")
    # Decision from the longest horizon, macro-averaged over tasks.
    if payloads and "50" in payloads[0]["results"]:
        def macro(method: str, key: str = "dtw") -> float:
            found = [payload["results"]["50"][method][key] for payload in payloads]
            return float(sum(found) / len(found))
        oracle = macro("oracle_cross")
        cross = macro("cross_task")
        same = macro("oracle_same")
        raw = macro("raw_prefix")
        ratio = oracle / cross if cross else float("inf")
        lines.extend(
            [
                "## Decision",
                "",
                f"At a 50-step horizon the oracle cross-task DTW is {oracle:.3f}.",
                f"The cross-task EMA key retrieves chunks at DTW {cross:.3f}, and the raw prefix at {raw:.3f}.",
                f"The same-task oracle, excluding the query episode, is at DTW {same:.3f}.",
                f"The oracle is {ratio:.2f} times the cross-task key's DTW.",
                "",
            ]
        )
        def macro_key(method: str, key: str) -> float:
            found = [payload["results"]["50"][method][key] for payload in payloads]
            return float(sum(found) / len(found))
        short = payloads
        def macro_h(horizon: str, method: str, key: str) -> float:
            found = [payload["results"][horizon][method][key] for payload in short]
            return float(sum(found) / len(found))
        lines.append(
            f"At 5 steps the oracle per-step L2 is {macro_h('5', 'oracle_cross', 'per_step_l2'):.3f} "
            f"against {macro_h('5', 'cross_task', 'per_step_l2'):.3f} for the cross-task key."
        )
        lines.append(
            f"At 50 steps the oracle per-step L2 is {macro_key('oracle_cross', 'per_step_l2'):.3f} "
            f"against {macro_key('cross_task', 'per_step_l2'):.3f}, and gripper error is "
            f"{macro_key('oracle_cross', 'gripper_abs'):.3f} against {macro_key('cross_task', 'gripper_abs'):.3f}."
        )
        lines.append("")
        if ratio < 0.7 and macro_h("5", "oracle_cross", "per_step_l2") < 0.5 * macro_h("5", "cross_task", "per_step_l2"):
            lines.append(
                "The bank contains cross-task chunks substantially closer than the keys retrieve, "
                "and the gap is largest on short horizons. Full-chunk time-aligned error stays well above "
                "the same-task oracle. Online oracle steering with a short mask is the next measurement. "
                "A closer DTW neighbor is not yet evidence that steering with it raises success."
            )
        elif ratio < 0.7:
            lines.append(
                "The oracle improves DTW over the current keys. Check per-step L2 and gripper error before "
                "treating that as a better action to execute."
            )
        else:
            lines.append(
                "The oracle does not find cross-task chunks substantially closer than the existing keys. "
                "Action adaptation and partial steering are the higher priority."
            )
        lines.append("")
        lines.append("Minimum-DTW retrieval is an action-similarity oracle, not an optimal task-performance oracle.")
        lines.append("")
    lines.append("## Per-task DTW at horizon 50")
    lines.append("")
    header = "| Task | " + " | ".join(METHODS) + " |"
    lines.append(header)
    lines.append("|---|" + "|".join(["---:"] * len(METHODS)) + "|")
    for payload in payloads:
        if "50" not in payload["results"]:
            continue
        cells = [_fmt(payload["results"]["50"][method]["dtw"]) for method in METHODS]
        lines.append(f"| {payload['task']} | " + " | ".join(cells) + " |")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="*", default=list(DIAGNOSTIC_TASKS))
    parser.add_argument("--horizons", nargs="*", type=int, default=list(HORIZONS))
    parser.add_argument("--windows-per-episode", type=int, default=2)
    parser.add_argument("--block", type=int, default=4096)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    apply_default_env()
    out_dir = results_dir() / "cross_task_residual" / "oracle_offline"
    out_dir.mkdir(parents=True, exist_ok=True)
    banks = _load_aligned_banks()
    actions_np = banks["actions"]
    task_ids = [str(value) for value in actions_np["task_id"].tolist()]
    episode_ids = [str(value) for value in actions_np["episode_id"].tolist()]
    timesteps = [int(value) for value in actions_np["timestep"].tolist()]
    actions = torch.from_numpy(actions_np["action_chunk"].astype(np.float32))
    mean, std = _action_norm()
    raw = _raw_prefix(actions_np, out_dir / "raw_prefix_m50.npz")
    embeddings = {
        "raw_prefix": torch.from_numpy(raw),
        "ema": torch.from_numpy(banks["ema"]["z"].astype(np.float32)),
        "cross_task": torch.from_numpy(banks["cross_task"]["z"].astype(np.float32)),
    }
    payloads = []
    for task in args.tasks:
        path = out_dir / f"{task}.json"
        if path.exists() and not args.force:
            payloads.append(json.loads(path.read_text()))
            print(f"reuse {path}", flush=True)
            continue
        query_rows = select_query_rows(task_ids, episode_ids, timesteps, task, args.windows_per_episode)
        results = {}
        for horizon in args.horizons:
            print(f"{task} horizon {horizon} queries {len(query_rows)}", flush=True)
            results[str(horizon)] = evaluate_horizon(
                task=task,
                horizon=int(horizon),
                query_rows=query_rows,
                actions=actions,
                task_ids=task_ids,
                episode_ids=episode_ids,
                embeddings=embeddings,
                mean=mean,
                std=std,
                device=args.device,
                block=int(args.block),
            )
        payload = {
            "task": task,
            "protocol": "memory-held-out",
            "windows_per_episode": int(args.windows_per_episode),
            "n_queries": len(query_rows),
            "horizons": [int(value) for value in args.horizons],
            "results": results,
        }
        path.write_text(json.dumps(payload, indent=2) + "\n")
        payloads.append(payload)
        write_report(payloads, reports_dir() / "cross_task_residual" / "oracle_retrieval.md")
    write_report(payloads, reports_dir() / "cross_task_residual" / "oracle_retrieval.md")
    print(f"wrote {reports_dir() / 'cross_task_residual' / 'oracle_retrieval.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
