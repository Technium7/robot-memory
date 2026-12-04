#!/usr/bin/env python3
"""Train the same shortlist scorer on expert, rollout, and mixed queries.

S0 is the published checkpoint and is not retrained. S1 replaces its cached
prediction with the deployment one-shot on the same windows. S2 uses unsteered
VLA replans and live expert labels. S2H keeps only the high-confidence labels.
S3 mixes S1 and S2 evenly. Architecture, loss, shortlist, and epoch budget
match the published selector.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.embedding_geometry import apply_mean_center, checkpoint_retrieval_center  # noqa: E402
from robot_memory.heldout import DIAGNOSTIC_TASKS  # noqa: E402
from robot_memory.intent_retrieval import prefix_signals  # noqa: E402
from robot_memory.memory_bank import load_bank  # noqa: E402
from robot_memory.oracle_retrieval import dtw_distances  # noqa: E402
from robot_memory.oracle_selector import CandidateScorer, selector_features  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.rollout_state import (  # noqa: E402
    LABEL_STEPS,
    QUERIES_PER_TASK,
    SELECTOR_MEAN,
    SELECTOR_SEEDS,
    SELECTOR_STD,
    VAL_WINDOWS,
    aggregate_metrics,
    intention_stationary,
    phase_name,
    ranking_metrics,
    stratified_take,
)
from robot_memory.train_loop import set_seed  # noqa: E402

METHODS = ("S1", "S2", "S2H", "S3")


def _root() -> Path:
    return results_dir() / "rollout_state_retrieval"


def _mean_std() -> tuple[torch.Tensor, torch.Tensor]:
    path = _root() / "normalizer.json"
    if path.exists():
        payload = json.loads(path.read_text())
        return torch.tensor(payload["mean"], dtype=torch.float32), torch.tensor(payload["std"], dtype=torch.float32)
    return torch.tensor(SELECTOR_MEAN, dtype=torch.float32), torch.tensor(SELECTOR_STD, dtype=torch.float32)


def _pool(device: str) -> dict:
    rows = torch.load(
        results_dir() / "cross_task_residual" / "action_conditioned" / "rows.pt",
        map_location="cpu",
        weights_only=False,
    )
    checkpoint = torch.load(
        results_dir()
        / "general_task_benchmark"
        / "compressor_ema_cross_task"
        / "checkpoints"
        / "general_last_h_ema_cross_task.pt",
        map_location="cpu",
        weights_only=False,
    )
    center, center_source = checkpoint_retrieval_center(checkpoint)
    bank = load_bank(results_dir() / "general_task_benchmark" / "compressor_ema_cross_task" / "banks" / "shared_m50.npz")
    if bank["episode_id"] != rows["episode_id"] or bank["task_id"] != rows["task_id"]:
        raise SystemExit("frozen embeddings are not aligned with the cached rows")
    raw = torch.nn.functional.normalize(bank["z"].float(), dim=-1)
    embeddings = raw if center is None else apply_mean_center(raw, center)
    diagnostic = set(DIAGNOSTIC_TASKS)
    pool = [index for index, task in enumerate(rows["task_id"]) if task not in diagnostic]
    return {
        "rows": rows,
        "z_raw": raw,
        "z": embeddings,
        "center": center,
        "center_source": center_source,
        "pool": pool,
        "pool_z": embeddings[pool].to(device),
        "pool_task": [rows["task_id"][index] for index in pool],
        "pool_episode": [rows["episode_id"][index] for index in pool],
        "device": device,
    }


def _center_rows(vectors: np.ndarray, center: torch.Tensor | None) -> torch.Tensor:
    values = torch.nn.functional.normalize(torch.as_tensor(vectors, dtype=torch.float32), dim=-1)
    if center is None:
        return values
    return apply_mean_center(values, center)


def _featurize(queries: list[dict], pool: dict, mean: torch.Tensor, std: torch.Tensor) -> list[dict]:
    device = pool["device"]
    pool_z = pool["pool_z"]
    items = []
    for start in range(0, len(queries), 32):
        batch = queries[start : start + 32]
        centered = _center_rows(np.stack([row["z"] for row in batch]), pool["center"]).to(device)
        scores = centered @ pool_z.transpose(0, 1)
        for row_index, query in enumerate(batch):
            allowed = torch.tensor(
                [
                    task != query["task"] and episode != query["episode_id"]
                    for task, episode in zip(pool["pool_task"], pool["pool_episode"], strict=True)
                ],
                dtype=torch.bool,
                device=device,
            )
            if int(allowed.sum().item()) < 1:
                continue
            ranking = scores[row_index].masked_fill(~allowed, float("-inf"))
            local = torch.topk(ranking, k=min(50, int(allowed.sum().item())), largest=True).indices
            candidate_ids = [pool["pool"][int(item)] for item in local.tolist()]
            cosine = ranking[local].detach().cpu()
            intention = torch.as_tensor(query["intention"], dtype=torch.float32)
            label = torch.as_tensor(query["label"], dtype=torch.float32)
            candidate_actions = pool["rows"]["expert"][candidate_ids]
            signals = prefix_signals(intention, candidate_actions, mean, std, horizon=LABEL_STEPS)
            expert_signals = prefix_signals(label, candidate_actions, mean, std, horizon=LABEL_STEPS)
            left = label[:LABEL_STEPS].unsqueeze(0).to(device)
            right = pool["rows"]["expert"][candidate_ids, :LABEL_STEPS].to(device)
            distance = dtw_distances(left, right).reshape(-1).detach().cpu()
            items.append(
                {
                    "features": selector_features(cosine, signals).detach().cpu(),
                    "distances": distance,
                    "expert_direction": torch.nan_to_num(expert_signals["direction"].float(), nan=0.0).detach().cpu(),
                    "expert_l2": expert_signals["l2"].detach().cpu(),
                    "expert_gripper": expert_signals["gripper"].detach().cpu(),
                    "split": query["split"],
                    "task": query["task"],
                    "phase": query["phase"],
                    "bank_query": bool(query["bank_query"]),
                }
            )
        print(f"shortlist {min(start + 32, len(queries))}/{len(queries)}", flush=True)
    if len(items) < 8:
        raise SystemExit("shortlist cache is too small")
    return items


def _load_rollouts(mode: str, mean: torch.Tensor, std: torch.Tensor, bank_tasks: set[str]) -> list[dict]:
    root = _root() / mode
    if not root.exists():
        return []
    queries = []
    for task_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        summary = task_dir / "episodes.jsonl"
        if not summary.exists():
            continue
        for line in summary.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            path = task_dir / f"{row['episode_id']}.npz"
            if not path.exists():
                continue
            data = np.load(path, allow_pickle=True)
            count = int(data["one_shot"].shape[0])
            for index in range(count):
                confidence = str(data["confidence"][index])
                if confidence == "invalid":
                    continue
                label = np.asarray(data["raw_norm"][index], dtype=np.float32)
                intention = np.asarray(data["one_shot"][index], dtype=np.float32)
                if not np.isfinite(label).all() or not np.isfinite(intention[:LABEL_STEPS]).all():
                    continue
                queries.append(
                    {
                        "task": str(row["task"]),
                        "episode_id": str(row["episode_id"]),
                        "split": str(row["split"]),
                        "phase": phase_name(index, count),
                        "success": bool(row["success"]),
                        "confidence": confidence,
                        "stationary": intention_stationary(intention, mean.tolist(), std.tolist()),
                        "z": np.asarray(data["z"][index], dtype=np.float32),
                        "intention": intention,
                        "label": label,
                        "bank_query": str(row["task"]) in bank_tasks,
                    }
                )
    return queries


def _load_oneshots(pool: dict, mean: torch.Tensor, std: torch.Tensor) -> tuple[list[dict], list[dict]]:
    """Return one-shot queries and the same windows with the cached prediction."""
    directory = _root() / "expert_oneshot"
    if not directory.exists():
        raise SystemExit(f"missing expert one-shots in {directory}")
    rows = pool["rows"]
    oneshot = []
    cached = []
    compared = []
    for path in sorted(directory.glob("*.npz")):
        data = np.load(path, allow_pickle=True)
        for index in range(int(data["one_shot"].shape[0])):
            row_index = int(data["row_index"][index])
            intention = np.asarray(data["one_shot"][index], dtype=np.float32)
            if row_index >= 0:
                label = rows["expert"][row_index, :INTENTION_STEPS_LOCAL].numpy()
                embedding = pool["z_raw"][row_index].numpy()
                predicted = rows["predicted"][row_index].numpy()
                compared.append(float(np.mean((intention - predicted) ** 2)))
                bank_query = True
                task = str(rows["task_id"][row_index])
                episode_id = str(rows["episode_id"][row_index])
            else:
                label = np.asarray(data["expert"][index], dtype=np.float32)
                embedding = np.asarray(data["z"][index], dtype=np.float32)
                predicted = None
                bank_query = False
                task = path.stem
                episode_id = str(data["episode_id"][index])
            if not np.isfinite(label[:LABEL_STEPS]).all() or not np.isfinite(intention[:LABEL_STEPS]).all():
                continue
            common = {
                "task": task,
                "episode_id": episode_id,
                "split": str(data["split"][index]),
                "phase": str(data["phase"][index]),
                "success": bool(data["demo_success"][index]),
                "confidence": "high",
                "stationary": intention_stationary(intention, mean.tolist(), std.tolist()),
                "z": np.asarray(embedding, dtype=np.float32),
                "label": label,
                "bank_query": bank_query,
            }
            oneshot.append({**common, "intention": intention})
            if predicted is not None:
                cached.append({**common, "intention": np.asarray(predicted, dtype=np.float32), "stationary": intention_stationary(predicted, mean.tolist(), std.tolist())})
    if compared:
        (_root() / "oneshot_gap.json").write_text(
            json.dumps({"queries": len(compared), "mean_squared_error": float(np.mean(compared))}, indent=2) + "\n"
        )
    return oneshot, cached


INTENTION_STEPS_LOCAL = 16


def _sample(queries: list[dict], train_count: int, val_count: int, seed: int, *, confidence: set[str] | None = None) -> list[dict]:
    rng = np.random.default_rng(seed)
    grouped: dict[tuple[str, str], list[dict]] = {}
    for query in queries:
        if confidence is not None and query["confidence"] not in confidence:
            continue
        grouped.setdefault((query["task"], query["split"]), []).append(query)
    chosen = []
    for task in sorted({query["task"] for query in queries}):
        for split, count in (("train", train_count), ("val", val_count)):
            rows = grouped.get((task, split), [])
            if rows:
                chosen.extend(stratified_take(rows, count, rng))
    return chosen


def _mix(expert: list[dict], rollout: list[dict], seed: int) -> list[dict]:
    half_train = QUERIES_PER_TASK // 2
    half_val = VAL_WINDOWS // 2
    left = _sample(expert, half_train, half_val, seed)
    right = _sample(rollout, half_train, half_val, seed + 1)
    return left + right


def _train(items: list[dict], seed: int, epochs: int, path: Path) -> dict:
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("complete"):
            print(f"reuse {path} val_recall={payload.get('val_recall')}", flush=True)
            return payload
    train = [item for item in items if item["split"] == "train"]
    val = [item for item in items if item["split"] == "val"]
    if len(train) < 8 or len(val) < 8:
        raise SystemExit(f"selector split is too small: train {len(train)} val {len(val)}")
    tau = float(torch.cat([item["distances"].reshape(-1) for item in train]).median().clamp_min(1e-4).item())
    set_seed(seed)
    scorer = CandidateScorer(width=int(train[0]["features"].shape[-1]))
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=1e-3, weight_decay=1e-4)
    generator = np.random.default_rng(seed)
    best = -1.0
    best_state = None
    history = []

    def recall(pairs: list[dict]) -> tuple[float, float]:
        hits = 0
        selected = 0.0
        with torch.inference_mode():
            for item in pairs:
                score = scorer(item["features"])
                pick = int(torch.argmax(score).item())
                oracle = int(torch.argmin(item["distances"]).item())
                hits += int(pick == oracle)
                selected += float(item["distances"][pick].item())
        return hits / len(pairs), selected / len(pairs)

    for epoch in range(epochs):
        order = generator.permutation(len(train))
        scorer.train()
        losses = []
        for index in order:
            item = train[int(index)]
            target = torch.softmax(-item["distances"].float() / tau, dim=0)
            log_prob = torch.log_softmax(scorer(item["features"]), dim=0)
            loss = -(target * log_prob).sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        scorer.eval()
        val_recall, val_dtw = recall(val)
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_recall": val_recall, "val_dtw": val_dtw})
        print(f"seed {seed} epoch {epoch} loss {history[-1]['loss']:.4f} recall {val_recall:.3f} dtw {val_dtw:.4f}", flush=True)
        if val_recall > best + 1e-4:
            best = val_recall
            best_state = {key: value.detach().cpu().clone() for key, value in scorer.state_dict().items()}
    if best_state is None:
        raise SystemExit("selector training produced no checkpoint")
    scorer.load_state_dict(best_state)
    val_recall, val_dtw = recall(val)
    payload = {
        "complete": True,
        "state_dict": best_state,
        "width": int(train[0]["features"].shape[-1]),
        "tau_a": tau,
        "seed": int(seed),
        "val_recall": val_recall,
        "val_dtw": val_dtw,
        "train_queries": len(train),
        "val_queries": len(val),
        "history": history,
        "excluded_tasks": list(DIAGNOSTIC_TASKS),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    print(f"wrote {path} val_recall={val_recall:.3f} val_dtw={val_dtw:.4f} tau={tau:.4f}", flush=True)
    return payload


def _load_scorer(path: Path) -> CandidateScorer:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    scorer = CandidateScorer(width=int(payload["width"]))
    scorer.load_state_dict(payload["state_dict"])
    scorer.eval()
    return scorer


def _evaluate(scorer: CandidateScorer | None, items: list[dict]) -> dict:
    val = [item for item in items if item["split"] == "val"]
    if not val:
        return {}
    rows = []
    phases: dict[str, list[dict]] = {}
    with torch.inference_mode():
        for item in val:
            if scorer is None:
                scores = item["features"][:, 1].numpy()
            else:
                scores = scorer(item["features"]).detach().numpy()
            metrics = ranking_metrics(scores, item["distances"].numpy())
            pick = int(np.argmax(scores))
            metrics["expert_direction"] = float(item["expert_direction"][pick].item())
            metrics["expert_l2"] = float(item["expert_l2"][pick].item())
            metrics["expert_gripper"] = float(item["expert_gripper"][pick].item())
            rows.append(metrics)
            phases.setdefault(item["phase"], []).append(metrics)
    summary = aggregate_metrics(rows)
    summary["n"] = float(len(rows))
    summary["by_phase"] = {phase: {**aggregate_metrics(group), "n": float(len(group))} for phase, group in sorted(phases.items())}
    bank_rows = [metrics for item, metrics in zip(val, rows, strict=True) if item["bank_query"]]
    if bank_rows:
        summary["bank_source"] = {**aggregate_metrics(bank_rows), "n": float(len(bank_rows))}
    return summary


def _caches(pool: dict, mean: torch.Tensor, std: torch.Tensor) -> dict[str, list[dict]]:
    cache_path = _root() / "selector" / "caches.pt"
    if cache_path.exists():
        print(f"reuse {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)
    bank_tasks = {task for task in pool["rows"]["task_id"] if task not in DIAGNOSTIC_TASKS}
    oneshot, cached = _load_oneshots(pool, mean, std)
    rollout = _load_rollouts("unsteered", mean, std, bank_tasks)
    steered = _load_rollouts("steered", mean, std, bank_tasks)
    s2 = _sample(rollout, QUERIES_PER_TASK, VAL_WINDOWS, 0)
    s2h = _sample(rollout, QUERIES_PER_TASK, VAL_WINDOWS, 1, confidence={"high"})
    s3 = _mix(oneshot, rollout, 2)

    def _ready(queries: list[dict]) -> list[dict]:
        if len(queries) < 8:
            print(f"skip shortlist for {len(queries)} queries", flush=True)
            return []
        return _featurize(queries, pool, mean, std)

    built = {
        "expert_cached": _ready(cached),
        "expert_oneshot": _ready(oneshot),
        "S1": [],
        "S2": _ready(s2),
        "S2H": _ready(s2h),
        "S3": _ready(s3),
        "steered_val": _ready([{**row, "split": "val"} for row in steered]) if steered else [],
    }
    built["S1"] = built["expert_oneshot"]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(built, cache_path)
    counts = {name: {"train": sum(item["split"] == "train" for item in items), "val": sum(item["split"] == "val" for item in items)} for name, items in built.items()}
    (_root() / "selector" / "cache_counts.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts), flush=True)
    return built


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    apply_default_env()
    mean, std = _mean_std()
    pool = _pool(args.device)
    caches = _caches(pool, mean, std)
    trained = {}
    best = {}
    for method in METHODS:
        trained[method] = {}
        train_count = sum(item["split"] == "train" for item in caches[method])
        val_count = sum(item["split"] == "val" for item in caches[method])
        if train_count < 8 or val_count < 8:
            best[method] = {"skipped": True, "train_queries": train_count, "val_queries": val_count}
            print(f"skip {method}: train {train_count} val {val_count}", flush=True)
            continue
        for seed in SELECTOR_SEEDS:
            path = _root() / "selector" / method / f"seed{seed}" / "checkpoint.pt"
            print(f"train {method} seed {seed}", flush=True)
            trained[method][seed] = _train(caches[method], seed, args.epochs, path)
        chosen = min(trained[method].values(), key=lambda payload: (-float(payload["val_recall"]), float(payload["val_dtw"]), int(payload["seed"])))
        best[method] = {
            "seed": int(chosen["seed"]),
            "val_recall": float(chosen["val_recall"]),
            "val_dtw": float(chosen["val_dtw"]),
            "tau_a": float(chosen["tau_a"]),
            "path": str(_root() / "selector" / method / f"seed{chosen['seed']}" / "checkpoint.pt"),
        }
    published = results_dir() / "oracle_distilled_selector" / "selector" / "checkpoint.pt"
    scorers = {"direction": None, "S0": _load_scorer(published)}
    for method, payload in best.items():
        if payload.get("skipped"):
            continue
        scorers[method] = _load_scorer(Path(payload["path"]))
    distributions = {
        "expert_cached": caches["expert_cached"],
        "expert_oneshot": caches["expert_oneshot"],
        "unsteered": caches["S2"],
        "unsteered_high": caches["S2H"],
        "steered": caches["steered_val"],
    }
    matrix = {}
    for name, items in distributions.items():
        if not items:
            continue
        matrix[name] = {model: _evaluate(scorer, items) for model, scorer in scorers.items()}
    (_root() / "selector" / "best.json").write_text(json.dumps(best, indent=2) + "\n")
    (_root() / "selector" / "matrix.json").write_text(json.dumps(matrix, indent=2) + "\n")
    print(json.dumps(best, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
