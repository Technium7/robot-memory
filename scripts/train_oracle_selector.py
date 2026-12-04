#!/usr/bin/env python3
"""Train the asymmetric retriever and the oracle-distilled shortlist scorer.

Both models train on source tasks only. The eight diagnostic tasks are absent
from the gradients, the validation queries, and the selector's candidate pool.
The published memory bank is still the online candidate set, so the later
comparison with direction reranking uses the same memories.

The asymmetric query reads the stored VLA prediction. The memory tower reads
the first five expert commands. The selector reads the frozen visual top-50
and is trained to match five-step expert distance inside that shortlist.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.embedding_geometry import apply_mean_center, checkpoint_retrieval_center  # noqa: E402
from robot_memory.heldout import DIAGNOSTIC_TASKS  # noqa: E402
from robot_memory.intent_retrieval import AsymmetricCompressor, cross_encoder_contrastive_loss, prefix_signals  # noqa: E402
from robot_memory.memory_bank import load_bank  # noqa: E402
from robot_memory.oracle_retrieval import dtw_distances  # noqa: E402
from robot_memory.oracle_selector import CandidateScorer, selector_features  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.train_loop import make_hierarchical_task_batches, set_seed  # noqa: E402

QUERY_STEPS = 16
MEMORY_STEPS = 5
HELD_OUT_PER_TASK = 10
VAL_WINDOWS = 16
SHORTLIST = 50
SELECTOR_QUERIES_PER_TASK = 24


def _output() -> Path:
    return results_dir() / "oracle_distilled_selector"


def _rows() -> dict:
    path = results_dir() / "cross_task_residual" / "action_conditioned" / "rows.pt"
    if not path.exists():
        raise SystemExit(f"missing cached bank rows {path}")
    rows = torch.load(path, map_location="cpu", weights_only=False)
    bank = load_bank(results_dir() / "general_task_benchmark" / "banks" / "shared_m50.npz")
    if rows["episode_id"] != bank["episode_id"] or rows["task_id"] != bank["task_id"]:
        raise SystemExit("cached rows are not aligned with the shared memory bank")
    rows["action_chunk"] = bank["action_chunk"]
    return rows


def _source_split(rows: dict) -> tuple[list[int], list[int]]:
    diagnostic = set(DIAGNOSTIC_TASKS)
    by_task: dict[str, list[str]] = {}
    for task, episode in zip(rows["task_id"], rows["episode_id"], strict=True):
        if task in diagnostic:
            continue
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
    train = [
        index
        for index, (task, episode) in enumerate(zip(rows["task_id"], rows["episode_id"], strict=True))
        if task not in diagnostic and episode not in held_out
    ]
    val_all = [
        index
        for index, (task, episode) in enumerate(zip(rows["task_id"], rows["episode_id"], strict=True))
        if task not in diagnostic and episode in held_out
    ]
    per_task: dict[str, list[int]] = {}
    for index in val_all:
        per_task.setdefault(rows["task_id"][index], []).append(index)
    queries: list[int] = []
    query_rng = np.random.default_rng(1)
    for task, indices in sorted(per_task.items()):
        take = min(VAL_WINDOWS, len(indices))
        picked = query_rng.choice(len(indices), size=take, replace=False)
        queries.extend(int(indices[int(item)]) for item in picked)
    if len(by_task) < 4 or len(train) < 64 or len(queries) < 8:
        raise SystemExit("source split is too small to train")
    return train, queries


def _allowed(tasks: list[str], episodes: list[str], device: str) -> torch.Tensor:
    task = torch.tensor([hash(value) for value in tasks], device=device)
    episode = torch.tensor([hash(value) for value in episodes], device=device)
    # Hash collisions would only make the mask stricter. Compare the strings too.
    same_task = torch.tensor(
        [[left == right for right in tasks] for left in tasks],
        dtype=torch.bool,
        device=device,
    )
    same_episode = torch.tensor(
        [[left == right for right in episodes] for left in episodes],
        dtype=torch.bool,
        device=device,
    )
    del task, episode
    return ~(same_task | same_episode)


def _median_dtw(expert: torch.Tensor, train: list[int], device: str) -> float:
    generator = np.random.default_rng(2)
    take = min(128, len(train))
    chosen = [train[int(index)] for index in generator.choice(len(train), size=take, replace=False)]
    actions = expert[chosen, :MEMORY_STEPS].to(device)
    distances = dtw_distances(actions, actions)
    eye = torch.eye(actions.shape[0], dtype=torch.bool, device=device)
    return float(distances[~eye].median().clamp_min(1e-4).item())


@torch.no_grad()
def _memory_embeddings(module, rows: dict, indices: list[int], device: str) -> torch.Tensor:
    module.eval()
    outputs = []
    for start in range(0, len(indices), 1024):
        chunk = indices[start : start + 1024]
        selector = torch.tensor(chunk, dtype=torch.long)
        embedding = module.encode_memory(rows["scene"][selector].to(device), rows["expert"][selector, :MEMORY_STEPS].to(device))
        outputs.append(embedding.detach().cpu())
    return torch.cat(outputs, dim=0)


@torch.no_grad()
def _query_embeddings(module, rows: dict, indices: list[int], device: str) -> torch.Tensor:
    module.eval()
    outputs = []
    for start in range(0, len(indices), 1024):
        chunk = indices[start : start + 1024]
        selector = torch.tensor(chunk, dtype=torch.long)
        embedding = module.encode_query(rows["scene"][selector].to(device), rows["predicted"][selector, :QUERY_STEPS].to(device))
        outputs.append(embedding.detach().cpu())
    return torch.cat(outputs, dim=0)


@torch.no_grad()
def _retrieval_dtw(module, rows: dict, train: list[int], queries: list[int], device: str) -> float:
    memory = _memory_embeddings(module, rows, train, device).to(device)
    query = _query_embeddings(module, rows, queries, device).to(device)
    scores = query @ memory.transpose(0, 1)
    train_tasks = [rows["task_id"][index] for index in train]
    chosen = []
    for row, task in enumerate(rows["task_id"][index] for index in queries):
        allowed = [column for column, other in enumerate(train_tasks) if other != task]
        local = int(scores[row, allowed].argmax().item())
        chosen.append(train[allowed[local]])
    left = rows["expert"][queries, :MEMORY_STEPS].to(device)
    right = rows["expert"][chosen, :MEMORY_STEPS].to(device)
    return float(dtw_distances(left, right).diag().mean().item())


def _train_asymmetric(rows: dict, train: list[int], queries: list[int], device: str, epochs: int, patience: int) -> dict:
    root = _output() / "asymmetric"
    root.mkdir(parents=True, exist_ok=True)
    checkpoint_path = root / "checkpoint.pt"
    if checkpoint_path.exists():
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if payload.get("complete"):
            print(f"reuse asymmetric checkpoint val_dtw={payload.get('val_dtw')}", flush=True)
            return payload
    tau_a = _median_dtw(rows["expert"], train, device)
    tau_z = 0.2
    set_seed(0)
    module = AsymmetricCompressor(query_steps=QUERY_STEPS, memory_steps=MEMORY_STEPS).to(device)
    optimizer = torch.optim.AdamW(module.parameters(), lr=1e-3, weight_decay=1e-4)
    train_episodes = [rows["episode_id"][index] for index in train]
    train_timesteps = [rows["timestep"][index] for index in train]
    train_tasks = [rows["task_id"][index] for index in train]
    best = float("inf")
    best_state = None
    best_epoch = 0
    waits = 0
    history = []
    for epoch in range(epochs):
        started = time.perf_counter()
        batches = make_hierarchical_task_batches(
            train_episodes,
            train_timesteps,
            train_tasks,
            np.random.default_rng(1000 + epoch),
            16,
            tasks_per_batch=4,
            windows_per_task=16,
            rotation=epoch,
        )
        module.train()
        losses = []
        for batch in batches:
            selector = torch.tensor([train[index] for index in batch], dtype=torch.long)
            scene = rows["scene"][selector].to(device)
            predicted = rows["predicted"][selector, :QUERY_STEPS].to(device)
            expert = rows["expert"][selector].to(device)
            tasks = [rows["task_id"][int(index)] for index in selector.tolist()]
            episodes = [rows["episode_id"][int(index)] for index in selector.tolist()]
            query = module.encode_query(scene, predicted)
            memory = module.encode_memory(scene, expert[:, :MEMORY_STEPS])
            distances = dtw_distances(expert[:, :MEMORY_STEPS], expert[:, :MEMORY_STEPS])
            allowed = _allowed(tasks, episodes, device)
            loss = cross_encoder_contrastive_loss(query, memory, distances, allowed, tau_z=tau_z, tau_a=tau_a)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        val_dtw = _retrieval_dtw(module, rows, train, queries, device)
        row = {"epoch": epoch, "loss": float(np.mean(losses)), "val_dtw": val_dtw, "seconds": time.perf_counter() - started}
        history.append(row)
        print(f"asymmetric epoch {epoch} loss {row['loss']:.4f} val_dtw {val_dtw:.4f} {row['seconds']:.1f}s", flush=True)
        if val_dtw < best - 1e-4:
            best = val_dtw
            best_epoch = epoch
            waits = 0
            best_state = {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}
        else:
            waits += 1
            if waits >= patience:
                print(f"asymmetric early stop at epoch {epoch}", flush=True)
                break
    if best_state is None:
        raise SystemExit("asymmetric training produced no checkpoint")
    payload = {
        "complete": True,
        "state_dict": best_state,
        "query_steps": QUERY_STEPS,
        "memory_steps": MEMORY_STEPS,
        "val_dtw": best,
        "epoch": best_epoch,
        "tau_a": tau_a,
        "tau_z": tau_z,
        "history": history,
        "excluded_tasks": list(DIAGNOSTIC_TASKS),
        "train_rows": len(train),
        "query_rows": len(queries),
    }
    torch.save(payload, checkpoint_path)
    module.load_state_dict(best_state)
    indices = list(range(len(rows["episode_id"])))
    embedding = _memory_embeddings(module, rows, indices, device)
    bank_path = root / "bank.npz"
    np.savez_compressed(
        bank_path,
        z=embedding.numpy().astype(np.float32),
        action_chunk=rows["action_chunk"].numpy().astype(np.float32),
        timestep=np.asarray(rows["timestep"], dtype=np.int32),
        episode_id=np.asarray(rows["episode_id"]),
        task_id=np.asarray(rows["task_id"]),
    )
    bank_path.with_suffix(".json").write_text(
        json.dumps(
            {
                "name": "asymmetric_a4",
                "query": "vlm_prefix_plus_predicted_16",
                "memory": "vlm_prefix_plus_expert_5",
                "excluded_training_tasks": list(DIAGNOSTIC_TASKS),
                "bank_includes_diagnostic_memories": True,
                "val_dtw": best,
                "tau_a": tau_a,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {checkpoint_path} val_dtw={best:.4f}", flush=True)
    return payload


def _centered_bank(rows: dict) -> torch.Tensor:
    checkpoint = torch.load(
        results_dir()
        / "general_task_benchmark"
        / "compressor_ema_cross_task"
        / "checkpoints"
        / "general_last_h_ema_cross_task.pt",
        map_location="cpu",
        weights_only=False,
    )
    center, _source = checkpoint_retrieval_center(checkpoint)
    bank = load_bank(results_dir() / "general_task_benchmark" / "compressor_ema_cross_task" / "banks" / "shared_m50.npz")
    if bank["episode_id"] != rows["episode_id"]:
        raise SystemExit("frozen embeddings are not aligned with the cached rows")
    embeddings = torch.nn.functional.normalize(bank["z"].float(), dim=-1)
    if center is None:
        return embeddings
    return apply_mean_center(embeddings, center)


def _selector_cache(rows: dict, train: list[int], queries: list[int], device: str) -> dict:
    path = _output() / "selector" / "shortlist.pt"
    if path.exists():
        print(f"reuse {path}", flush=True)
        return torch.load(path, map_location="cpu", weights_only=False)
    embeddings = _centered_bank(rows)
    diagnostic = set(DIAGNOSTIC_TASKS)
    pool = [index for index, task in enumerate(rows["task_id"]) if task not in diagnostic]
    pool_index = torch.tensor(pool, dtype=torch.long)
    pool_z = embeddings[pool_index].to(device)
    pool_tasks = [rows["task_id"][index] for index in pool]
    mean = torch.tensor([0.2547329068183899, 0.509698212146759, -0.12689979374408722, 0.37601399421691895])
    std = torch.tensor([2.026134490966797, 2.0074992179870605, 3.3881943225860596, 0.7099483609199524])
    generator = np.random.default_rng(3)
    by_task: dict[str, list[int]] = {}
    for index in train:
        by_task.setdefault(rows["task_id"][index], []).append(index)
    chosen_queries = list(queries)
    for task, indices in sorted(by_task.items()):
        take = min(SELECTOR_QUERIES_PER_TASK, len(indices))
        picked = generator.choice(len(indices), size=take, replace=False)
        chosen_queries.extend(int(indices[int(item)]) for item in picked)
    features = []
    distances = []
    split = []
    val_ids = set(queries)
    for start in range(0, len(chosen_queries), 64):
        batch = chosen_queries[start : start + 64]
        query_z = embeddings[batch].to(device)
        scores = query_z @ pool_z.transpose(0, 1)
        for row, global_index in enumerate(batch):
            task = rows["task_id"][global_index]
            allowed = torch.tensor([other != task for other in pool_tasks], device=device)
            ranking = scores[row].masked_fill(~allowed, float("-inf"))
            local = torch.topk(ranking, k=min(SHORTLIST, int(allowed.sum().item())), largest=True).indices
            candidate_ids = [pool[int(item)] for item in local.tolist()]
            cosine = ranking[local].detach().cpu()
            query_action = rows["predicted"][global_index]
            candidate_actions = rows["expert"][candidate_ids]
            signals = prefix_signals(query_action, candidate_actions, mean, std, horizon=MEMORY_STEPS)
            features.append(selector_features(cosine, signals))
            left = rows["expert"][global_index, :MEMORY_STEPS].unsqueeze(0).to(device)
            right = rows["expert"][candidate_ids, :MEMORY_STEPS].to(device)
            distances.append(dtw_distances(left, right).reshape(-1).detach().cpu())
            split.append("val" if global_index in val_ids else "train")
        print(f"selector shortlists {min(start + 64, len(chosen_queries))}/{len(chosen_queries)}", flush=True)
    payload = {"features": features, "distances": distances, "split": split}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return payload


def _train_selector(cache: dict, epochs: int) -> dict:
    root = _output() / "selector"
    checkpoint_path = root / "checkpoint.pt"
    if checkpoint_path.exists():
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if payload.get("complete"):
            print(f"reuse selector checkpoint val_recall={payload.get('val_recall')}", flush=True)
            return payload
    train = [(feature, distance) for feature, distance, split in zip(cache["features"], cache["distances"], cache["split"], strict=True) if split == "train"]
    val = [(feature, distance) for feature, distance, split in zip(cache["features"], cache["distances"], cache["split"], strict=True) if split == "val"]
    if len(train) < 8 or len(val) < 8:
        raise SystemExit("selector split is too small")
    finite = torch.cat([distance.reshape(-1) for _feature, distance in train])
    tau = float(finite.median().clamp_min(1e-4).item())
    scorer = CandidateScorer(width=int(train[0][0].shape[-1]))
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=1e-3, weight_decay=1e-4)
    generator = np.random.default_rng(4)
    best = -1.0
    best_state = None
    history = []

    def recall(pairs) -> tuple[float, float, float]:
        hits = direction_hits = 0
        selected = direction_selected = 0.0
        with torch.inference_mode():
            for feature, distance in pairs:
                score = scorer(feature)
                pick = int(torch.argmax(score).item())
                oracle = int(torch.argmin(distance).item())
                direction = feature[:, 1]
                direction_pick = int(torch.argmax(direction).item())
                hits += int(pick == oracle)
                direction_hits += int(direction_pick == oracle)
                selected += float(distance[pick].item())
                direction_selected += float(distance[direction_pick].item())
        count = len(pairs)
        return hits / count, selected / count, direction_selected / count

    for epoch in range(epochs):
        order = generator.permutation(len(train))
        scorer.train()
        losses = []
        for index in order:
            feature, distance = train[int(index)]
            target = torch.softmax(-distance.float() / tau, dim=0)
            log_prob = torch.log_softmax(scorer(feature), dim=0)
            loss = -(target * log_prob).sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        scorer.eval()
        val_recall, val_dtw, direction_dtw = recall(val)
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_recall": val_recall, "val_dtw": val_dtw, "direction_dtw": direction_dtw})
        print(
            f"selector epoch {epoch} loss {history[-1]['loss']:.4f} recall {val_recall:.3f} "
            f"dtw {val_dtw:.4f} direction_dtw {direction_dtw:.4f}",
            flush=True,
        )
        if val_recall > best + 1e-4:
            best = val_recall
            best_state = {key: value.detach().cpu().clone() for key, value in scorer.state_dict().items()}
    if best_state is None:
        raise SystemExit("selector training produced no checkpoint")
    scorer.load_state_dict(best_state)
    scorer.eval()
    val_recall, val_dtw, direction_dtw = recall(val)
    train_recall, train_dtw, _direction = recall(train[: min(256, len(train))])
    payload = {
        "complete": True,
        "state_dict": best_state,
        "width": int(train[0][0].shape[-1]),
        "tau_a": tau,
        "val_recall": val_recall,
        "val_dtw": val_dtw,
        "direction_dtw": direction_dtw,
        "train_recall": train_recall,
        "train_dtw": train_dtw,
        "history": history,
        "shortlist": SHORTLIST,
        "excluded_tasks": list(DIAGNOSTIC_TASKS),
    }
    torch.save(payload, checkpoint_path)
    print(f"wrote {checkpoint_path} val_recall={val_recall:.3f} val_dtw={val_dtw:.4f} direction_dtw={direction_dtw:.4f}", flush=True)
    return payload


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--selector-epochs", type=int, default=12)
    args = parser.parse_args()
    apply_default_env()
    rows = _rows()
    train, queries = _source_split(rows)
    (_output()).mkdir(parents=True, exist_ok=True)
    (_output() / "split.json").write_text(
        json.dumps({"train_rows": len(train), "val_queries": len(queries), "excluded_tasks": list(DIAGNOSTIC_TASKS)}, indent=2) + "\n"
    )
    print(f"source train rows {len(train)} val queries {len(queries)}", flush=True)
    asymmetric = _train_asymmetric(rows, train, queries, args.device, args.epochs, args.patience)
    cache = _selector_cache(rows, train, queries, args.device)
    selector = _train_selector(cache, args.selector_epochs)
    summary = {
        "asymmetric_val_dtw": asymmetric["val_dtw"],
        "asymmetric_tau_a": asymmetric["tau_a"],
        "selector_val_recall": selector["val_recall"],
        "selector_val_dtw": selector["val_dtw"],
        "direction_shortlist_dtw": selector["direction_dtw"],
        "excluded_tasks": list(DIAGNOSTIC_TASKS),
        "protocol": "encoder trained without the eight diagnostic tasks; online bank still contains their memories",
    }
    (_output() / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
