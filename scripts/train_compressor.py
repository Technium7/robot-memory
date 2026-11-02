#!/usr/bin/env python3
"""Train E_phi on extracted demos and measure retrieval on held-out scenes.

Plan items 1 and 2. Reads ``data/hidden_states/<task>/*.npz``. The last
``--holdout`` fraction of scene seeds in each task is never trained on or stored
in memory, so a query can't retrieve its own demo. Retrieval quality is the DTW
between a query's true future actions and the retrieved chunk, for the trained
compressor, the raw hidden state, random retrieval, and the best possible match.
Each task is also scored against only its own memories, because random retrieval
across tasks is easy to beat just by matching the task.

Example:
    python scripts/train_compressor.py --representation suffix_t1 --distance dtw
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env, data_dir, results_dir  # noqa: E402


def _load_samples(root: Path, representation: str) -> dict:
    import numpy as np

    inputs, chunks, tasks, seeds, steps = [], [], [], [], []
    for path in sorted(root.glob("*/*.npz")):
        demo = np.load(path)
        if representation == "prefix":
            features = demo["prefix"]
        else:
            wanted = {"suffix_t1": 1.0, "suffix_t01": 0.1}[representation]
            index = int(np.argmin(np.abs(demo["flow_times"] - wanted)))
            features = demo["hidden"][:, index].mean(axis=1)
        inputs.append(features)
        chunks.append(demo["action_chunks"])
        tasks += [str(demo["task"])] * len(features)
        seeds += [int(demo["seed"])] * len(features)
        steps += demo["steps"].tolist()
    if not inputs:
        raise SystemExit(f"No demos found under {root}. Run scripts/extract_hidden_states.py first.")
    return {
        "inputs": np.concatenate(inputs),
        "chunks": np.concatenate(chunks),
        "tasks": np.asarray(tasks),
        "seeds": np.asarray(seeds),
        "steps": np.asarray(steps),
    }


def _holdout_mask(samples: dict, fraction: float):
    import numpy as np

    mask = np.zeros(len(samples["seeds"]), dtype=bool)
    for task in np.unique(samples["tasks"]):
        in_task = samples["tasks"] == task
        seeds = np.unique(samples["seeds"][in_task])
        count = max(1, round(len(seeds) * fraction))
        if count >= len(seeds):
            raise SystemExit(f"{task} has {len(seeds)} scene seeds, too few to hold any out.")
        mask |= in_task & np.isin(samples["seeds"], seeds[-count:])
    return mask


def _pairwise_distances(metric, chunks, block_size: int = 128):
    """Compute all distances once, because they don't change during training."""
    import torch

    blocks = torch.split(chunks, block_size)
    return torch.cat([torch.cat([metric(a, b) for b in blocks], dim=1) for a in blocks], dim=0)


def _paired_distances(metric, queries, retrieved):
    import torch

    return torch.cat([metric(q[None], r[None])[0] for q, r in zip(queries, retrieved, strict=True)])


def _evaluate(model, inputs, chunks, memory_mask, query_mask, seed: int) -> dict:
    import torch

    from robot_memory.compressor import dtw_distances, retrieve

    memory_chunks, query_chunks = chunks[memory_mask], chunks[query_mask]
    with torch.no_grad():
        latents = model(inputs)
    choices = {
        "compressor": retrieve(latents[query_mask], latents[memory_mask]),
        "raw_hidden": retrieve(inputs[query_mask], inputs[memory_mask]),
    }
    generator = torch.Generator().manual_seed(seed)
    choices["random"] = torch.randint(len(memory_chunks), (len(query_chunks),), generator=generator)
    report = {
        name: float(_paired_distances(dtw_distances, query_chunks, memory_chunks[index]).mean())
        for name, index in choices.items()
    }
    best = [dtw_distances(query[None], memory_chunks).min() for query in query_chunks]
    report["best_possible"] = float(torch.stack(best).mean())
    return report


def _evaluate_within_tasks(model, inputs, chunks, tasks, memory_mask, query_mask, seed: int) -> dict:
    """Score each task with only its own memories, so task matching earns nothing."""
    import numpy as np
    import torch

    report = {}
    for task in np.unique(tasks):
        in_task = torch.as_tensor(tasks == task)
        report[task] = _evaluate(
            model, inputs, chunks, memory_mask & in_task, query_mask & in_task, seed
        )
    return report


def _same_task_rate(model, inputs, tasks, memory_mask, query_mask) -> float:
    """Return how often whole-bank retrieval lands on the query's own task."""
    import torch

    from robot_memory.compressor import retrieve

    with torch.no_grad():
        latents = model(inputs)
    index = retrieve(latents[query_mask], latents[memory_mask]).numpy()
    return float((tasks[memory_mask.numpy()][index] == tasks[query_mask.numpy()]).mean())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--representation", choices=["suffix_t1", "suffix_t01", "prefix"], default="suffix_t1")
    parser.add_argument("--distance", choices=["dtw", "euclidean"], default="dtw")
    parser.add_argument("--holdout", type=float, default=0.2)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1e-3)
    # The median distance is too large here: cross-task pairs dominate it, the targets
    # go nearly flat, and the loss barely moves.
    parser.add_argument("--tau-a", type=float, default=0.1)
    parser.add_argument("--tau-z", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    apply_default_env()

    import torch

    from robot_memory.compressor import (
        Compressor,
        contrastive_loss,
        dtw_distances,
        euclidean_distances,
    )

    torch.manual_seed(args.seed)
    samples = _load_samples(args.input or (data_dir() / "hidden_states"), args.representation)
    query_mask = torch.as_tensor(_holdout_mask(samples, args.holdout))
    memory_mask = ~query_mask
    inputs = torch.as_tensor(samples["inputs"], dtype=torch.float32)
    chunks = torch.as_tensor(samples["chunks"], dtype=torch.float32)
    train_inputs, train_chunks = inputs[memory_mask], chunks[memory_mask]
    metric = dtw_distances if args.distance == "dtw" else euclidean_distances
    batch_size = min(args.batch_size, len(train_inputs))

    print(f"Computing {args.distance} distances for {len(train_chunks)} chunks", flush=True)
    all_distances = _pairwise_distances(metric, train_chunks)
    tau_a = args.tau_a

    model = Compressor(inputs.shape[1], args.latent_dim, args.hidden_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    losses = []
    for step in range(args.steps):
        batch = torch.randperm(len(train_inputs))[:batch_size]
        distances = all_distances[batch][:, batch]
        loss = contrastive_loss(model(train_inputs[batch]), distances, tau_a, args.tau_z)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if step % 200 == 0:
            print(f"step {step} loss {loss.item():.4f}", flush=True)

    report = {
        "settings": {key: str(value) for key, value in vars(args).items()},
        "tau_a_used": tau_a,
        "n_memory": int(memory_mask.sum()),
        "n_queries": int(query_mask.sum()),
        "first_loss": losses[0],
        "last_loss": losses[-1],
        "mean_dtw_to_retrieved": _evaluate(model, inputs, chunks, memory_mask, query_mask, args.seed),
        "same_task_rate": _same_task_rate(model, inputs, samples["tasks"], memory_mask, query_mask),
        "within_task": _evaluate_within_tasks(
            model, inputs, chunks, samples["tasks"], memory_mask, query_mask, args.seed
        ),
    }
    output = args.output or (results_dir() / "compressor" / f"{args.representation}_{args.distance}")
    output.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output / "compressor.pt")
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["mean_dtw_to_retrieved"], indent=2))
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
