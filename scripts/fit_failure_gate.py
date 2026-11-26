#!/usr/bin/env python3
"""Leave-one-task-out failure predictor for the borrow gate.

Inputs: results/general_task_benchmark/failure_gate/first_prefix/<task>.npz from
scripts/extract_first_prefix.py (first-frame raw prefix, base VLA success label).

For every task T a logistic regression predicts base success from the raw prefix,
trained only on the other tasks, so the held-out task is never seen (as its memories
are never in the bank). Features are standardized with the training tasks' statistics.
Training tasks are reweighted so each contributes equally.

Output: failure_gate/loto_logreg.npz (tasks, w, b, mean, std per held-out task) and
failure_gate/loto_logreg.json (per-task mean predicted vs actual success, AUC).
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

from robot_memory.paths import results_dir  # noqa: E402


def fit(x: np.ndarray, y: np.ndarray, weight: np.ndarray, l2: float, steps: int = 500):
    xt, yt, wt = (torch.tensor(a, dtype=torch.float64) for a in (x, y, weight))
    w = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (wt * torch.nn.functional.binary_cross_entropy_with_logits(xt @ w + b, yt, reduction="none")).sum() / wt.sum()
        loss = loss + l2 * (w @ w)
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy(), float(b.detach())


def auc(score: np.ndarray, label: np.ndarray) -> float | None:
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return None
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--l2", type=float, default=1e-2)
    args = parser.parse_args()
    root = results_dir() / "general_task_benchmark" / "failure_gate"
    data = {p.stem: np.load(p) for p in sorted((root / "first_prefix").glob("*.npz"))}
    tasks = sorted(data)
    out = {"tasks": tasks, "w": [], "b": [], "mean": [], "std": []}
    report = {"l2": args.l2, "tasks": {}}
    all_p, all_y = [], []
    for task in tasks:
        train = [t for t in tasks if t != task]
        x = np.concatenate([data[t]["z"] for t in train]).astype(np.float64)
        y = np.concatenate([data[t]["success"] for t in train]).astype(np.float64)
        weight = np.concatenate([np.full(len(data[t]["z"]), 1.0 / len(data[t]["z"])) for t in train])
        mean, std = x.mean(0), x.std(0) + 1e-6
        w, b = fit((x - mean) / std, y, weight, args.l2)
        xs = (data[task]["z"].astype(np.float64) - mean) / std
        p = 1.0 / (1.0 + np.exp(-(xs @ w + b)))
        label = data[task]["success"].astype(bool)
        report["tasks"][task] = {
            "n": int(len(label)), "actual": float(label.mean()), "predicted": float(p.mean()), "auc": auc(p, label),
        }
        all_p.append(p)
        all_y.append(label)
        for key, value in (("w", w), ("b", b), ("mean", mean), ("std", std)):
            out[key].append(value)
        print(f"{task:26s} actual {label.mean():.2f} predicted {p.mean():.2f}", flush=True)
    actual = np.array([report["tasks"][t]["actual"] for t in tasks])
    predicted = np.array([report["tasks"][t]["predicted"] for t in tasks])
    report["task_level_correlation"] = float(np.corrcoef(actual, predicted)[0, 1])
    report["pooled_auc"] = auc(np.concatenate(all_p), np.concatenate(all_y))
    print(f"task-level correlation {report['task_level_correlation']:.2f}, pooled AUC {report['pooled_auc']:.2f}")
    np.savez(root / "loto_logreg.npz", tasks=np.array(tasks), w=np.stack(out["w"]), b=np.array(out["b"]),
             mean=np.stack(out["mean"]), std=np.stack(out["std"]))
    (root / "loto_logreg.json").write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
