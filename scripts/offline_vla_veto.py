#!/usr/bin/env python3
"""Offline test: veto retrieved memories whose motion opposes the base VLA's intent.

Uses prefix_segments/ (scripts/extract_prefix_segments.py) and the base VLA
chunks at every query window (scripts/extract_vla_intent.py). Held-out
setting: the query's own task is removed from the bank.

1. Is the VLA's intent reliable? Direction cosine between the VLA chunk and the
   true expert chunk, per task, over the first H steps.
2. Retrieval rules, all over the image-token key:
     scene         top-1 by scene (no veto)
     veto_tau_k    among the top-k by scene, drop memories whose direction
                   cosine with the VLA chunk is below tau; take the best left;
                   abstain (do not steer) when none is left
     agree_k       among the top-k by scene, take the one closest to the VLA
                   chunk (mean per-step L2), never abstains
     oracle_tau_k  the veto using the true chunk instead of the VLA's (upper bound)
   For each: twin rate, good-borrow rate, error and direction against the true
   chunk on the queries it steers, and the abstain rate.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from offline_intent_keys import GOOD, TWINS  # noqa: E402

HORIZONS = (10, 25, 50)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "raw_vs_compressed" / "vla_veto_offline.md")
    parser.add_argument("--chunk", type=int, default=50)
    parser.add_argument("--horizon", type=int, default=25, help="steps of each chunk used for the direction veto")
    args = parser.parse_args()
    apply_default_env()
    import numpy as np
    import torch
    import torch.nn.functional as F

    from robot_memory.memory_bank import future_action_chunk

    bench = results_dir() / "general_task_benchmark"
    root = bench / "prefix_segments"
    base = {r["task"]: r["base_successes"] / r["base_episodes"] for r in json.loads((bench / "summary.json").read_text())["tasks"]}
    data = {"bank": defaultdict(list), "query": defaultdict(list)}
    for task_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for path in sorted(task_dir.glob("*.npz")):
            if path.name.endswith(".vla.npz"):
                continue
            d = np.load(path)
            role = str(d["role"])
            vla = None
            if role == "query":
                vla_path = task_dir / f"{path.stem}.vla.npz"
                if not vla_path.exists():
                    continue
                vla = np.load(vla_path)["vla_chunk"].astype(np.float32)
            actions = torch.from_numpy(d["actions_padded"].astype(np.float32))
            for i, t in enumerate(d["timestep"].tolist()):
                r = data[role]
                r["task"].append(task_dir.name)
                r["image"].append(torch.from_numpy(d["image"][i].astype(np.float32)))
                r["chunk"].append(future_action_chunk(actions, int(t), args.chunk))
                if vla is not None:
                    r["vla"].append(torch.from_numpy(vla[i]))
    bank = {k: (v if k == "task" else torch.stack(v)) for k, v in data["bank"].items()}
    query = {k: (v if k == "task" else torch.stack(v)) for k, v in data["query"].items()}
    bank_task = np.array(bank["task"])
    query_task = np.array(query["task"])
    true, vla = query["chunk"], query["vla"]
    print(f"bank {len(bank_task)} windows, queries {len(query_task)} windows with VLA chunks", flush=True)

    def direction(chunk: torch.Tensor, horizon: int) -> torch.Tensor:
        return chunk[..., :horizon, :3].sum(dim=-2)

    lines = [
        "# Direction veto from the base VLA's intent, offline",
        "",
        f"{len(set(bank_task))} tasks, held-out setting (own task removed from the bank). Bank {len(bank_task)} windows,",
        f"queries {len(query_task)} windows from 20 `retrieval_test` episodes per task. The VLA chunk is the unsteered",
        "SmolVLA sample at the same observation. Direction is the summed xyz motion over the first H steps.",
        "",
        "## 1. Does the base VLA point the right way?",
        "",
        "Direction cosine between the VLA's chunk and the true expert chunk (1 = same way, -1 = opposite).",
        "",
        "| Task | Base success | " + " | ".join(f"H={h}" for h in HORIZONS) + " | Share pointing the wrong way (H=25) |",
        "|---|---:|" + "---:|" * len(HORIZONS) + "---:|",
    ]
    reliability = {}
    for task in sorted(set(query_task), key=lambda t: -base[t]):
        m = torch.from_numpy(query_task == task)
        cos = {h: F.cosine_similarity(direction(vla[m], h), direction(true[m], h), dim=-1) for h in HORIZONS}
        reliability[task] = float(cos[25].mean())
        lines.append(
            f"| {task.removesuffix('-v3')} | {base[task]:.2f} | " + " | ".join(f"{float(cos[h].mean()):.2f}" for h in HORIZONS)
            + f" | {float((cos[25] < 0).float().mean()):.0%} |"
        )

    sim = F.normalize(query["image"], dim=-1) @ F.normalize(bank["image"], dim=-1).T
    sim = sim.masked_fill(torch.from_numpy(bank_task[None, :] == query_task[:, None]), float("-inf"))
    h = args.horizon
    bank_dir = direction(bank["chunk"], h)

    def evaluate(rule: str) -> tuple[np.ndarray, np.ndarray]:
        """Return the chosen bank index per query (-1 = abstain)."""
        if rule == "scene":
            return sim.argmax(dim=-1).numpy()
        kind, *params = rule.split("_")
        k = int(params[-1])
        top = sim.topk(k, dim=-1)
        if kind == "agree":
            dist = (bank["chunk"][top.indices] - vla[:, None]).norm(dim=-1).mean(dim=-1)
            return top.indices.gather(1, dist.argmin(dim=-1, keepdim=True)).squeeze(1).numpy()
        tau = float(params[0])
        reference = direction(vla if kind == "veto" else true, h)
        agree = F.cosine_similarity(bank_dir[top.indices], reference[:, None], dim=-1)
        scores = top.values.masked_fill(agree < tau, float("-inf"))
        best = scores.argmax(dim=-1)
        chosen = top.indices.gather(1, best[:, None]).squeeze(1)
        chosen[torch.isinf(scores.max(dim=-1).values)] = -1
        return chosen.numpy()

    rules = ["scene", "agree_10", "agree_20"]
    for kind in ("veto", "oracle"):
        for tau in (0.0, 0.5):
            for k in (10, 50):
                rules.append(f"{kind}_{tau:g}_{k}")
    twin_q = np.array([t in TWINS for t in query_task])
    good_q = np.array([t in GOOD for t in query_task])
    lines += [
        "",
        f"## 2. Retrieval with a direction veto (H={h}, held out)",
        "",
        "Rates other than abstain are over the queries the rule steers. `oracle_*` vetoes with the true chunk: the best a",
        "perfect intent signal could do.",
        "",
        "| Rule | Abstain | Error | Direction | Twin queries: from twin | Twin queries: abstain | Good-borrow queries: from good source | Good-borrow queries: abstain |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    summary = []
    for rule in rules:
        idx = evaluate(rule)
        steer = idx >= 0
        safe = np.where(steer, idx, 0)
        got = bank["chunk"][torch.from_numpy(safe)]
        err = (got - true).norm(dim=-1).mean(dim=-1).numpy()
        dcos = F.cosine_similarity(direction(got, args.chunk), direction(true, args.chunk), dim=-1).numpy()
        src = bank_task[safe]
        tw = twin_q & steer
        gd = good_q & steer
        row = {
            "rule": rule,
            "abstain": float(1 - steer.mean()),
            "err": float(err[steer].mean()),
            "dir": float(dcos[steer].mean()),
            "twin_from_twin": float(np.mean([src[i] == TWINS[query_task[i]] for i in np.where(tw)[0]])) if tw.any() else float("nan"),
            "twin_abstain": float(1 - steer[twin_q].mean()),
            "good_from_good": float(np.mean([src[i] in GOOD[query_task[i]] for i in np.where(gd)[0]])) if gd.any() else float("nan"),
            "good_abstain": float(1 - steer[good_q].mean()),
        }
        summary.append(row)
        lines.append(
            f"| {rule} | {row['abstain']:.0%} | {row['err']:.3f} | {row['dir']:.2f} | {row['twin_from_twin']:.0%} | "
            f"{row['twin_abstain']:.0%} | {row['good_from_good']:.0%} | {row['good_abstain']:.0%} |"
        )
    # Only the first 4 dimensions are Meta-World actions. Bank chunks are zero beyond them, the VLA's are not.
    vla_err = float((vla[..., :4] - true[..., :4]).norm(dim=-1).mean())
    lines += [
        "",
        f"Reference: the base VLA's own chunk has error {vla_err:.3f} against the true chunk (first 4 dimensions, the",
        "Meta-World action; bank chunks are zero beyond them, so their errors above are already 4-dimensional).",
        "",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines))
    args.output.with_suffix(".json").write_text(json.dumps({"reliability": reliability, "rules": summary}, indent=1))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
