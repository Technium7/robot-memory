#!/usr/bin/env python3
"""Offline test of instruction-aware retrieval keys against opposite-direction twins.

Uses results/general_task_benchmark/prefix_segments/ (scripts/extract_prefix_segments.py).
Bank: the shared-bank episodes of every extracted task. Queries: every window of
the extracted retrieval_test episodes, each with its true future action chunk.

Keys (top-1 cosine):
  full            mean over all prefix tokens (the current raw-prefix key)
  image           image tokens only
  two_half_w      [norm(image), w * norm(language)], for several w
  language        instruction tokens only
  filter_m        keep the m tasks whose instruction tokens are most similar to the
                  query's (best row per task), then retrieve by image tokens within them

Settings:
  held_out        the query's own task is removed from the bank (the borrowing case)
  same_allowed    the query's own task stays in the bank

Metrics per key and setting: action error (mean per-step L2 between the retrieved
and true chunk), direction agreement (cosine of the summed xyz motion of the two
chunks), and where retrievals come from. In held_out, ``twin`` is the share of
queries from an opposite-direction twin task; ``good`` the share from a source
that helped in the held-out rollouts.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env, results_dir  # noqa: E402

TWINS = {
    "coffee-push-v3": "coffee-pull-v3", "coffee-pull-v3": "coffee-push-v3",
    "assembly-v3": "disassemble-v3", "disassemble-v3": "assembly-v3",
    "plate-slide-v3": "plate-slide-back-v3", "plate-slide-back-v3": "plate-slide-v3",
}
# Sources that raised success above base in the held-out-task rollouts.
GOOD = {
    "stick-push-v3": {"stick-pull-v3"},
    "sweep-into-v3": {"hand-insert-v3"},
    "hand-insert-v3": {"sweep-into-v3"},
    "pick-place-wall-v3": {"pick-place-v3", "push-wall-v3"},
}
WEIGHTS = (0.5, 1.0, 2.0, 4.0)
FILTER_M = (1, 2, 3)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "raw_vs_compressed" / "intent_keys_offline.md")
    parser.add_argument("--chunk", type=int, default=50)
    args = parser.parse_args()
    apply_default_env()
    import numpy as np
    import torch
    import torch.nn.functional as F

    from robot_memory.memory_bank import future_action_chunk

    root = results_dir() / "general_task_benchmark" / "prefix_segments"
    rows = {"bank": defaultdict(list), "query": defaultdict(list)}
    for task_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for path in sorted(task_dir.glob("*.npz")):
            if path.name.endswith(".vla.npz"):
                continue
            d = np.load(path)
            actions = torch.from_numpy(d["actions_padded"].astype(np.float32))
            for i, t in enumerate(d["timestep"].tolist()):
                r = rows[str(d["role"])]
                r["task"].append(task_dir.name)
                r["episode"].append(path.stem)
                for part in ("full", "image", "language"):
                    r[part].append(torch.from_numpy(d[part][i].astype(np.float32)))
                r["chunk"].append(future_action_chunk(actions, int(t), args.chunk))
    bank = {k: (torch.stack(v) if k not in ("task", "episode") else v) for k, v in rows["bank"].items()}
    query = {k: (torch.stack(v) if k not in ("task", "episode") else v) for k, v in rows["query"].items()}
    tasks = sorted(set(bank["task"]))
    print(f"bank {len(bank['task'])} windows, queries {len(query['task'])} windows, {len(tasks)} tasks", flush=True)

    n = lambda x: F.normalize(x, dim=-1)  # noqa: E731
    sims = {
        "full": n(query["full"]) @ n(bank["full"]).T,
        "image": n(query["image"]) @ n(bank["image"]).T,
        "language": n(query["language"]) @ n(bank["language"]).T,
    }
    for w in WEIGHTS:  # cosine of the concatenated, normalized halves
        sims[f"two_half_{w:g}"] = (sims["image"] + w * w * sims["language"]) / (1 + w * w)
    bank_task = np.array(bank["task"])
    query_task = np.array(query["task"])
    task_index = {t: i for i, t in enumerate(tasks)}
    bank_tid = torch.tensor([task_index[t] for t in bank["task"]])
    # Best instruction similarity of each query to each task, for the filter keys.
    lang_by_task = torch.full((len(query_task), len(tasks)), -2.0)
    lang_by_task.scatter_reduce_(1, bank_tid.expand(len(query_task), -1), sims["language"], reduce="amax")

    def pick(sim: torch.Tensor, exclude_own: bool, keep_tasks: torch.Tensor | None = None) -> torch.Tensor:
        s = sim.clone()
        if exclude_own:
            own = torch.from_numpy(bank_task[None, :] == query_task[:, None])
            s = s.masked_fill(own, float("-inf"))
        if keep_tasks is not None:
            s = s.masked_fill(~keep_tasks[:, bank_tid], float("-inf"))
        return s.argmax(dim=-1)

    true = query["chunk"]
    disp = lambda c: c[..., :3].sum(dim=-2)  # noqa: E731  summed xyz motion over the chunk

    def score(idx: torch.Tensor) -> dict:
        got = bank["chunk"][idx]
        err = (got - true).norm(dim=-1).mean(dim=-1)
        direction = F.cosine_similarity(disp(got), disp(true), dim=-1)
        src = bank_task[idx.numpy()]
        out = {"err": err, "dir": direction, "src": src}
        return out

    results = {}
    for setting, exclude in (("held_out", True), ("same_allowed", False)):
        for key, sim in sims.items():
            results[(setting, key)] = score(pick(sim, exclude))
        for m in FILTER_M:
            ranked = lang_by_task.clone()
            if exclude:
                ranked[torch.arange(len(query_task)), torch.tensor([task_index[t] for t in query_task])] = -3.0
            top = ranked.topk(min(m, len(tasks) - int(exclude)), dim=-1).indices
            keep = torch.zeros(len(query_task), len(tasks), dtype=torch.bool)
            keep.scatter_(1, top, True)
            results[(setting, f"filter_{m}")] = score(pick(sims["image"], exclude, keep))

    keys = [k for s, k in results if s == "held_out"]
    twin_q = np.array([t in TWINS for t in query_task])
    good_q = np.array([t in GOOD for t in query_task])
    summary = []
    lines = [
        "# Instruction-aware retrieval keys, offline",
        "",
        f"{len(tasks)} tasks. Bank: the shared-bank episodes of each ({len(bank['task'])} windows). Queries: every window of",
        f"20 held-out `retrieval_test` episodes per task ({len(query_task)} windows), with the true next {args.chunk}-step chunk.",
        "Features were regenerated by replaying the scripted expert from each stored seed (replay matches the stored",
        "features to cosine > 0.999). Error is the mean per-step L2 distance in normalized action space; direction is the",
        "cosine between the summed xyz motion of the retrieved and true chunks.",
        "",
        "## Held out (own task removed): does the key avoid the opposite twin?",
        "",
        "| Key | Error, all | Direction, all | Twin queries: from twin | Twin queries: direction | Good-borrow queries: from good source | Good-borrow queries: error |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key in keys:
        r = results[("held_out", key)]
        from_twin = np.mean([r["src"][i] == TWINS[query_task[i]] for i in np.where(twin_q)[0]])
        from_good = np.mean([r["src"][i] in GOOD[query_task[i]] for i in np.where(good_q)[0]])
        row = {
            "key": key,
            "err": float(r["err"].mean()),
            "dir": float(r["dir"].mean()),
            "twin_from_twin": float(from_twin),
            "twin_dir": float(r["dir"][torch.from_numpy(twin_q)].mean()),
            "good_from_good": float(from_good),
            "good_err": float(r["err"][torch.from_numpy(good_q)].mean()),
        }
        s = results[("same_allowed", key)]
        row["same_err"] = float(s["err"].mean())
        row["same_task"] = float(np.mean(s["src"] == query_task))
        summary.append(row)
        lines.append(
            f"| {key} | {row['err']:.3f} | {row['dir']:.2f} | {row['twin_from_twin']:.0%} | {row['twin_dir']:.2f} | "
            f"{row['good_from_good']:.0%} | {row['good_err']:.3f} |"
        )
    lines += [
        "",
        "## Own task allowed: does the key still find the right task and motion?",
        "",
        "| Key | Same task | Error |",
        "|---|---:|---:|",
    ]
    for row in summary:
        lines.append(f"| {row['key']} | {row['same_task']:.0%} | {row['same_err']:.3f} |")
    lines += ["", "## Held out: top sources per task", "", "| Task | " + " | ".join(["full", "language", "two_half_2", "filter_1"]) + " |",
              "|---|" + "---|" * 4]
    for t in tasks:
        qi = np.where(query_task == t)[0]
        cells = []
        for key in ("full", "language", "two_half_2", "filter_1"):
            c = Counter(results[("held_out", key)]["src"][qi])
            cells.append(", ".join(f"{k.removesuffix('-v3')} {v / len(qi):.0%}" for k, v in c.most_common(2)))
        lines.append(f"| {t.removesuffix('-v3')} | " + " | ".join(cells) + " |")
    lines.append("")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines))
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
