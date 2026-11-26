#!/usr/bin/env python3
"""Offline held-out borrowing for different retrieval keys: who gets borrowed, and do the actions match?

Queries are the evaluated task's own windows in the shared 50-episode bank. Each query
retrieves its top-1 memory from the other 34 tasks only (the held-out condition), with:
  raw          the raw 960-D VLM prefix
  ema          Xing's EMA compressor (cross-task pairs masked in training)
  <name>       any extra compressor passed with --compressors (re-embeds the raw bank)

Per key and task it reports the share of picks from the opposite-direction twin, the
direction agreement between the borrowed chunk and the query's true chunk (cosine of
summed xyz over the first 25 steps), the share pointing the opposite way (agreement < 0),
and the mean L2 error per step between the chunks.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

TWINS = {
    "coffee-push-v3": "coffee-pull-v3", "coffee-pull-v3": "coffee-push-v3",
    "assembly-v3": "disassemble-v3", "disassemble-v3": "assembly-v3",
    "plate-slide-v3": "plate-slide-back-v3", "plate-slide-back-v3": "plate-slide-v3",
    "stick-push-v3": "stick-pull-v3", "stick-pull-v3": "stick-push-v3",
}
GATE_TASKS = [
    "coffee-push-v3", "coffee-pull-v3", "assembly-v3", "disassemble-v3", "plate-slide-v3",
    "sweep-v3", "door-lock-v3", "stick-push-v3", "sweep-into-v3", "pick-place-wall-v3",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compressors", nargs="*", default=[])
    parser.add_argument("--tasks", nargs="*", default=GATE_TASKS)
    parser.add_argument("--horizon", type=int, default=25)
    parser.add_argument("--output", default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    import torch

    from robot_memory.compressors import compressor_input
    from robot_memory.paths import results_dir
    from robot_memory.retrieved_steering import apply_mean_center
    from eval_ema_conditions import _load_shared
    from eval_ema_conditions_raw import _raw_bank
    from eval_kv_steering import _load_encoder

    benchmark = results_dir() / "general_task_benchmark"
    comp = _load_shared(benchmark / "compressor_ema" / "banks" / "shared_m50.npz", 50)
    raw = _raw_bank(benchmark, comp)
    tasks = [str(t) for t in comp["task_id"]]
    task_arr = torch.tensor([hash(t) for t in tasks])
    actions = torch.as_tensor(comp["action_chunk"]).float()
    xyz = actions[:, : args.horizon, :3].sum(dim=1)

    keys = {"raw": torch.nn.functional.normalize(raw["z"].float(), dim=-1)}
    xing = _load_encoder(benchmark / "compressor_ema", "last_h", "cpu",
                         checkpoint_path=benchmark / "compressor_ema" / "checkpoints" / "general_last_h_ema.pt")
    keys["ema"] = apply_mean_center(torch.as_tensor(comp["z"]).float(), xing.center_mean.float().cpu())
    for path in args.compressors:
        path = Path(path)
        module = _load_encoder(path.parents[1], "last_h", args.device, checkpoint_path=path)
        with torch.no_grad():
            z = module(compressor_input(raw["z"].float().to(args.device).unsqueeze(1), "last_h")).float().cpu()
        z = torch.nn.functional.normalize(z, dim=-1)
        keys[path.stem.removeprefix("general_last_h_ema_")] = apply_mean_center(z, module.center_mean.float().cpu())

    report = {}
    header = f"{'task':18s} {'key':14s} {'twin':>6s} {'agree':>6s} {'opp':>6s} {'L2':>6s}  top sources"
    print(header)
    for task in args.tasks:
        q = torch.tensor([t == task for t in tasks])
        others = ~q
        report[task] = {}
        for name, z in keys.items():
            sims = z[q] @ z[others].T
            pick = others.nonzero()[:, 0][sims.argmax(dim=1)]
            picked = [tasks[i] for i in pick.tolist()]
            agree = torch.nn.functional.cosine_similarity(xyz[q], xyz[pick], dim=-1)
            l2 = (actions[q] - actions[pick]).norm(dim=-1).mean(dim=-1)
            counts = {}
            for t in picked:
                counts[t] = counts.get(t, 0) + 1
            top = sorted(counts.items(), key=lambda kv: -kv[1])[:3]
            twin = TWINS.get(task)
            row = {
                "twin_share": (counts.get(twin, 0) / len(picked)) if twin else None,
                "agreement": float(agree.mean()), "opposite_share": float((agree < 0).float().mean()),
                "l2": float(l2.mean()), "top_sources": {t: c / len(picked) for t, c in top},
            }
            report[task][name] = row
            tw = f"{row['twin_share']:.2f}" if twin else "  -  "
            src = ", ".join(f"{t.removesuffix('-v3')} {c / len(picked):.2f}" for t, c in top)
            print(f"{task:18s} {name:14s} {tw:>6s} {row['agreement']:6.2f} {row['opposite_share']:6.2f} {row['l2']:6.2f}  {src}")
    print()
    for name in keys:
        rows = [report[t][name] for t in args.tasks]
        twin_rows = [r["twin_share"] for r in rows if r["twin_share"] is not None]
        print(f"MEAN {name:14s} twin {sum(twin_rows) / len(twin_rows):.2f}  agree {sum(r['agreement'] for r in rows) / len(rows):.2f}"
              f"  opposite {sum(r['opposite_share'] for r in rows) / len(rows):.2f}  L2 {sum(r['l2'] for r in rows) / len(rows):.2f}")
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
