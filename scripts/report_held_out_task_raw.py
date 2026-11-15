#!/usr/bin/env python3
"""Report raw-prefix versus EMA-compressor retrieval with the evaluated task held out of the bank.

Reads ema_conditions_raw/<run>/ (scripts/eval_ema_conditions_raw.py) and Xing's
ema_conditions/exclude_task_m50/ (scripts/eval_ema_conditions.py). Episodes are
paired by id, so partial raw runs compare only the episodes they have finished.
Xing's run is on another GPU, so pairs are not bit-identical even at equal keys.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS  # noqa: E402


def _rows(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {row["episode_id"]: row for row in map(json.loads, filter(str.strip, path.read_text().splitlines()))}


def _mcnemar(b: int, c: int) -> float:
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def _sources(episodes: list[dict], key: str, n: int = 2) -> str:
    counts = Counter(pick[key]["task"].removesuffix("-v3") for row in episodes for pick in row["picks"])
    total = sum(counts.values())
    return ", ".join(f"{task} {k / total:.0%}" for task, k in counts.most_common(n))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="exclude_task_m50")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "raw_vs_compressed" / "held_out_task.md")
    args = parser.parse_args()
    apply_default_env()
    bench = results_dir() / "general_task_benchmark"
    base = {row["task"]: row for row in json.loads((bench / "summary.json").read_text())["tasks"]}

    rows = []
    for task in sorted(EVAL_TASKS, key=lambda t: -base[t]["base_successes"] / base[t]["base_episodes"]):
        raw = _rows(bench / "ema_conditions_raw" / args.run / f"{task}.jsonl")
        xing = _rows(bench / "ema_conditions" / "exclude_task_m50" / f"{task}.jsonl")
        same = _rows(bench / "ema_conditions" / "same_task_m50" / f"{task}.jsonl")
        ids = sorted(set(raw) & set(xing))
        if not ids:
            continue
        ok = lambda arm, i: bool(arm[i]["success"])  # noqa: E731
        episodes = [raw[i] for i in ids]
        rows.append(
            {
                "task": task,
                "base": base[task]["base_successes"] / base[task]["base_episodes"],
                "n": len(ids),
                "raw": sum(ok(raw, i) for i in ids) / len(ids),
                "xing": sum(ok(xing, i) for i in ids) / len(ids),
                "same": sum(ok(same, i) for i in ids) / len(ids) if set(ids) <= set(same) else float("nan"),
                "raw_only": sum(ok(raw, i) and not ok(xing, i) for i in ids),
                "xing_only": sum(ok(xing, i) and not ok(raw, i) for i in ids),
                "alpha": sum(raw[i]["mean_exponent"] for i in ids) / len(ids),
                "agree": sum(raw[i]["fraction_same_row"] for i in ids) / len(ids),
                "src_raw": _sources(episodes, "raw"),
                "src_comp": _sources(episodes, "compressed"),
            }
        )

    lines = [
        "# Raw prefix versus EMA compressor with the evaluated task held out",
        "",
        "Both arms retrieve top-1 from Xing's EMA shared bank (first 50 stored episodes of each of the 35 evaluation tasks)",
        "with every memory of the evaluated task removed, so only other tasks' memories can steer. Test scenes are",
        "`online_eval`, never stored in any bank. The exponent is Xing's `clip(r / b, 0.05, 2)` in both arms, with `r` the",
        "published base success rate and `b` the EMA compressor's top-1 cosine, so steering strength matches and only the",
        "retrieved chunk differs. Raw uses the L2-normalized 960-D pooled prefix (the compressor's input, uncentered).",
        "",
        f"Raw results are from `ema_conditions_raw/{args.run}/` and may be partial: only episodes finished in both arms are",
        "compared. `Compressor` is Xing's `ema_conditions/exclude_task_m50` on another GPU, so pairs are not bit-identical.",
        "`Same task` is his same-task-only bank on the same episodes, for reference. `Borrowed from` is the share of",
        "queries along the raw arm's rollouts whose top-1 came from each other task, for each key.",
        "",
        "| Task | Base | Episodes | Compressor | Raw | Same task | Raw-only | Comp-only | McNemar p | Mean alpha | Keys agree | Borrowed from (raw key) | Borrowed from (compressor key) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['task'].removesuffix('-v3')} | {r['base']:.2f} | {r['n']} | {r['xing']:.2f} | {r['raw']:.2f} | {r['same']:.2f} | "
            f"{r['raw_only']} | {r['xing_only']} | {_mcnemar(r['raw_only'], r['xing_only']):.3f} | {r['alpha']:.2f} | {r['agree']:.0%} | "
            f"{r['src_raw']} | {r['src_comp']} |"
        )
    if rows:
        mean = lambda key: sum(r[key] for r in rows) / len(rows)  # noqa: E731
        b, c = sum(r["raw_only"] for r in rows), sum(r["xing_only"] for r in rows)
        below = sum(r["raw"] < r["base"] for r in rows), sum(r["xing"] < r["base"] for r in rows)
        lines += [
            "",
            f"Over {len(rows)} tasks ({sum(r['n'] for r in rows)} paired episodes), each task weighted equally:",
            "",
            "| | Base | Compressor | Raw | Same task |",
            "|---|---:|---:|---:|---:|",
            f"| Macro success | {mean('base'):.3f} | {mean('xing'):.3f} | {mean('raw'):.3f} | {mean('same'):.3f} |",
            f"| Tasks below base | | {below[1]} | {below[0]} | |",
            "",
            f"Raw-only wins {b}, compressor-only wins {c}, pooled McNemar p = {_mcnemar(b, c):.3g}"
            " (treats episodes as independent, so optimistic).",
        ]
    missing = [t for t in EVAL_TASKS if t not in {r["task"] for r in rows}]
    lines += ["", f"Tasks not yet run for raw: {', '.join(t.removesuffix('-v3') for t in missing) or 'none'}.", ""]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines))
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
