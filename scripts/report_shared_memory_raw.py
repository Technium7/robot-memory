#!/usr/bin/env python3
"""Report raw-prefix versus compressor retrieval on Xing's shared 50 x 35 bank.

Reads shared_memory_m50_raw/ and shared_memory_m50_compressed_rerun/ (both from
scripts/eval_shared_memory_raw.py on this machine, same seeds) and Xing's
shared_memory_m50/ for reference. Every query logged both keys' top-1 pick, so
same-task retrieval is reported for both keys on both arms' trajectories.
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

GROUPS = ("low", "medium", "high")


def _rows(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {row["episode_id"]: row for row in map(json.loads, filter(str.strip, path.read_text().splitlines()))}


def _mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def _queries(arms: list[dict], ids: list[str]) -> list[dict]:
    return [pick for arm in arms for i in ids for pick in arm[i]["picks"]]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "raw_vs_compressed" / "shared_memory.md")
    args = parser.parse_args()
    apply_default_env()
    bench = results_dir() / "general_task_benchmark"
    xing_summary = json.loads((bench / "shared_memory_m50" / "summary.json").read_text())
    rows = []
    for meta in xing_summary["rows"]:
        task = meta["task"]
        raw = _rows(bench / "shared_memory_m50_raw" / f"{task}.jsonl")
        comp = _rows(bench / "shared_memory_m50_compressed_rerun" / f"{task}.jsonl")
        xing = _rows(bench / "shared_memory_m50" / f"{task}.jsonl")
        ids = sorted(set(raw) & set(comp))
        if not ids:
            rows.append({"task": task, "group": meta["group"], "n": 0})
            continue
        for i in ids:
            if int(raw[i]["seed"]) != int(comp[i]["seed"]):
                raise AssertionError(f"{task} {i}: seeds differ between arms")
        ok = lambda arm, i: bool(arm[i]["success"])  # noqa: E731
        queries = _queries([raw, comp], ids)
        rows.append(
            {
                "task": task,
                "group": meta["group"],
                "p": float(meta["p_calibration"]),
                "n": len(ids),
                "xing": sum(ok(xing, i) for i in ids) if set(ids) <= set(xing) else None,
                "comp": sum(ok(comp, i) for i in ids),
                "raw": sum(ok(raw, i) for i in ids),
                "raw_only": sum(ok(raw, i) and not ok(comp, i) for i in ids),
                "comp_only": sum(ok(comp, i) and not ok(raw, i) for i in ids),
                "same_raw": sum(q["raw"]["task"] == task for q in queries) / len(queries),
                "same_comp": sum(q["compressed"]["task"] == task for q in queries) / len(queries),
                "agree": sum(q["raw"]["index"] == q["compressed"]["index"] for q in queries) / len(queries),
                "agree_ep": sum(q["raw"]["episode_id"] == q["compressed"]["episode_id"] for q in queries) / len(queries),
                "same_xing": sum(float(xing[i]["fraction_same_task"]) for i in ids) / len(ids) if set(ids) <= set(xing) else float("nan"),
                "same_comp_own": sum(float(comp[i]["fraction_same_task"]) for i in ids) / len(ids),
                "same_raw_own": sum(float(raw[i]["fraction_same_task"]) for i in ids) / len(ids),
                "exp_raw": sum(raw[i]["mean_exponent"] for i in ids) / len(ids),
                "exp_comp": sum(comp[i]["mean_exponent"] for i in ids) / len(ids),
                "wrong_raw": Counter(q["raw"]["task"] for q in queries if q["raw"]["task"] != task).most_common(2),
                "wrong_comp": Counter(q["compressed"]["task"] for q in queries if q["compressed"]["task"] != task).most_common(2),
                "queries": len(queries),
            }
        )

    lines = [
        "# Raw prefix versus compressor on the shared 50 x 35 bank",
        "",
        "Same 21 tasks, bank, seeds, and exponent rule as Xing's `shared_memory_m50` run (`scripts/eval_shared_memory.py`).",
        "The bank is the first 50 stored episodes of each of the 35 evaluation tasks (1,750 episodes), with no task filter.",
        "At every replanning step both keys are computed from the same observation. The exponent always comes from",
        "`steering_exponent(p_calibration, compressor top-1 cosine)`, so the arms share alpha and differ only in which chunk steers.",
        "",
        "Both arms were run on this machine. `Xing` is his published compressed run on another GPU, for reference only:",
        "a rerun of the compressed arm matches it closely but not bit for bit, so it is not the paired comparison.",
        "",
        "`Same task (steering pick)` is the share of steering retrievals from the task being solved, averaged per episode, as Xing's",
        "`fraction_same_task`. `Same task, comp key` and `raw key` pool every query from both arms' rollouts, with both keys scored",
        "at each query. `Keys agree` is the share of queries where both keys pick the same bank row (same episode in brackets).",
        "",
        "| Task | Group | p | Episodes | Xing | Compressed | Raw | Raw − comp | Raw-only | Comp-only | McNemar p | Same task (steering pick): Xing / comp / raw | Same task, comp key | Same task, raw key | Keys agree | Mean alpha (comp / raw arm) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    for r in rows:
        if not r["n"]:
            lines.append(f"| {r['task']} | {r['group']} | | 0 | | | | | | | | | | | | |")
            continue
        partial = "" if r["n"] == 100 else " (partial)"
        lines.append(
            f"| {r['task']} | {r['group']} | {r['p']:.2f} | {r['n']}{partial} | {'' if r['xing'] is None else r['xing']} | "
            f"{r['comp']} | {r['raw']} | {r['raw'] - r['comp']:+d} | {r['raw_only']} | {r['comp_only']} | {_mcnemar(r['raw_only'], r['comp_only']):.3f} | "
            f"{r['same_xing']:.0%} / {r['same_comp_own']:.0%} / {r['same_raw_own']:.0%} | "
            f"{r['same_comp']:.0%} | {r['same_raw']:.0%} | {r['agree']:.0%} ({r['agree_ep']:.0%}) | {r['exp_comp']:.3f} / {r['exp_raw']:.3f} |"
        )
    done = [r for r in rows if r["n"]]
    lines += [
        "",
        "## By group",
        "",
        "Each task has equal weight. Pooled McNemar treats episodes as independent, so read it as optimistic.",
        "",
        "| Group | Tasks | Xing | Compressed | Raw | Raw-only | Comp-only | Pooled p | Same task (steering pick): Xing / comp / raw | Same task, comp key | Same task, raw key | Keys agree |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for group in (*GROUPS, "all"):
        g = [r for r in done if group == "all" or r["group"] == group]
        if not g:
            continue
        mean = lambda key: sum(r[key] / (r["n"] if key in ("comp", "raw", "xing") else 1) for r in g) / len(g)  # noqa: E731
        xing = mean("xing") if all(r["xing"] is not None for r in g) else float("nan")
        b, c = sum(r["raw_only"] for r in g), sum(r["comp_only"] for r in g)
        lines.append(
            f"| {group} | {len(g)} | {xing:.3f} | {mean('comp'):.3f} | {mean('raw'):.3f} | {b} | {c} | {_mcnemar(b, c):.3g} | "
            f"{mean('same_xing'):.0%} / {mean('same_comp_own'):.0%} / {mean('same_raw_own'):.0%} | {mean('same_comp'):.0%} | {mean('same_raw'):.0%} | {mean('agree'):.0%} ({mean('agree_ep'):.0%}) |"
        )
    lines += [
        "",
        "## Where wrong-task retrievals come from",
        "",
        "The two most common other tasks each key retrieved, as a share of all queries on that task.",
        "",
        "| Task | Compressed key | Raw key |",
        "|---|---|---|",
    ]
    fmt = lambda pairs, n: ", ".join(f"{t.removesuffix('-v3')} {k / n:.0%}" for t, k in pairs) or "none"  # noqa: E731
    for r in done:
        lines.append(f"| {r['task']} | {fmt(r['wrong_comp'], r['queries'])} | {fmt(r['wrong_raw'], r['queries'])} |")
    lines += ["", f"Missing or partial tasks: {', '.join(r['task'] for r in rows if r['n'] < 100) or 'none'}.", ""]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines))
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
