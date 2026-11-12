#!/usr/bin/env python3
"""Report raw-prefix versus shared-compressor retrieval at one fixed exponent.

Reads base episodes from results/general_task_benchmark/online/<task>/base.jsonl
and both steered arms from raw_vs_compressed/pow<p>/<task>/. Only episode ids
present in every arm are compared, and partial tasks are labeled as partial.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS, tier_of  # noqa: E402

TIERS = ("medium", "hard", "very_hard")


def _episodes(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    rows = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["episode_id"]] = row
    return rows


def _mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact binomial p-value on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gamma-power", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "raw_vs_compressed" / "report.md")
    args = parser.parse_args()
    apply_default_env()
    root = results_dir() / "general_task_benchmark"
    arm_root = root / "raw_vs_compressed" / f"pow{args.gamma_power:g}"

    rows = []
    for task in EVAL_TASKS:
        base = _episodes(root / "online" / task / "base.jsonl")
        comp = _episodes(arm_root / task / "last_h_m300.jsonl")
        raw = _episodes(arm_root / task / "full_h_m300.jsonl")
        xing = _episodes(root / "online" / task / "last_h_m300.jsonl")
        shared = sorted(set(base) & set(comp) & set(raw))
        if not shared:
            rows.append({"task": task, "tier": tier_of(task), "n": 0})
            continue
        for episode_id in shared:
            for arm in (comp, raw):
                if int(arm[episode_id]["seed"]) != int(base[episode_id]["seed"]):
                    raise AssertionError(f"{task} {episode_id}: scene seed differs from base")
                if int(arm[episode_id]["noise_seed"]) != int(base[episode_id]["noise_seed"]):
                    raise AssertionError(f"{task} {episode_id}: noise seed differs from base")
        s = lambda arm, i: bool(arm[i]["success"])  # noqa: E731
        raw_only = sum(s(raw, i) and not s(comp, i) for i in shared)
        comp_only = sum(s(comp, i) and not s(raw, i) for i in shared)
        rows.append(
            {
                "task": task,
                "tier": tier_of(task),
                "n": len(shared),
                "base": sum(s(base, i) for i in shared),
                "comp": sum(s(comp, i) for i in shared),
                "raw": sum(s(raw, i) for i in shared),
                "xing": sum(s(xing, i) for i in shared) if set(shared) <= set(xing) else None,
                "raw_only": raw_only,
                "comp_only": comp_only,
                "p": _mcnemar_exact(raw_only, comp_only),
                "comp_cos": _mean_top(comp, shared),
                "raw_cos": _mean_top(raw, shared),
            }
        )

    lines = [
        "# Raw prefix versus shared compressor",
        "",
        f"Both arms retrieve top-1 by cosine from the same 300-episode task bank, with beta = 1 and gamma(t) = t^{args.gamma_power:g} on every task.",
        "Compressed uses the shared 64-D prefix-output compressor (`general_last_h.pt`). Raw uses the L2-normalized 960-D pooled prefix output, the compressor's own input.",
        "Base is the unsteered run already published under `online/<task>/base.jsonl`. It does not depend on the exponent.",
        "`Calibrated` is the published compressed run at the per-task calibrated exponent, for reference only.",
        "",
        "| Task | Tier | Episodes | Base | Compressed | Raw | Raw − compressed | Raw-only wins | Compressed-only wins | McNemar p | Calibrated | Top cos (comp / raw) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        if row["n"] == 0:
            lines.append(f"| {row['task']} | {row['tier']} | 0 | | | | | | | | | |")
            continue
        n = row["n"]
        partial = "" if n == 100 else " (partial)"
        lines.append(
            f"| {row['task']} | {row['tier']} | {n}{partial} | {row['base']} | {row['comp']} | {row['raw']} | "
            f"{row['raw'] - row['comp']:+d} | {row['raw_only']} | {row['comp_only']} | {row['p']:.3f} | "
            f"{'' if row['xing'] is None else row['xing']} | {row['comp_cos']:.4f} / {row['raw_cos']:.4f} |"
        )

    lines += [
        "",
        "## Tier macro averages",
        "",
        "Only tasks with episodes in both arms count. Each task has equal weight.",
        "",
        "| Tier | Tasks | Macro base | Macro compressed | Macro raw | Raw-only wins | Compressed-only wins | Pooled McNemar p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    done = [row for row in rows if row["n"]]
    for tier in (*TIERS, "all"):
        group = [row for row in done if tier == "all" or row["tier"] == tier]
        if not group:
            continue
        macro = lambda key: sum(r[key] / r["n"] for r in group) / len(group)  # noqa: E731
        b = sum(r["raw_only"] for r in group)
        c = sum(r["comp_only"] for r in group)
        lines.append(
            f"| {tier} | {len(group)} | {macro('base'):.3f} | {macro('comp'):.3f} | {macro('raw'):.3f} | {b} | {c} | {_mcnemar_exact(b, c):.3g} |"
        )
    lines += [
        "",
        "The pooled McNemar test treats episodes as independent. Noise seeds within a scene are correlated, so read it as optimistic.",
        "",
        f"Missing or partial tasks: {', '.join(r['task'] for r in rows if r['n'] < 100) or 'none'}.",
        "",
    ]
    lines += _agreement_section(args.output.parent / "retrieval_agreement.json")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines))
    print(f"Wrote {args.output}")
    return 0


def _agreement_section(path: Path) -> list[str]:
    """Offline retrieval agreement from scripts/compare_raw_vs_compressed_retrievals.py, if it has been run."""
    if not path.exists():
        return []
    offline = json.loads(path.read_text())["offline"]
    lines = [
        "## Do the two keys retrieve the same memories?",
        "",
        "Queries are every window of the 40 `retrieval_test` demos per task, so the true next action chunk is known.",
        "Error is the mean per-step L2 distance between the retrieved chunk and that true chunk.",
        "Oracle is the closest chunk in the bank chosen with hindsight. Random is the mean over all bank chunks.",
        "",
        "| Tier | Tasks | Same memory | Error compressed | Error raw | Raw closer | Compressed closer | Oracle | Random | Tasks where raw error is lower |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tier in (*TIERS, "all"):
        group = [r for r in offline if tier == "all" or r["tier"] == tier]
        mean = lambda key: sum(r[key] for r in group) / len(group)  # noqa: E731
        lines.append(
            f"| {tier} | {len(group)} | {mean('same_episode'):.0%} | {mean('err_comp'):.3f} | {mean('err_raw'):.3f} | "
            f"{mean('raw_closer'):.0%} | {mean('comp_closer'):.0%} | {mean('err_oracle'):.3f} | {mean('err_random'):.2f} | "
            f"{sum(r['err_raw'] < r['err_comp'] for r in group)} |"
        )
    return lines + [""]


def _mean_top(arm: dict[str, dict], ids: list[str]) -> float:
    values = [arm[i]["retrieval"]["mean_top_score"] for i in ids if arm[i].get("retrieval")]
    return sum(values) / len(values) if values else float("nan")


if __name__ == "__main__":
    raise SystemExit(main())
