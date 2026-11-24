#!/usr/bin/env python3
"""Borrow map for a held-out borrowing run (``scripts/eval_heldout_borrowing.py``, own memory excluded).

Each episode is credited to the source task that supplied at least ``--min-share`` of its
steered chunks (the ``sources`` field). A cell (target, source) is the success of those
episodes minus the target's published 100-episode base rate. A pair *helps* or *hurts*
when the 95% Wilson interval of its success lies entirely above or below that base.

Caveat: the source is chosen by retrieval from the scene, not assigned at random, so a
cell can partly reflect which scenes lead to that source.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS  # noqa: E402

TWINS = {
    "coffee-push-v3": "coffee-pull-v3", "coffee-pull-v3": "coffee-push-v3",
    "assembly-v3": "disassemble-v3", "disassemble-v3": "assembly-v3",
    "plate-slide-v3": "plate-slide-back-v3", "plate-slide-back-v3": "plate-slide-v3",
    "push-v3": "push-back-v3", "push-back-v3": "push-v3",
    "stick-push-v3": "stick-pull-v3", "stick-pull-v3": "stick-push-v3",
}
BLUE, MID, RED, INK, MUTED, SURFACE = "#2a78d6", "#f0efec", "#e34948", "#1a1a19", "#5f5e5a", "#fcfcfb"


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="cross_task", help="Folder under heldout_borrowing/.")
    parser.add_argument("--label", default="Xing's cross-task EMA key")
    parser.add_argument("--min-share", type=float, default=0.6)
    parser.add_argument("--min-episodes", type=int, default=5)
    args = parser.parse_args()
    apply_default_env()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    from eval_ema_conditions import _published_rates

    bench = results_dir() / "general_task_benchmark"
    base = {t: float(r["base_success_rate"]) for t, r in _published_rates(bench).items()}
    run_dir = bench / "heldout_borrowing" / args.run / "exclude"
    out_dir = ROOT / "reports" / "heldout_borrowing"
    out_dir.mkdir(parents=True, exist_ok=True)
    cells: dict[tuple[str, str], list[bool]] = defaultdict(list)
    by_source: dict[str, list[float]] = defaultdict(list)
    total = assigned = 0
    successes = Counter()
    for path in sorted(run_dir.glob("*.jsonl")):
        target = path.stem
        for row in map(json.loads, filter(str.strip, path.read_text().splitlines())):
            total += 1
            successes[target] += bool(row["success"])
            sources = [s for s in row.get("sources") or [] if s]
            if not sources:
                continue
            source, k = Counter(sources).most_common(1)[0]
            if k / len(sources) < args.min_share:
                continue
            assigned += 1
            cells[(target, source)].append(bool(row["success"]))
            by_source[source].append(float(row["success"]) - base[target])

    pairs = []
    for (target, source), outcomes in cells.items():
        n = len(outcomes)
        if n < args.min_episodes:
            continue
        k = sum(outcomes)
        lo, hi = _wilson(k, n)
        verdict = "helps" if lo > base[target] else "hurts" if hi < base[target] else "unclear"
        pairs.append({"target": target, "source": source, "n": n, "success": k / n, "base": base[target],
                      "delta": k / n - base[target], "lo": lo, "hi": hi, "verdict": verdict,
                      "twin": TWINS.get(target) == source})

    tasks = sorted(EVAL_TASKS)
    index = {t: i for i, t in enumerate(tasks)}
    grid = np.full((len(tasks), len(tasks)), np.nan)
    for p in pairs:
        grid[index[p["target"]], index[p["source"]]] = p["delta"]
    cmap = LinearSegmentedColormap.from_list("borrow", [RED, MID, BLUE])
    cmap.set_bad(SURFACE)
    fig, ax = plt.subplots(figsize=(11, 10), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    image = ax.imshow(grid, cmap=cmap, norm=TwoSlopeNorm(vmin=-0.8, vcenter=0.0, vmax=0.8), aspect="equal")
    for i in range(len(tasks)):
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, hatch="////", edgecolor="#d0cfcb", linewidth=0))
    for p in pairs:
        if p["verdict"] != "unclear":
            ax.plot(index[p["source"]], index[p["target"]], marker="o", markersize=3, color=INK)
        if p["twin"]:
            ax.add_patch(plt.Rectangle((index[p["source"]] - 0.5, index[p["target"]] - 0.5), 1, 1, fill=False,
                                       edgecolor=INK, linewidth=1.2))
    names = [t.removesuffix("-v3") for t in tasks]
    ax.set_xticks(range(len(tasks)), names, rotation=90, fontsize=7, color=MUTED)
    ax.set_yticks(range(len(tasks)), names, fontsize=7, color=MUTED)
    ax.set_xlabel("Source task (memory borrowed from)", color="#3d3d3a")
    ax.set_ylabel("Target task (being solved, own memory removed)", color="#3d3d3a")
    ax.set_title(f"Held-out borrowing with {args.label}: success minus base", color=INK, fontsize=12, loc="left")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    bar = fig.colorbar(image, ax=ax, shrink=0.6, pad=0.02)
    bar.set_label("Success − base (blue helps, red hurts)", color="#3d3d3a")
    bar.outline.set_visible(False)
    fig.text(0.01, 0.01,
             f"Cells: ≥{args.min_episodes} episodes whose steering came ≥{args.min_share:.0%} from one source. "
             "Dot: 95% interval excludes base. Outlined: opposite-direction twin. Hatched: own task (removed).",
             fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    png = out_dir / f"borrow_map_{args.run}.png"
    fig.savefig(png, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)

    def table(rows: list[dict]) -> list[str]:
        out = ["| Target ← source | Episodes | Success | Base | Change | 95% interval |", "|---|---:|---:|---:|---:|---|"]
        for p in rows:
            out.append(f"| {p['target'].removesuffix('-v3')} ← {p['source'].removesuffix('-v3')}{' (twin)' if p['twin'] else ''} "
                       f"| {p['n']} | {p['success']:.2f} | {p['base']:.2f} | {p['delta']:+.2f} | {p['lo']:.2f}–{p['hi']:.2f} |")
        return out

    helps = sorted((p for p in pairs if p["verdict"] == "helps"), key=lambda p: -p["delta"])
    hurts = sorted((p for p in pairs if p["verdict"] == "hurts"), key=lambda p: p["delta"])
    twins = sorted((p for p in pairs if p["twin"]), key=lambda p: p["delta"])
    sources = sorted(((s, len(v), float(np.mean(v))) for s, v in by_source.items() if len(v) >= 10), key=lambda r: r[2])
    mean_success = sum(successes.values()) / total
    mean_base = float(np.mean([base[t] for t in successes]))
    lines = [
        f"# Borrow map: {args.label}, own memory removed",
        "",
        f"Run `heldout_borrowing/{args.run}`: all 35 evaluation tasks, first 30 test episodes each ({total} episodes), the shared",
        "50-episode bank without the evaluated task, r/b steering (Xing's `ema_conditions` protocol). Mean success",
        f"**{mean_success:.2f}** vs published base {mean_base:.2f}. Each episode is credited to the source that supplied at least",
        f"{args.min_share:.0%} of its steered chunks ({assigned} episodes, {assigned / total:.0%}). A pair **helps** or **hurts** when the 95%",
        "Wilson interval of its success lies entirely above or below the target's base rate.",
        "",
        "Caveat: the source is chosen by retrieval from the scene, not assigned at random. Pairs under about 15 episodes are tentative.",
        "",
        f"![Borrow map]({png.name})",
        "",
        f"**{len(pairs)} pairs** with at least {args.min_episodes} episodes: {len(helps)} help, {len(hurts)} hurt, "
        f"{len(pairs) - len(helps) - len(hurts)} unclear.",
        "",
        "## Pairs that help",
        "",
        *table(helps),
        "",
        "## Opposite-direction twins",
        "",
        *table(twins),
        "",
        "## Pairs that hurt",
        "",
        *table(hurts),
        "",
        "## Sources: average effect when they dominate an episode",
        "",
        "| Source | Episodes | Mean success − target base |",
        "|---|---:|---:|",
        *[f"| {s.removesuffix('-v3')} | {n} | {m:+.2f} |" for s, n, m in sources],
        "",
        "## Reproduce",
        "",
        "```bash",
        f"python scripts/report_heldout_borrow_map.py --run {args.run}",
        "```",
    ]
    md = out_dir / f"borrow_map_{args.run}.md"
    md.write_text("\n".join(lines) + "\n")
    print(f"wrote {md} and {png}: {len(pairs)} pairs, {len(helps)} help, {len(hurts)} hurt; {assigned}/{total} episodes assigned")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
