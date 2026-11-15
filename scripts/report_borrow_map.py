#!/usr/bin/env python3
"""Which tasks help which: a borrow map from the held-out-task rollouts.

Reads every episode of the raw-prefix held-out-task runs (ema_conditions_raw/
exclude_task_m50 and exclude_task_m50_cosine_raw). In those runs the evaluated
task's own memories are removed, so every steering chunk comes from another
task. Each episode is assigned the source task that supplied at least
--min-share of its steering retrievals; episodes without a dominant source are
left out. A cell is (target, source): success of those episodes minus the
target's unsteered base rate.

Caveat: the source is chosen by retrieval from the scene, not assigned at
random, so a cell can partly reflect which scenes lead to that source.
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

from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS  # noqa: E402

RUNS = ("exclude_task_m50", "exclude_task_m50_cosine_raw")
TWINS = {
    "coffee-push-v3": "coffee-pull-v3", "coffee-pull-v3": "coffee-push-v3",
    "assembly-v3": "disassemble-v3", "disassemble-v3": "assembly-v3",
    "plate-slide-v3": "plate-slide-back-v3", "plate-slide-back-v3": "plate-slide-v3",
    "plate-slide-side-v3": "plate-slide-back-side-v3", "plate-slide-back-side-v3": "plate-slide-side-v3",
    "door-open-v3": "door-close-v3", "door-close-v3": "door-open-v3",
    "drawer-open-v3": "drawer-close-v3", "drawer-close-v3": "drawer-open-v3",
    "window-open-v3": "window-close-v3", "window-close-v3": "window-open-v3",
    "stick-push-v3": "stick-pull-v3", "stick-pull-v3": "stick-push-v3",
    "faucet-open-v3": "faucet-close-v3", "faucet-close-v3": "faucet-open-v3",
}
BLUE, MID, RED = "#2a78d6", "#f0efec", "#e34948"  # diverging pair: helps / no change / hurts


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-share", type=float, default=0.6)
    parser.add_argument("--min-episodes", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "raw_vs_compressed" / "borrow_map.md")
    args = parser.parse_args()
    apply_default_env()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    bench = results_dir() / "general_task_benchmark"
    base = {r["task"]: r["base_successes"] / r["base_episodes"] for r in json.loads((bench / "summary.json").read_text())["tasks"]}
    cells: dict[tuple[str, str], list[bool]] = defaultdict(list)
    cosines: dict[tuple[str, str], list[float]] = defaultdict(list)
    total = assigned = 0
    for run in RUNS:
        for path in sorted((bench / "ema_conditions_raw" / run).glob("*.jsonl")):
            target = path.stem
            for line in filter(str.strip, path.read_text().splitlines()):
                row = json.loads(line)
                picks = row["picks"]
                total += 1
                source, k = Counter(p["raw"]["task"] for p in picks).most_common(1)[0]
                if k / len(picks) < args.min_share:
                    continue
                assigned += 1
                cells[(target, source)].append(bool(row["success"]))
                cosines[(target, source)].extend(p["raw"]["cosine"] for p in picks if p["raw"]["task"] == source)

    pairs = []
    for (target, source), outcomes in cells.items():
        n = len(outcomes)
        if n < args.min_episodes:
            continue
        k = sum(outcomes)
        lo, hi = _wilson(k, n)
        verdict = "helps" if lo > base[target] else "hurts" if hi < base[target] else "unclear"
        pairs.append(
            {
                "target": target, "source": source, "n": n, "success": k / n, "base": base[target],
                "delta": k / n - base[target], "lo": lo, "hi": hi, "verdict": verdict,
                "twin": TWINS.get(target) == source,
                "raw_cos": sum(cosines[(target, source)]) / len(cosines[(target, source)]),
            }
        )

    # Heatmap: rows = target, columns = source, both in roster order sorted by name so twins sit together.
    tasks = sorted(EVAL_TASKS)
    index = {t: i for i, t in enumerate(tasks)}
    grid = np.full((len(tasks), len(tasks)), np.nan)
    for p in pairs:
        grid[index[p["target"]], index[p["source"]]] = p["delta"]
    cmap = LinearSegmentedColormap.from_list("borrow", [RED, MID, BLUE])
    cmap.set_bad("#fcfcfb")
    fig, ax = plt.subplots(figsize=(11, 10), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    image = ax.imshow(grid, cmap=cmap, norm=TwoSlopeNorm(vmin=-0.8, vcenter=0.0, vmax=0.8), aspect="equal")
    for i in range(len(tasks)):
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, hatch="////", edgecolor="#d0cfcb", linewidth=0))
    for p in pairs:
        if p["verdict"] != "unclear":
            ax.plot(index[p["source"]], index[p["target"]], marker="o", markersize=3, color="#1a1a19")
    names = [t.removesuffix("-v3") for t in tasks]
    ax.set_xticks(range(len(tasks)), names, rotation=90, fontsize=7, color="#5f5e5a")
    ax.set_yticks(range(len(tasks)), names, fontsize=7, color="#5f5e5a")
    ax.set_xlabel("Source task (memory borrowed from)", color="#3d3d3a")
    ax.set_ylabel("Target task (being solved)", color="#3d3d3a")
    ax.set_title("Borrowing another task's memory: success minus base", color="#1a1a19", fontsize=12, loc="left")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    bar = fig.colorbar(image, ax=ax, shrink=0.6, pad=0.02)
    bar.set_label("Success − base (blue helps, red hurts)", color="#3d3d3a")
    bar.outline.set_visible(False)
    fig.text(
        0.01, 0.01,
        f"Cells with ≥{args.min_episodes} episodes whose steering came ≥{args.min_share:.0%} from one source. "
        "Dot: 95% interval excludes base. Hatched: own task (removed from the bank). Blank: never the dominant source.",
        fontsize=7, color="#5f5e5a",
    )
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    png = args.output.with_suffix(".png")
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)

    def table(rows: list[dict]) -> list[str]:
        out = ["| Target ← source | Episodes | Success | Base | Change | 95% interval | Raw cosine |", "|---|---:|---:|---:|---:|---|---:|"]
        for p in rows:
            out.append(
                f"| {p['target'].removesuffix('-v3')} ← {p['source'].removesuffix('-v3')}{' (twin)' if p['twin'] else ''} | {p['n']} | "
                f"{p['success']:.2f} | {p['base']:.2f} | {p['delta']:+.2f} | {p['lo']:.2f}–{p['hi']:.2f} | {p['raw_cos']:.3f} |"
            )
        return out

    helps = sorted((p for p in pairs if p["verdict"] == "helps"), key=lambda p: -p["delta"])
    hurts = sorted((p for p in pairs if p["verdict"] == "hurts"), key=lambda p: p["delta"])
    twins = sorted((p for p in pairs if p["twin"]), key=lambda p: p["delta"])
    cos_help = [p["raw_cos"] for p in helps]
    cos_hurt = [p["raw_cos"] for p in hurts]
    lines = [
        "# Borrow map: which tasks' memories help which",
        "",
        "From the raw-prefix rollouts with the evaluated task's own memories removed from the shared 50-episode bank",
        f"(`ema_conditions_raw/{RUNS[0]}` with Xing's `clip(r / b, 0.05, 2)` exponent and `{RUNS[1]}` with the cosine-only",
        f"exponent; {total} episodes). Each episode is credited to the source task that supplied at least {args.min_share:.0%}",
        f"of its steering retrievals ({assigned} episodes, {assigned / total:.0%}). A pair counts as **helps** or **hurts** when the 95%",
        "Wilson interval of its success rate lies entirely above or below the target's unsteered base rate.",
        "",
        "Caveat: the source is chosen by retrieval from the scene, not assigned at random, so a pair can partly reflect",
        "which scenes lead to that source. Small pairs (under about 15 episodes) are tentative.",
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
        "Helpful sources share the target's motion: pushing an object into a slot (sweep-into ↔ hand-insert), the same",
        "tool use (stick-push ← stick-pull), or the same pick with an added obstacle (pick-place-wall ← pick-place).",
        "",
        "## Opposite-direction twins",
        "",
        "Same objects and scene, opposite motion. The prefix (and the compressor) see them as near-identical, so they are",
        "retrieved first, and they almost always hurt. The one exception is stick-push ← stick-pull, and only in that",
        "direction: stick-pull ← stick-push does not help. Grasping the stick is most of both tasks, which may be why.",
        "",
        *table(twins),
        "",
        "## Pairs that hurt",
        "",
        *table(hurts),
        "",
        "## Similarity does not tell them apart",
        "",
        f"Mean raw-prefix cosine of the retrievals: helpful pairs {np.mean(cos_help):.3f} "
        f"(range {min(cos_help):.3f}–{max(cos_help):.3f}), harmful pairs {np.mean(cos_hurt):.3f} "
        f"(range {min(cos_hurt):.3f}–{max(cos_hurt):.3f}). The ranges overlap almost completely. Offline tests on the",
        "regenerated per-token prefix (`intent_keys_offline.md`) show the instruction tokens do not separate twins either, and",
        "the base VLA's own plan is closer to the expert motion than any borrowed memory (`vla_veto_offline.md`), yet",
        "stick-push ← stick-pull still lifts success from 0.08 to 0.50 online. Which borrows help is only visible from outcomes.",
        "",
    ]
    args.output.write_text("\n".join(lines))
    args.output.with_suffix(".json").write_text(json.dumps(pairs, indent=1))
    print(f"Wrote {args.output} and {png}")
    print(f"{len(pairs)} pairs: {len(helps)} help, {len(hurts)} hurt; episodes {assigned}/{total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
