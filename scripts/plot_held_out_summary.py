#!/usr/bin/env python3
"""Two small figures for reports/raw_vs_compressed/held_out_summary.md.

Numbers are copied from the reports they summarize (sources in comments), so
the figures do not need the raw logs.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "reports" / "raw_vs_compressed"
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#1a1a19", "#5f5e5a", "#e4e3df"
BLUE, RED, GRAY = "#2a78d6", "#e34948", "#9a9893"


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)


def success_bars() -> None:
    # 35 tasks, same first-50 online_eval episodes (cosine-only run ids); base over 100 episodes.
    rows = [
        ("Own task in bank (Xing, EMA, r/b)", 0.544, BLUE),
        ("No steering (base VLA)", 0.327, GRAY),
        ("Held out: raw prefix, cosine-only α", 0.145, RED),
        ("Held out: EMA compressor, r/b α (Xing)", 0.118, RED),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 2.6), facecolor=SURFACE)
    _style(ax)
    for i, (label, value, color) in enumerate(rows):
        ax.barh(i, value, color=color, height=0.55)
        ax.text(value + 0.01, i, f"{value:.3f}", va="center", color=INK, fontsize=9)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.65)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Mean success, 35 tasks", color=MUTED, fontsize=9)
    ax.set_title("Without its own memories, steering falls below no steering", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "held_out_summary_success.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)


def divergence_lines() -> None:
    # offline: direction agreement between the borrowed chunk and the base VLA's chunk, by thirds of the episode.
    x = [0, 1, 2]
    good = [0.52, 0.77, 0.65]
    twin = [0.25, 0.02, 0.02]
    fig, ax = plt.subplots(figsize=(5.6, 2.8), facecolor=SURFACE)
    _style(ax)
    ax.plot(x, good, color=BLUE, linewidth=2, marker="o", markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
    ax.plot(x, twin, color=RED, linewidth=2, marker="o", markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
    ax.text(2.06, good[-1], "Helpful borrows", color=INK, va="center", fontsize=9)
    ax.text(2.06, twin[-1], "Opposite twins", color=INK, va="center", fontsize=9)
    ax.axhline(0, color=GRID, linewidth=1)
    ax.set_xticks(x, ["Early", "Middle", "Late"], color=MUTED)
    ax.set_xlim(-0.15, 2.75)
    ax.set_ylim(-0.1, 1.0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel("Agreement with VLA plan", color=MUTED, fontsize=9)
    ax.set_title("Twins agree with the VLA only during the shared approach", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "held_out_summary_divergence.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)


def replan_gate_bars() -> None:
    # online, 10 gate tasks, same first 20 online_eval episodes per task in every arm (borrow_gate runs,
    # exclude_task_m50 for ungated replan 50, online base for base replan 50).
    arms = ["No steering (base)", "Borrowed steering + gate", "Borrowed steering, no gate"]
    r50 = [0.425, 0.320, 0.210]
    r25 = [0.515, 0.380, 0.265]
    fig, ax = plt.subplots(figsize=(7.2, 2.9), facecolor=SURFACE)
    _style(ax)
    h = 0.34
    for i in range(len(arms)):
        for offset, value, color in ((-h / 2 - 0.01, r50[i], GRAY), (h / 2 + 0.01, r25[i], BLUE)):
            ax.barh(i + offset, value, color=color, height=h)
            ax.text(value + 0.01, i + offset, f"{value:.2f}", va="center", color=INK, fontsize=9)
    ax.set_yticks(range(len(arms)), arms, fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.62)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Mean success, 10 tasks, 20 paired episodes each", color=MUTED, fontsize=9)
    from matplotlib.patches import Patch

    handles = [Patch(color=GRAY, label="Replan every 50 steps"), Patch(color=BLUE, label="Replan every 25 steps")]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=8, labelcolor=INK)
    ax.set_title("Faster replanning helps every arm; borrowing still trails base", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "held_out_summary_replan.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)


def share_card() -> None:
    # online, 10 gate tasks, replan 25, same 30 online_eval episodes per task in every arm
    # (borrow_gate raw_rb_cap4_gate0.4_replan25[_cut0.965], base replan 25, ungated replan 25).
    arms = [
        ("No steering", 0.490, GRAY),
        ("Cosine cutoff + gate", 0.470, BLUE),
        ("Cosine cutoff only", 0.403, RED),
        ("Gate only", 0.377, RED),
        ("No filter", 0.257, RED),
    ]
    # cutoff + gate minus no steering, per task
    deltas = sorted(
        [
            ("stick-push", 0.40), ("pick-place-wall", 0.10), ("coffee-pull", 0.07), ("sweep-into", 0.03),
            ("assembly", 0.0), ("sweep", 0.0), ("door-lock", 0.0), ("plate-slide", -0.03),
            ("disassemble", -0.10), ("coffee-push", -0.67),
        ],
        key=lambda r: -r[1],
    )
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(6.4, 7.6), facecolor=SURFACE, gridspec_kw={"height_ratios": [1, 2.1]}
    )
    fig.suptitle("Borrowing other tasks' memories, with both filters", x=0.04, ha="left", fontsize=12, color=INK,
                 fontweight="bold", y=0.985)
    fig.text(0.04, 0.95, "Level with no steering overall (0.47 vs 0.49, p = 0.60), with big swings per task",
             fontsize=9.5, color=MUTED)

    _style(top)
    for i, (label, value, color) in enumerate(arms):
        top.barh(i, value, color=color, height=0.6)
        top.text(value + 0.01, i, f"{value:.2f}", va="center", color=INK, fontsize=9.5)
    top.set_yticks(range(len(arms)), [a[0] for a in arms], fontsize=9.5, color=INK)
    top.invert_yaxis()
    top.set_xlim(0, 0.6)
    top.xaxis.grid(True, color=GRID, linewidth=0.8)
    top.set_axisbelow(True)
    top.set_title("Mean success, 10 tasks × 30 paired episodes", loc="left", fontsize=9.5, color=MUTED)

    _style(bottom)
    for i, (task, d) in enumerate(deltas):
        color = BLUE if d > 0.005 else RED if d < -0.005 else GRAY
        bottom.barh(i, d if abs(d) > 0.005 else 0.004, left=0 if abs(d) > 0.005 else -0.002, color=color, height=0.6)
        x = d + (0.02 if d >= 0 else -0.02)
        bottom.text(x, i, f"{d:+.2f}" if abs(d) > 0.005 else "0", va="center",
                    ha="left" if d >= 0 else "right", color=INK, fontsize=9)
    bottom.set_yticks(range(len(deltas)), [t for t, _ in deltas], fontsize=9.5, color=INK)
    bottom.invert_yaxis()
    bottom.axvline(0, color=MUTED, linewidth=1)
    bottom.set_xlim(-0.82, 0.55)
    bottom.xaxis.grid(True, color=GRID, linewidth=0.8)
    bottom.set_axisbelow(True)
    bottom.set_title("Change vs no steering, per task", loc="left", fontsize=9.5, color=MUTED)
    bottom.text(0.03, len(deltas) - 1, "its coffee-pull twin\npasses both filters", fontsize=8, color=MUTED, va="center")

    fig.text(0.04, 0.012,
             "Filters: retrieval cosine ≥ 0.965 and memory direction agrees with the VLA's plan. "
             "Raw VLM-prefix key, replan 25.",
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.025, 1, 0.955))
    fig.savefig(OUT / "held_out_share.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    success_bars()
    divergence_lines()
    replan_gate_bars()
    share_card()
    print("wrote held_out_summary_{success,divergence,replan}.png and held_out_share.png")
