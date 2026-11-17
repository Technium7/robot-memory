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


if __name__ == "__main__":
    success_bars()
    divergence_lines()
    replan_gate_bars()
    print("wrote held_out_summary_success.png, held_out_summary_divergence.png and held_out_summary_replan.png")
