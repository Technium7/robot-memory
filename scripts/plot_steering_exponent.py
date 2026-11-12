#!/usr/bin/env python3
"""Plot the steering exponent against base success at retrieval cosine 1.

The previous square climbed past 1 on high-success tasks. The current curve
uses the same square and stops at 0.5, the constant exponent that won on those
tasks.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.adaptive_steering import (  # noqa: E402
    EXPONENT_GAIN,
    EXPONENT_HIGH,
    EXPONENT_LOW,
    steering_exponent,
)
from robot_memory.paths import reports_dir  # noqa: E402


def _previous_square(success_rate: float, cosine: float = 1.0) -> float:
    """Uncapped square used before the 0.5 ceiling, still floored at 0.15."""
    beta = max(float(cosine), 0.4)
    raw = EXPONENT_GAIN * ((float(success_rate) + 0.1) / beta) ** 2
    return float(np.clip(raw, EXPONENT_LOW, 2.5))


def main() -> int:
    grid = np.linspace(0.0, 1.0, 400)
    previous = [_previous_square(float(value)) for value in grid]
    current = [steering_exponent(float(value), 1.0) for value in grid]
    figure, axis = plt.subplots(figsize=(7.2, 4.8))
    axis.plot(grid, previous, color="0.45", linewidth=1.4, label="previous square, ceiling 2.5")
    axis.plot(grid, current, color="tab:blue", linewidth=1.8, label="new exponent, ceiling 0.5")
    axis.axhline(EXPONENT_HIGH, color="tab:orange", linewidth=1.0, linestyle="--", label="constant 0.5")
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 2.0)
    axis.set_xlabel("Base success rate")
    axis.set_ylabel("Steering exponent")
    axis.set_title("Steering exponent at cosine 1")
    axis.legend(frameon=False)
    figure.tight_layout()
    path = reports_dir() / "general_task_benchmark" / "exponent_comparison.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
