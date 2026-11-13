#!/usr/bin/env python3
"""Plot the default capped-linear steering exponent against base success.

The schedule-grid study fit best exponent to success without ``reach``, then
floored the line at 0.05. Cosine no longer scales the default.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.adaptive_steering import (  # noqa: E402
    EXPONENT_FIT_INTERCEPT,
    EXPONENT_FIT_SLOPE,
    EXPONENT_FLOOR,
    EXPONENT_GAIN,
    EXPONENT_HIGH,
    EXPONENT_LOW,
    alpha_from_success,
    steering_exponent,
)
from robot_memory.paths import reports_dir  # noqa: E402


def _previous_square(success_rate: float, cosine: float = 1.0) -> float:
    """Squared schedule capped at 0.5, used before the schedule-grid fit."""
    beta = max(float(cosine), 0.4)
    raw = EXPONENT_GAIN * ((float(success_rate) + 0.1) / beta) ** 2
    return float(np.clip(raw, EXPONENT_LOW, EXPONENT_HIGH))


def main() -> int:
    grid = np.linspace(0.0, 1.0, 400)
    previous = [_previous_square(float(value)) for value in grid]
    published = [alpha_from_success(float(value)) for value in grid]
    current = [steering_exponent(float(value)) for value in grid]
    figure, axis = plt.subplots(figsize=(7.2, 4.8))
    axis.plot(grid, published, color="0.55", linewidth=1.2, label="published logistic")
    axis.plot(grid, previous, color="0.35", linewidth=1.4, label="previous square, ceiling 0.5")
    axis.plot(
        grid,
        current,
        color="tab:blue",
        linewidth=1.8,
        label=f"default: max({EXPONENT_FLOOR:g}, {EXPONENT_FIT_SLOPE:g}p{EXPONENT_FIT_INTERCEPT:+g})",
    )
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 2.5)
    axis.set_xlabel("Base success rate")
    axis.set_ylabel("Steering exponent")
    axis.set_title("Default steering exponent")
    axis.legend(frameon=False)
    figure.tight_layout()
    path = reports_dir() / "general_task_benchmark" / "exponent_comparison.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
