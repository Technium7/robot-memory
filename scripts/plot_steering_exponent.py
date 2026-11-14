#!/usr/bin/env python3
"""Compare the bounded steering exponent with the published alpha(p) curve.

The new curve is drawn at retrieval cosine 1. Probe points are the best
exponent on the 60 calibration episodes, not a new fit.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.adaptive_steering import alpha_from_success, steering_exponent  # noqa: E402
from robot_memory.paths import reports_dir, results_dir  # noqa: E402


def main() -> int:
    summary = json.loads(
        (results_dir() / "general_task_benchmark" / "exponent_sweep" / "summary.json").read_text()
    )
    rates = []
    chosen = []
    for row in summary["tasks"]:
        best = max(probe["n_success"] for probe in row["probes"])
        for probe in row["probes"]:
            if probe["n_success"] == best:
                rates.append(float(row["p_calibration"]))
                chosen.append(float(probe["alpha"]))
    grid = np.linspace(0.0, 1.0, 400)
    current = [alpha_from_success(float(value)) for value in grid]
    proposed = [steering_exponent(float(value), 1.0) for value in grid]
    figure, axis = plt.subplots(figsize=(7.2, 4.8))
    axis.plot(grid, current, color="black", linewidth=1.4, label="current alpha(p)")
    axis.plot(grid, proposed, color="tab:blue", linewidth=1.4, label="new exponent, cosine = 1")
    axis.scatter(rates, chosen, s=28, color="tab:orange", zorder=3, label="best calibration probe")
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 3.5)
    axis.set_xlabel("Base success rate")
    axis.set_ylabel("Steering exponent")
    axis.set_title("Steering exponent against base success")
    axis.legend(frameon=False)
    figure.tight_layout()
    path = reports_dir() / "general_task_benchmark" / "exponent_comparison.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
