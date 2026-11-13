"""Task-level steering exponent from an unsteered calibration success rate.

The default schedule is a capped linear fit from the shared 50-episode
schedule grid (15 held-out tasks, ``reach`` excluded):

    alpha(p) = max(0.05, 1.37 * p - 0.29)
    gamma(t) = t ** alpha(p)
    beta = 1

``p`` is the calibration or base success rate, not an online-test outcome.
The published logistic that anchored peg-insert-side at 0.5 and push-wall at
2.0 is kept as ``alpha_from_success`` for the frozen general-task manifest.
"""

from __future__ import annotations

import math
from typing import Any

ALPHA_LOW = 0.3
ALPHA_SPAN = 3.0
ALPHA_SLOPE = 6.92219361
ALPHA_MIDPOINT = 0.71124581
ALPHA_HIGH = ALPHA_LOW + ALPHA_SPAN
BETA = 1.0

ANCHOR_PEG = (0.33, 0.5)
ANCHOR_PUSH_WALL = (0.75, 2.0)

# Previous squared schedule, kept for plots and comparisons.
EXPONENT_LOW = 0.15
EXPONENT_HIGH = 0.5
EXPONENT_GAIN = 1.5
COSINE_FLOOR = 0.4

# Default from the schedule-grid fit without reach.
EXPONENT_FIT_SLOPE = 1.37
EXPONENT_FIT_INTERCEPT = -0.29
EXPONENT_FLOOR = 0.05


def alpha_from_success(success_rate: float) -> float:
    """Return the published logistic exponent. ``success_rate`` is in [0, 1]."""
    rate = float(success_rate)
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"calibration success rate must be in [0, 1], got {rate}")
    return _alpha(rate)


def probe_exponents(alpha: float) -> tuple[float, ...]:
    """Half the prescribed exponent, the exponent, and double it.

    The three values stay positive. Rounding to 8 decimals matches the
    ``pow:`` schedule string, so a resumed probe reads the same files.
    """
    nominal = float(alpha)
    if nominal <= 0.0:
        raise ValueError(f"probe exponent must be positive, got {alpha}")
    values: list[float] = []
    for factor in (0.5, 1.0, 2.0):
        value = round(nominal * factor, 8)
        if value <= 0.0:
            raise ValueError(f"probe factor {factor} collapsed exponent {nominal}")
        if value not in values:
            values.append(value)
    return tuple(values)


def _alpha(rate: float) -> float:
    return ALPHA_LOW + ALPHA_SPAN / (1.0 + math.exp(-ALPHA_SLOPE * (rate - ALPHA_MIDPOINT)))


def steering_exponent(success_rate: float, cosine: float | None = None, gain: float | None = None) -> float:
    """Return the default capped linear exponent.

    ``alpha = max(0.05, 1.37 * p - 0.29)``. ``cosine`` and ``gain`` are ignored;
    they remain in the signature so older call sites keep working. The fit came
    from each task's best schedule on the shared 50-episode bank, with ``reach``
    left out of the regression.
    """
    del cosine, gain
    rate = float(success_rate)
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"success rate must be in [0, 1], got {rate}")
    return float(max(EXPONENT_FLOOR, EXPONENT_FIT_SLOPE * rate + EXPONENT_FIT_INTERCEPT))


def gamma_schedule(success_rate: float) -> str:
    """Schedule string accepted by the flow integrator, ``pow:<exponent>``."""
    exponent = steering_exponent(success_rate)
    return f"pow:{exponent:.8f}"


def steering_record(task: str, successes: int, n_episodes: int) -> dict[str, Any]:
    """Freeze one task's exponent from its calibration counts.

    The frozen general-task manifest still stores the published logistic
    ``alpha_from_success``. New runs that want the schedule-grid default should
    call ``steering_exponent`` directly.
    """
    if n_episodes < 1:
        raise ValueError("calibration needs at least one episode")
    if not 0 <= successes <= n_episodes:
        raise ValueError(f"successes must be in [0, {n_episodes}], got {successes}")
    rate = successes / n_episodes
    exponent = alpha_from_success(rate)
    return {
        "task": task,
        "p_calibration": rate,
        "n_calibration_episodes": int(n_episodes),
        "n_calibration_successes": int(successes),
        "alpha": exponent,
        "beta": BETA,
        "schedule": f"pow:{exponent:.8f}",
        "similarity_beta": False,
        "cosine_gamma": False,
    }
