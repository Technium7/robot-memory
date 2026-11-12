"""Task-level steering exponent from an unsteered calibration success rate.

The exponent is fixed once per task:

    alpha(p) = 0.3 + 3.0 / (1 + exp(-6.92219361 * (p - 0.71124581)))
    gamma(t) = t ** alpha(p)
    beta = 1

``p`` is the calibration success rate, not an online-test outcome. The logistic
approaches 0.3 and 3.3 outside the unit interval. On [0, 1] it stays strictly
inside those bounds, including at zero success. Peg-insert-side at p = 0.33 and
push-wall at p = 0.75 are the calibration anchors, near 0.5 and 2.0.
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

# The squared schedule rises with calibration success. A shared-bank comparison
# on the seven highest-success tasks put a constant exponent of 0.5 above both
# this uncapped schedule and a constant 0.15, so the curve is not allowed past 0.5.
EXPONENT_LOW = 0.15
EXPONENT_HIGH = 0.5
EXPONENT_GAIN = 1.5
COSINE_FLOOR = 0.4


def alpha_from_success(success_rate: float) -> float:
    """Return the polynomial exponent for one task. ``success_rate`` is in [0, 1]."""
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


def steering_exponent(success_rate: float, cosine: float, gain: float = EXPONENT_GAIN) -> float:
    """Square the shifted success rate and clip the exponent to ``[0.15, 0.5]``.

    ``a = gain * ((success_rate + 0.1) / cosine) ** 2``. Retrieval cosine below
    0.4 is lifted to 0.4. At cosine 1 the raw value reaches 0.5 near a base
    rate of 0.48 and stays there, which is the constant exponent that beat both
    the uncapped square and a constant 0.15 on the high-success tasks. The
    published ``alpha(p)`` curve is a separate schedule and is not changed here.
    """
    import numpy as np

    beta = max(float(cosine), COSINE_FLOOR)
    raw = gain * ((float(success_rate) + 0.1) / beta) ** 2
    return float(np.clip(raw, EXPONENT_LOW, EXPONENT_HIGH))


def gamma_schedule(success_rate: float) -> str:
    """Schedule string accepted by the flow integrator, ``pow:<exponent>``."""
    exponent = alpha_from_success(success_rate)
    return f"pow:{exponent:.8f}"


def steering_record(task: str, successes: int, n_episodes: int) -> dict[str, Any]:
    """Freeze one task's exponent from its calibration counts."""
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
