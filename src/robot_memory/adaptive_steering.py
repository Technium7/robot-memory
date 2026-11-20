"""Task-level steering exponent from an unsteered base success rate.

The default schedule divides the base success rate by the retrieval cosine
and keeps the exponent inside ``[0.05, 2]``. The flow weight stays 1:

    p = clip(r / beta, 0.05, 2)
    gamma(t) = t ** p

``r`` is the calibration or base success rate, not an online-test outcome.
``beta`` is the cosine similarity of the retrieved memory. A call with no
cosine uses ``beta = 1``. A non-positive cosine is treated as a vanishing
positive similarity, so the exponent takes the upper cap when ``r > 0``. The
published logistic that anchored peg-insert-side at 0.5 and push-wall at 2.0
is kept as ``alpha_from_success`` for the frozen general-task manifest.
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

# Default exponent is r / cosine, clipped to this closed interval.
EXPONENT_FLOOR = 0.05
EXPONENT_CAP = 2.0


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


def steering_exponent(
    success_rate: float,
    cosine: float | None = None,
    gain: float | None = None,
    *,
    cap: float | None = None,
) -> float:
    """Return ``p = clip(r / beta, 0.05, cap)``.

    ``r`` is the base or calibration success rate. ``beta`` is ``cosine``, the
    retrieval similarity. Omitting ``cosine`` uses ``beta = 1``. A non-positive
    cosine uses the upper cap when ``r > 0`` and the lower cap when ``r`` is 0.
    ``gain`` is ignored and remains so older call sites keep working. The
    default cap is 2. A caller can raise it, for example to 4.
    """
    del gain
    rate = float(success_rate)
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"success rate must be in [0, 1], got {rate}")
    high = EXPONENT_CAP if cap is None else float(cap)
    if not math.isfinite(high) or high < EXPONENT_FLOOR:
        raise ValueError(f"exponent cap must be at least {EXPONENT_FLOOR}, got {cap}")
    beta = 1.0 if cosine is None else float(cosine)
    if not math.isfinite(beta):
        raise ValueError(f"cosine similarity must be finite, got {cosine}")
    if beta <= 0.0:
        raw = math.inf if rate > 0.0 else 0.0
    else:
        raw = rate / beta
    return float(min(max(raw, EXPONENT_FLOOR), high))


def gamma_schedule(success_rate: float) -> str:
    """Schedule string accepted by the flow integrator.

    A positive exponent is ``pow:<exponent>``. A zero exponent is ``constant``,
    which is ``gamma = 1``.
    """
    exponent = steering_exponent(success_rate)
    if exponent <= 0.0:
        return "constant"
    return f"pow:{exponent:.8f}"


def steering_record(task: str, successes: int, n_episodes: int) -> dict[str, Any]:
    """Freeze one task's default exponent from its calibration counts."""
    if n_episodes < 1:
        raise ValueError("calibration needs at least one episode")
    if not 0 <= successes <= n_episodes:
        raise ValueError(f"successes must be in [0, {n_episodes}], got {successes}")
    rate = successes / n_episodes
    exponent = steering_exponent(rate)
    return {
        "task": task,
        "p_calibration": rate,
        "n_calibration_episodes": int(n_episodes),
        "n_calibration_successes": int(successes),
        "alpha": exponent,
        "beta": BETA,
        "schedule": gamma_schedule(rate),
        "similarity_beta": False,
        "cosine_gamma": False,
    }
