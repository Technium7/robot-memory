"""Arm definitions and scheduling for the cross-task smoothness runs.

``rho = K / (N M)`` is the fraction of executed positions whose flow step is
directly masked toward memory. The action expert still attends over the whole
chunk, so this is not a claim that the other positions are independent of the
steered ones.
"""

from __future__ import annotations

FIRST_WAVE = ("B20", "A3", "A5", "A6", "A8", "A9", "O1", "O2")

DIAGNOSTIC_PLOTS = (
    "stick-push-v3",
    "sweep-into-v3",
    "hand-insert-v3",
    "coffee-push-v3",
    "peg-insert-side-v3",
)


def memory_due(replan_index: int, every: int) -> bool:
    """True when this replan, counted from zero at the episode start, uses memory."""
    if int(every) < 1:
        raise ValueError(f"intervention interval must be positive, got {every}")
    if int(replan_index) < 0:
        raise ValueError(f"replan index must be non-negative, got {replan_index}")
    return int(replan_index) % int(every) == 0


def duty_cycle(prefix: int, replan: int, every: int) -> float:
    """Nominal fraction of executed positions inside the steering mask."""
    if int(replan) < 1 or int(every) < 1:
        raise ValueError(f"replan and intervention interval must be positive, got {replan}, {every}")
    if int(prefix) < 0:
        raise ValueError(f"prefix must be non-negative, got {prefix}")
    return float(prefix) / float(int(replan) * int(every))


def _arm(**overrides) -> dict:
    arm = {
        "replan": 20,
        "prefix": 0,
        "retrieval": "none",
        "top_k": 1,
        "temperature": 0.05,
        "every": 1,
        "gripper": "both",
        "mask": "hard",
        "consensus": 0.5,
        "one_per_episode": False,
        "intent": False,
        "exponent": "cosine",
    }
    arm.update(overrides)
    if arm["retrieval"] == "none":
        arm["prefix"] = 0
        arm["exponent"] = "none"
    if arm["retrieval"] == "oracle":
        arm["exponent"] = "base"
    arm["duty_cycle"] = 0.0 if int(arm["prefix"]) == 0 else duty_cycle(arm["prefix"], arm["replan"], arm["every"])
    return arm


# Exponent ``cosine`` is p = clip(r / top-1 cosine). ``base`` is p = clip(r / 1),
# which is the oracle schedule. A5b and A9b are the matched-strength controls.
ARMS: dict[str, dict] = {
    "B50": _arm(replan=50, retrieval="none"),
    "B20": _arm(replan=20, retrieval="none"),
    "B10": _arm(replan=10, retrieval="none"),
    "A1": _arm(replan=50, prefix=10, retrieval="top1"),
    "A2": _arm(replan=50, prefix=10, retrieval="softmax", top_k=3),
    "A3": _arm(replan=20, prefix=10, retrieval="top1"),
    "A4": _arm(replan=20, prefix=10, retrieval="softmax", top_k=3),
    "A5": _arm(replan=20, prefix=5, retrieval="top1"),
    "A6": _arm(replan=20, prefix=4, retrieval="top1"),
    "A7": _arm(replan=20, prefix=2, retrieval="top1"),
    "A8": _arm(replan=20, prefix=5, retrieval="uniform", top_k=3),
    "A9": _arm(replan=20, prefix=5, retrieval="softmax", top_k=3),
    "A10": _arm(replan=20, prefix=5, retrieval="consensus", top_k=3, consensus=0.5),
    "A11": _arm(replan=20, prefix=5, retrieval="softmax", top_k=3, gripper="xyz"),
    "A12": _arm(replan=20, prefix=10, retrieval="top1", every=2),
    "A13": _arm(replan=20, prefix=10, retrieval="softmax", top_k=3, every=2),
    "A14": _arm(replan=20, prefix=10, retrieval="softmax", top_k=3, every=3),
    "A15": _arm(replan=10, prefix=2, retrieval="top1"),
    "A16": _arm(replan=10, prefix=2, retrieval="softmax", top_k=3),
    "O1": _arm(replan=20, prefix=5, retrieval="oracle"),
    "O2": _arm(replan=20, prefix=10, retrieval="oracle"),
    "A5b": _arm(replan=20, prefix=5, retrieval="top1", exponent="base"),
    "A9b": _arm(replan=20, prefix=5, retrieval="softmax", top_k=3, exponent="base"),
}


def execution_coordinates(n_steps: int, n_action_steps: int, steer_steps: int, memory_active: list[bool]):
    """Replan index, index inside the chunk, memory flag, and direct-steer flag.

    Step ``t`` belongs to replan ``t // N`` and position ``t % N``. Position
    ``k`` is directly steered only when that replan used memory and ``k < K``.
    """
    import numpy as np

    if int(n_action_steps) < 1:
        raise ValueError(f"n_action_steps must be positive, got {n_action_steps}")
    if int(n_steps) < 0:
        raise ValueError(f"n_steps must be non-negative, got {n_steps}")
    if int(steer_steps) < 0:
        raise ValueError(f"steer_steps must be non-negative, got {steer_steps}")
    steps = np.arange(int(n_steps), dtype=np.int32)
    replan, index = np.divmod(steps, int(n_action_steps))
    active = np.zeros(int(n_steps), dtype=bool)
    if n_steps:
        if int(replan[-1]) >= len(memory_active):
            raise ValueError(
                f"step {n_steps - 1} needs replan {int(replan[-1])}, but only {len(memory_active)} plans were recorded"
            )
        flags = np.asarray(list(memory_active), dtype=bool)
        active = flags[replan]
    steered = active & (index < int(steer_steps))
    return replan.astype(np.int32), index.astype(np.int32), active, steered
