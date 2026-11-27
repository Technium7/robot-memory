"""Arms and slice rules for the 35-task cross-task memory evaluation.

The frozen SmolVLA, the EMA compressor, and the shared 50-episode bank stay
as they are. A query never retrieves its own task. ``online_eval[60:100]`` on
the eight diagnostic tasks stays unused until the method is frozen.
"""

from __future__ import annotations

from robot_memory.adaptive_steering import gamma_schedule
from robot_memory.heldout import DIAGNOSTIC_TASKS, twin_of
from robot_memory.task_roster import EVAL_TASKS

STAGE_A1_ARMS = ("B20", "T20", "I20")
REPLAN10_ARMS = ("B10", "I10-2", "I10-3", "I10-5", "I10-10", "I10-2-H5", "I10-3-H5")
SCREEN_EPISODES = 30
RESERVED_DIAGNOSTIC_OFFSET = 60

# Name stems checked in order. A more specific stem has to come first.
_FAMILY_STEMS = (
    ("plate-slide", "plate-slide"),
    ("stick-", "stick"),
    ("coffee-", "coffee"),
    ("peg-", "peg"),
    ("pick-place", "pick-place"),
    ("pick-out", "pick-out"),
    ("handle-", "handle"),
    ("door-", "door"),
    ("drawer-", "drawer"),
    ("window-", "window"),
    ("faucet-", "faucet"),
    ("button-", "button"),
    ("reach", "reach"),
    ("sweep", "sweep"),
    ("push", "push"),
    ("disassemble", "assembly"),
    ("assembly", "assembly"),
)


def _arm(**overrides) -> dict:
    spec = {
        "replan": 20,
        "prefix": 5,
        "retrieval": "top1",
        "top_k": 1,
        "temperature": 1.0,
        "every": 1,
        "gripper": "both",
        "mask": "hard",
        "exponent": "base",
        "consensus": 0.0,
        "memory_scale": 0.5,
        "candidate_m": 50,
        "kind": "top1",
        "signal": "cosine",
        "blend": "top1",
        "abstain": False,
        "distance": "dtw",
        "intention_actions": "raw",
        "prior_actions": "raw",
        "rerank_horizon": None,
        "fixed_exponent": None,
        "record_direction": False,
    }
    spec.update(overrides)
    if spec["kind"] == "base":
        spec["prefix"] = 0
        spec["retrieval"] = "none"
        spec["exponent"] = "none"
        spec["memory_scale"] = 0.0
        spec["candidate_m"] = None
    if spec["rerank_horizon"] is None and spec["kind"] == "rerank":
        spec["rerank_horizon"] = int(spec["prefix"])
    spec["duty_cycle"] = 0.0 if int(spec["prefix"]) == 0 else float(spec["prefix"]) / float(spec["replan"])
    return spec


def _intention(replan: int, prefix: int, rerank_horizon: int | None = None) -> dict:
    return _arm(
        replan=replan,
        prefix=prefix,
        kind="rerank",
        retrieval="direction",
        signal="direction",
        candidate_m=50,
        memory_scale=0.5,
        rerank_horizon=int(prefix if rerank_horizon is None else rerank_horizon),
        intention_actions="raw",
        prior_actions="raw",
    )


ARMS: dict[str, dict] = {
    "B20": _arm(kind="base", replan=20),
    "T20": _arm(kind="top1", replan=20, prefix=5, retrieval="top1", memory_scale=0.5, record_direction=True),
    "I20": _intention(20, 5),
    "B10": _arm(kind="base", replan=10),
    "I10-2": _intention(10, 2),
    "I10-3": _intention(10, 3),
    "I10-5": _intention(10, 5),
    "I10-10": _intention(10, 10),
    "I10-2-H5": _intention(10, 2, rerank_horizon=5),
    "I10-3-H5": _intention(10, 3, rerank_horizon=5),
}


def exponent_schedule(rate: float, fixed: float | None) -> str:
    """``clip(r, 0.05, 4)`` unless ``fixed`` selects one task-independent exponent."""
    if fixed is None:
        return gamma_schedule(rate)
    value = float(fixed)
    if value <= 0.0:
        raise ValueError(f"fixed exponent must be positive, got {fixed}")
    return f"pow:{value:.8f}"


def assert_slice_allowed(task: str, offset: int, *, allow_reserved: bool = False) -> str:
    """Label the episode slice and refuse the reserved diagnostic tail."""
    if int(offset) < 0:
        raise ValueError(f"offset must be non-negative, got {offset}")
    if task in DIAGNOSTIC_TASKS and int(offset) >= RESERVED_DIAGNOSTIC_OFFSET and not allow_reserved:
        raise ValueError(
            f"{task} offset {offset} reaches online_eval[{RESERVED_DIAGNOSTIC_OFFSET}:100], "
            "which stays unused until the method is frozen"
        )
    if task in DIAGNOSTIC_TASKS and int(offset) == 0:
        return "development"
    if task in DIAGNOSTIC_TASKS and int(offset) >= 30:
        return "validation"
    if task in EVAL_TASKS:
        return "screening"
    return "other"


def allowed_memory_tasks(bank_tasks: list[str], query_task: str) -> list[str]:
    """Tasks a query may retrieve. The query task is always removed."""
    allowed = sorted({str(task) for task in bank_tasks if str(task) != query_task})
    if query_task in allowed or not allowed:
        raise ValueError(f"no cross-task memories remain for {query_task}")
    return allowed


def task_family(task: str) -> str:
    """Coarse name family used only as a descriptive transfer label."""
    stem = task.removesuffix("-v3")
    for prefix, family in _FAMILY_STEMS:
        if stem.startswith(prefix):
            return family
    return stem


def transfer_relation(query_task: str, source_task: str) -> str:
    """Descriptive relation between a query and the task that supplied the memory."""
    if source_task == query_task:
        return "same-task"
    if twin_of(query_task) == source_task:
        return "opposite-pair"
    if task_family(query_task) == task_family(source_task):
        return "same-family"
    return "other"
