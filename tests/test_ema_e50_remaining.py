import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from robot_memory.task_roster import EVAL_TASKS
from eval_ema_e50_remaining import EXPECTED_COMPRESSOR_SHA, METHOD, remaining_eval_tasks
from run_ema_holdout10_continual import EXPECTED_COMPRESSOR_SHA as CONTINUAL_SHA


HOLDOUT = [
    "dial-turn-v3",
    "disassemble-v3",
    "drawer-open-v3",
    "hammer-v3",
    "handle-pull-v3",
    "plate-slide-back-v3",
    "plate-slide-v3",
    "push-wall-v3",
    "reach-v3",
    "sweep-into-v3",
]


def test_remaining_eval_tasks_are_eval_roster_minus_holdout():
    remaining = remaining_eval_tasks(HOLDOUT)
    assert len(EVAL_TASKS) == 35
    assert len(remaining) == 25
    assert set(remaining).isdisjoint(HOLDOUT)
    assert set(remaining) | set(HOLDOUT) == set(EVAL_TASKS)


def test_remaining_eval_uses_holdout_ema_compressor_and_intention():
    assert METHOD == "intention_k3"
    assert EXPECTED_COMPRESSOR_SHA == CONTINUAL_SHA
    assert EXPECTED_COMPRESSOR_SHA == "f6cb93f628b958c566ad63ec6d1da4bf54e93052bd7c6cc4b6cf178a770913b9"
