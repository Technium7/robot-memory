import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from robot_memory.linear_projections import DEFAULT_PROJECTION_WIDTH
from robot_memory.task_roster import EVAL_TASKS
from eval_pca8_e50_remaining import (
    EXPECTED_PCA_TRAIN_ROWS,
    EXPECTED_PCA_TRAIN_TASKS,
    remaining_eval_tasks,
)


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
    assert len(HOLDOUT) == 10
    assert len(remaining) == 25
    assert set(remaining).isdisjoint(HOLDOUT)
    assert set(remaining) | set(HOLDOUT) == set(EVAL_TASKS)
    assert remaining == [task for task in EVAL_TASKS if task not in set(HOLDOUT)]


def test_default_projection_is_pca8():
    assert DEFAULT_PROJECTION_WIDTH == 8
    assert EXPECTED_PCA_TRAIN_ROWS == 125386
    assert EXPECTED_PCA_TRAIN_TASKS == 40
