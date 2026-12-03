import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from eval_holdout10_diffusion_ablation import STEER_CUTOFF, TASKS as ABLATED_TASKS
from eval_holdout10_intention_t01 import (
    METHOD,
    STEER_TIME_MIN,
    remaining_holdout_tasks,
)


def test_remaining_holdout_tasks_drops_the_three_ablation_tasks():
    held_out = [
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
    remaining = remaining_holdout_tasks(held_out)
    assert remaining == [
        "disassemble-v3",
        "drawer-open-v3",
        "handle-pull-v3",
        "plate-slide-back-v3",
        "plate-slide-v3",
        "push-wall-v3",
        "sweep-into-v3",
    ]
    assert set(remaining) | set(ABLATED_TASKS) == set(held_out)
    assert len(remaining) == 7


def test_t01_cutoff_is_one_tenth_and_uses_intention_retrieval():
    assert METHOD == "intention_steer_t01"
    assert STEER_TIME_MIN == 0.1
    assert STEER_CUTOFF[METHOD] == 0.1
