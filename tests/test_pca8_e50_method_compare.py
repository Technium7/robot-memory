import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from robot_memory.linear_projections import DEFAULT_PROJECTION_WIDTH, DEFAULT_RETRIEVAL_ENCODER
from robot_memory.task_roster import EVAL_TASKS
from eval_holdout10_diffusion_ablation import STEER_CUTOFF
from eval_pca8_e50_method_compare import (
    ALL_METHODS,
    RUN_METHODS,
    STEER_TIME_MIN,
    method_eval_path,
    scheduled_jobs,
)
from eval_pca8_e50_remaining import remaining_eval_tasks
from eval_holdout10_intention_t01 import _eval_path as holdout_t01_path
from eval_pca8_e50_remaining import _eval_path as default_eval_path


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


def test_default_retrieval_encoder_is_pca8():
    assert DEFAULT_PROJECTION_WIDTH == 8
    assert DEFAULT_RETRIEVAL_ENCODER == "pca8"


def test_t01_cutoff_matches_holdout_protocol():
    assert STEER_TIME_MIN == 0.1
    assert STEER_CUTOFF["intention_steer_t01"] == 0.1
    assert ALL_METHODS == ("default", "top1", "t01")
    assert RUN_METHODS == ("top1", "t01")


def test_scheduled_jobs_skip_default_and_holdout_t01():
    jobs = scheduled_jobs(HOLDOUT)
    remaining = remaining_eval_tasks(HOLDOUT)
    assert ("default", remaining[0]) not in jobs
    assert all(method != "default" for method, _task in jobs)
    assert set(jobs) == (
        {("top1", task) for task in EVAL_TASKS} | {("t01", task) for task in remaining}
    )
    assert len(jobs) == 35 + 25


def test_reuse_paths_point_at_published_jsonl():
    remaining = remaining_eval_tasks(HOLDOUT)
    assert method_eval_path("default", remaining[0]) == default_eval_path(remaining[0])
    assert method_eval_path("default", HOLDOUT[0]) == default_eval_path(HOLDOUT[0])
    assert method_eval_path("t01", HOLDOUT[0]) == holdout_t01_path(HOLDOUT[0])
    top1 = method_eval_path("top1", remaining[0])
    t01 = method_eval_path("t01", remaining[0])
    assert "pca8_e50_method_compare" in str(top1)
    assert "pca8_e50_method_compare" in str(t01)
    assert top1 != t01
