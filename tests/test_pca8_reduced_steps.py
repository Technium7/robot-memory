"""CPU checks for the PCA-8 reduced-step plan and paired summaries."""

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from eval_pca8_reduced_steps import ARMS, BUDGETS, SMOKE_BUDGETS, SMOKE_TASKS, STARTING_COMMIT, build_plan, execution_order
from report_pca8_reduced_steps import paired_estimate


def test_rotation_visits_every_cell_once_per_task():
    tasks = [f"task-{i}" for i in range(10)]
    order = execution_order(tasks, BUDGETS)
    assert len(order) == 80
    for task in tasks:
        assert sorted(item[1:] for item in order if item[0] == task) == sorted(
            (budget, arm) for budget in BUDGETS for arm in ARMS
        )
    firsts = [order[index * 8][1:] for index in range(10)]
    assert len(set(firsts)) > 1


def test_smoke_plan_is_24_rollouts_and_sweep_plan_is_8000():
    episodes = {
        task: [{"episode_id": f"{task}-{i}", "seed": i, "config_fingerprint": "fp"} for i in range(3)]
        for task in SMOKE_TASKS
    }
    banks = {task: {"sha256": "abc", "n_windows": 10, "n_episodes": 50} for task in SMOKE_TASKS}
    plan = build_plan(
        stage="smoke",
        tasks=list(SMOKE_TASKS),
        budgets=SMOKE_BUDGETS,
        episodes=episodes,
        calibration={task: 0.5 for task in SMOKE_TASKS},
        banks=banks,
        assets={"lerobot": "pin"},
    )
    assert plan["planned_episodes"] == 24
    assert plan["starting_commit"] == STARTING_COMMIT
    assert plan["controller"]["execute"] == 20
    full_episodes = {
        f"task-{i}": [{"episode_id": f"e{j}", "seed": j, "config_fingerprint": "fp"} for j in range(100)]
        for i in range(10)
    }
    full = build_plan(
        stage="sweep",
        tasks=list(full_episodes),
        budgets=BUDGETS,
        episodes=full_episodes,
        calibration={task: 0.25 for task in full_episodes},
        banks={task: banks["push-wall-v3"] for task in full_episodes},
        assets={},
    )
    assert full["planned_episodes"] == 8000


def test_paired_bootstrap_keeps_tasks_fixed():
    values = [[1.0, 0.0], [0.0, 0.0]]
    estimate = paired_estimate(values, draws=200, rng=random.Random(0))
    assert abs(estimate["difference"] - 0.25) < 1e-9
    assert estimate["ci95"][0] <= estimate["difference"] <= estimate["ci95"][1]
