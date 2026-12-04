"""Query splits, label confidence, and shortlist metrics for rollout-state training."""

from __future__ import annotations

import numpy as np

from robot_memory.heldout import DIAGNOSTIC_TASKS
from robot_memory.rollout_state import (
    LABEL_STEPS,
    bank_selector_indices,
    demo_windows,
    executed_prefix_lengths,
    label_flags,
    phase_name,
    ranking_metrics,
    rollout_plan,
    source_tasks,
    spearman,
    stratified_take,
)


def test_saved_chunk_prefix_drops_steps_after_termination():
    # 45 steps is three replans: 20, 20, and 5. The file stores 16 generated steps.
    assert executed_prefix_lengths(45, 3) == [16, 16, 5]
    assert executed_prefix_lengths(22, 2) == [16, 2]
    usable = [length for length in executed_prefix_lengths(22, 2) if length >= LABEL_STEPS]
    assert usable == [16]
    try:
        executed_prefix_lengths(-1, 1)
    except ValueError as exc:
        assert "non-negative" in str(exc)
    else:
        raise AssertionError("a negative episode length was accepted")


def test_source_tasks_exclude_the_diagnostic_eight():
    tasks = source_tasks()
    assert len(tasks) == 42
    assert not set(tasks).intersection(DIAGNOSTIC_TASKS)


def test_rollout_plan_holds_out_the_last_episodes():
    plan = rollout_plan([f"ep-{index}" for index in range(20)])
    assert [row["split"] for row in plan].count("train") == 16
    assert [row["split"] for row in plan].count("val") == 4
    assert plan[-1]["split"] == "val"
    assert plan[0]["episode_id"] == "ep-0"


def test_label_confidence_keeps_saturated_states_and_drops_incomplete_ones():
    clean = np.zeros((LABEL_STEPS, 4), dtype=np.float32)
    clean[:, 0] = 0.2
    assert label_flags(clean, complete=True, terminated=False, finite=True)["confidence"] == "high"
    saturated = clean.copy()
    saturated[0, 0] = 1.0
    assert label_flags(saturated, complete=True, terminated=False, finite=True)["confidence"] == "low"
    assert label_flags(clean[:3], complete=False, terminated=True, finite=True)["confidence"] == "invalid"
    assert label_flags(clean, complete=True, terminated=False, finite=False)["confidence"] == "invalid"


def test_stratified_take_skips_invalid_labels_and_is_deterministic():
    rows = []
    for success in (False, True):
        for phase in ("early", "middle", "late"):
            for confidence in ("high", "low", "invalid"):
                rows.append(
                    {
                        "success": success,
                        "phase": phase,
                        "confidence": confidence,
                        "stationary": False,
                        "name": f"{success}-{phase}-{confidence}",
                    }
                )
    first = stratified_take(rows, 8, np.random.default_rng(0))
    second = stratified_take(rows, 8, np.random.default_rng(0))
    assert [row["name"] for row in first] == [row["name"] for row in second]
    assert all(row["confidence"] != "invalid" for row in first)
    assert len({(row["success"], row["phase"]) for row in first}) > 1


def test_phase_names_cover_an_episode():
    assert [phase_name(index, 9) for index in range(9)] == ["early"] * 3 + ["middle"] * 3 + ["late"] * 3


def test_bank_selector_indices_match_the_published_split_rules():
    tasks = []
    episodes = []
    for task_index in range(6):
        task = DIAGNOSTIC_TASKS[0] if task_index == 0 else f"task-{task_index}"
        for episode_index in range(20):
            for _window in range(2):
                tasks.append(task)
                episodes.append(f"{task}-ep-{episode_index}")
    chosen = bank_selector_indices(tasks, episodes)
    assert chosen
    assert all(row["task"] != DIAGNOSTIC_TASKS[0] for row in chosen)
    assert {row["split"] for row in chosen} == {"train", "val"}
    again = bank_selector_indices(tasks, episodes)
    assert [row["row_index"] for row in chosen] == [row["row_index"] for row in again]


def test_demo_windows_require_five_future_commands():
    windows = demo_windows(
        [("a", "train", 4), ("b", "train", 30), ("c", "val", 20)],
        train_count=4,
        val_count=2,
        seed=1,
    )
    assert all(row["episode_id"] != "a" for row in windows)
    assert sum(row["split"] == "train" for row in windows) == 4
    assert sum(row["split"] == "val" for row in windows) == 2


def test_ranking_metrics_credit_the_oracle_candidate():
    distances = np.asarray([0.4, 0.1, 0.3])
    scores = np.asarray([0.0, 1.0, 0.2])
    metrics = ranking_metrics(scores, distances)
    assert metrics["exact_oracle"] == 1.0
    assert metrics["excess_dtw"] == 0.0
    assert spearman(scores, -distances) > 0.9
