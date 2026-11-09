import pytest

from robot_memory.survey import paired_comparison, summarize_task, wilson_interval


def _episode(success: bool) -> dict:
    return {"kind": "episode", "success": success, "n_steps": 100, "wall_s": 5.0}


def _expert(success: bool, x: float) -> dict:
    return {"kind": "expert", "success": success, "n_steps": 80, "scene": {"obj_init_pos": [x]}}


def test_wilson_interval_contains_the_rate_and_stays_in_range():
    low, high = wilson_interval(8, 10)
    assert low == pytest.approx(0.4902, abs=1e-3)
    assert high == pytest.approx(0.9433, abs=1e-3)
    assert wilson_interval(0, 5)[0] == 0.0
    assert wilson_interval(5, 5)[1] == 1.0


def test_wilson_interval_rejects_bad_counts():
    with pytest.raises(ValueError):
        wilson_interval(1, 0)
    with pytest.raises(ValueError):
        wilson_interval(3, 2)


def test_paired_comparison_counts_only_shared_changed_episodes():
    control = {1: False, 2: False, 3: True, 4: True, 5: False}
    treatment = {1: True, 2: True, 3: True, 4: False}
    result = paired_comparison(control, treatment)
    assert result["episodes"] == 4
    assert (result["gained"], result["lost"]) == (2, 1)
    assert result["p_value"] == 1.0


def test_paired_comparison_exact_p_value():
    control = {index: False for index in range(6)}
    treatment = {index: True for index in range(6)}
    assert paired_comparison(control, treatment)["p_value"] == pytest.approx(2 / 64)


def test_paired_comparison_with_no_changes_is_not_significant():
    assert paired_comparison({1: True}, {1: True})["p_value"] == 1.0


def test_mid_range_task_with_working_expert_is_a_candidate():
    records = [_episode(i < 5) for i in range(10)] + [_expert(True, 0.1), _expert(True, 0.2)]
    row = summarize_task("task", records)
    assert row["category"] == "mid_range"
    assert row["candidate"] is True
    assert row["success_rate"] == 0.5


@pytest.mark.parametrize(
    ("n_success", "category"),
    [(1, "too_hard"), (9, "too_easy"), (2, "mid_range"), (8, "mid_range")],
)
def test_categories_use_the_rate_limits(n_success, category):
    records = [_episode(i < n_success) for i in range(10)] + [_expert(True, 0.1), _expert(True, 0.2)]
    assert summarize_task("task", records)["category"] == category


def test_failing_expert_or_fixed_scene_is_not_a_candidate():
    mid = [_episode(i < 5) for i in range(10)]
    assert summarize_task("task", mid + [_expert(False, 0.1), _expert(False, 0.2)])["candidate"] is False
    assert summarize_task("task", mid + [_expert(True, 0.1), _expert(True, 0.1)])["candidate"] is False
