"""Slice rules, arm settings, and paired summaries for the 35-task evaluation."""

from __future__ import annotations

import pytest

from robot_memory.adaptive_steering import gamma_schedule
from robot_memory.broad_protocol import (
    ARMS,
    REPLAN10_ARMS,
    STAGE_A1_ARMS,
    allowed_memory_tasks,
    assert_slice_allowed,
    exponent_schedule,
    task_family,
    transfer_relation,
)
from robot_memory.broad_report import comparison_summary, retrieval_summary
from robot_memory.heldout import DIAGNOSTIC_TASKS
from robot_memory.task_roster import EVAL_TASKS


def test_stage_a1_arms_match_the_realistic_method():
    assert STAGE_A1_ARMS == ("B20", "T20", "I20")
    assert ARMS["B20"]["replan"] == 20 and ARMS["B20"]["memory_scale"] == 0.0
    assert ARMS["T20"]["retrieval"] == "top1" and ARMS["T20"]["memory_scale"] == 0.5
    assert ARMS["T20"]["prefix"] == 5
    intention = ARMS["I20"]
    assert intention["kind"] == "rerank"
    assert intention["signal"] == "direction"
    assert intention["candidate_m"] == 50
    assert intention["memory_scale"] == 0.5
    assert intention["prefix"] == 5 and intention["rerank_horizon"] == 5
    assert intention["intention_actions"] == "raw" and intention["prior_actions"] == "raw"
    assert intention["replan"] == 20


def test_replan10_screen_separates_descriptor_horizon_from_steering_prefix():
    assert "B10" in REPLAN10_ARMS
    for prefix in (2, 3, 5, 10):
        arm = ARMS[f"I10-{prefix}"]
        assert arm["replan"] == 10
        assert arm["prefix"] == prefix
        assert arm["rerank_horizon"] == prefix
        assert arm["memory_scale"] == 0.5
    assert ARMS["I10-2-H5"]["prefix"] == 2 and ARMS["I10-2-H5"]["rerank_horizon"] == 5
    assert ARMS["I10-3-H5"]["prefix"] == 3 and ARMS["I10-3-H5"]["rerank_horizon"] == 5


def test_fixed_exponent_overrides_the_calibration_schedule():
    assert exponent_schedule(0.4, None) == gamma_schedule(0.4)
    assert exponent_schedule(0.9, 0.25) == "pow:0.25000000"
    with pytest.raises(ValueError):
        exponent_schedule(0.4, 0.0)


def test_reserved_diagnostic_tail_is_refused_and_query_task_is_excluded():
    assert assert_slice_allowed(DIAGNOSTIC_TASKS[0], 0) == "development"
    assert assert_slice_allowed("drawer-open-v3", 0) == "screening"
    with pytest.raises(ValueError):
        assert_slice_allowed(DIAGNOSTIC_TASKS[0], 60)
    allowed = allowed_memory_tasks(list(EVAL_TASKS), "assembly-v3")
    assert "assembly-v3" not in allowed
    assert len(allowed) == 34


def test_transfer_labels_are_descriptive_name_groups():
    assert task_family("stick-push-v3") == "stick"
    assert transfer_relation("stick-push-v3", "stick-pull-v3") == "opposite-pair"
    assert transfer_relation("coffee-push-v3", "coffee-pull-v3") == "opposite-pair"
    assert transfer_relation("assembly-v3", "disassemble-v3") == "opposite-pair"
    assert transfer_relation("push-v3", "push-wall-v3") == "same-family"
    assert transfer_relation("hammer-v3", "soccer-v3") == "other"
    assert transfer_relation("hammer-v3", "hammer-v3") == "same-task"


def test_paired_summary_separates_episode_and_task_uncertainty():
    base = {
        "drawer-open-v3": [
            {"episode_id": "a", "success": False, "n_steps": 10},
            {"episode_id": "b", "success": True, "n_steps": 10},
        ],
        "soccer-v3": [
            {"episode_id": "c", "success": False, "n_steps": 20},
            {"episode_id": "d", "success": False, "n_steps": 20},
        ],
    }
    other = {
        "drawer-open-v3": [
            {"episode_id": "a", "success": True, "n_steps": 8, "replans": [
                {"memory_active": True, "selected_source_task": "push-v3", "selected_episode_id": "m", "selected_rank": 3, "selected_cosine": 0.5, "selected_direction": 0.8, "selected_direction_valid": True}
            ]},
            {"episode_id": "b", "success": True, "n_steps": 8, "replans": [
                {"memory_active": True, "selected_source_task": "push-wall-v3", "selected_episode_id": "n", "selected_rank": 1, "selected_cosine": 0.4, "selected_direction": 0.2, "selected_direction_valid": True},
                {"memory_active": True, "selected_source_task": "sweep-v3", "selected_episode_id": "o", "selected_rank": 2, "selected_cosine": 0.6, "selected_direction": 0.3, "selected_direction_valid": False},
            ]},
        ],
        "soccer-v3": [
            {"episode_id": "c", "success": False, "n_steps": 20, "replans": []},
            {"episode_id": "d", "success": True, "n_steps": 12, "replans": [
                {"source_tasks": ["lever-pull-v3"], "episode_ids": ["p"], "selected_rank": 1, "top1_cosine": 0.7}
            ]},
        ],
    }
    summary = comparison_summary(base, other)
    assert summary["counts"]["rescued"] == 2
    assert summary["counts"]["lost"] == 0
    assert summary["outcomes"]["improved"] == 2
    assert summary["episode_difference"]["ci_low"] <= summary["episode_difference"]["difference"]
    assert summary["task_difference"]["n_tasks"] == 2.0
    retrieval = retrieval_summary(other)
    assert retrieval["same_task_leaks"] == 0
    assert retrieval["relations"]["other"] == 4
    assert retrieval["switching"] == 1.0
