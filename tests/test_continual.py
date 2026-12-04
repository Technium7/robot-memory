"""Continual memory banks, few-shot nesting, and learning metrics."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from robot_memory.broad_protocol import ARMS
from robot_memory.continual import (
    ADDITIONAL_FEW_SHOT_TASKS,
    ADAPTIVE_SHORTLIST_METHODS,
    DUAL_POOL_ALLOCATIONS,
    DynamicMemoryBank,
    TASK_SEQUENCES,
    abstention_matches_unsteered,
    adaptive_shortlist,
    assert_episode_roles_disjoint,
    assert_slice_is_screen,
    build_executed_windows,
    condition_episodes,
    continual_metrics,
    dual_pool_shortlist,
    executed_actions_from_plans,
    replan_span_windows,
    experiences_to_threshold,
    few_shot_jobs,
    intervention_gate,
    joint_compatibility,
    learning_curve_area,
    materialize_condition,
    memory_storage_bytes,
    nested_memory_episodes,
    new_memory_contribution,
    prior_budget_episodes,
    prior_contribution,
    related_sources,
    rescued_and_lost,
    retrieval_arm,
    retrieval_switching,
    sample_source_tasks,
    select_dual_candidate,
    select_fixed_exponent,
    sequential_eligible_episodes,
    shortlist_displacement,
    shortlist_size,
    source_fractions,
    steered_weight,
)
from robot_memory.intent_retrieval import constrain_cosine_shortlist
from robot_memory.task_roster import EVAL_TASKS
from robot_memory.continual_report import render_few_shot_report
from robot_memory.heldout import DIAGNOSTIC_TASKS


def _static_bank() -> dict:
    episodes: list[str] = []
    tasks: list[str] = []
    embeddings = []
    actions = []
    times = []
    roster = ("push-v3", "sweep-v3", "hammer-v3", "stick-push-v3")
    for task_index, task in enumerate(roster):
        for episode_index in range(4):
            episode_id = f"{task}-e{episode_index}"
            for time in (0, 10):
                episodes.append(episode_id)
                tasks.append(task)
                embeddings.append(torch.tensor([float(task_index), float(episode_index), float(time)]))
                actions.append(torch.full((5, 3), float(episode_index)))
                times.append(time)
    return {
        "z": torch.stack(embeddings),
        "action_chunk": torch.stack(actions),
        "timestep": np.asarray(times, dtype=np.int32),
        "episode_id": episodes,
        "task_id": tasks,
    }


def _episode(task: str, episode_id: str, *, stage: int, signature: str, policy: str = "expert") -> dict:
    return {
        "source_task": task,
        "source_episode": episode_id,
        "success": True,
        "acquisition_stage": stage,
        "acquisition_policy": policy,
        "normalization_signature": signature,
        "action_representation": "raw_normalized",
        "parent_memory_ids": ["parent-0"],
    }


def _windows(episode_id: str, count: int = 2) -> list[dict]:
    return [
        {
            "z": torch.tensor([float(index), 0.0, 0.0, 1.0]),
            "action_chunk": torch.arange(8, dtype=torch.float32).reshape(4, 2) + index,
            "timestep": index * 20,
            "observation_time": index * 20,
            "replan_boundary": True,
        }
        for index in range(count)
    ]


def test_empty_bank_is_the_unsteered_policy():
    arm = retrieval_arm("bounded_intention", 0)
    assert arm["kind"] == "base"
    assert arm["memory_scale"] == 0.0
    assert arm["empty_bank"] is True
    assert arm["replan"] == ARMS["B20"]["replan"]
    assert shortlist_size(0) == 0
    bank = materialize_condition(_static_bank(), [])
    assert bank["episode_id"] == []
    assert bank["z"].shape[0] == 0


def test_nested_target_sets_share_one_acquisition_order():
    pool = [f"e{index}" for index in range(6)]
    first = nested_memory_episodes(pool, [0, 1, 3, 5], seed=0)
    second = nested_memory_episodes(pool, [0, 1, 3, 5], seed=1)
    assert first[0] == []
    assert set(first[1]) <= set(first[3]) <= set(first[5])
    assert first[1][0] == first[3][0] == first[5][0]
    assert first != second


def test_target_and_cross_task_conditions_are_nested_and_disjoint_from_eval():
    bank = _static_bank()
    target = condition_episodes(bank, condition="T", target_task="stick-push-v3", size=3, seed=0)
    cross = condition_episodes(bank, condition="C", target_task="stick-push-v3", size=0, seed=0)
    both = condition_episodes(bank, condition="TC", target_task="stick-push-v3", size=3, seed=0)
    smaller = condition_episodes(bank, condition="T", target_task="stick-push-v3", size=1, seed=0)
    assert set(smaller) <= set(target)
    assert set(target).isdisjoint(set(cross))
    assert set(both) == set(cross) | set(target)
    assert all(not episode.startswith("stick-push") for episode in cross)
    evaluation = ["stick-push-v3-eval"]
    assert_episode_roles_disjoint(both, evaluation)
    with pytest.raises(AssertionError):
        assert_episode_roles_disjoint(both + evaluation, evaluation)


def test_related_and_unrelated_sources_are_predefined_and_size_matched():
    assert "soccer-v3" in ADDITIONAL_FEW_SHOT_TASKS
    assert related_sources("hammer-v3") == ()
    assert "stick-pull-v3" in related_sources("stick-push-v3")
    assert "hammer-v3" not in related_sources("stick-push-v3")
    bank = _static_bank()
    related = condition_episodes(bank, condition="S", target_task="stick-push-v3", size=2, seed=0)
    unrelated = condition_episodes(bank, condition="R", target_task="stick-push-v3", size=2, seed=0)
    related_source = [episode for episode in related if not episode.startswith("stick-push")]
    unrelated_source = [episode for episode in unrelated if not episode.startswith("stick-push")]
    assert len(related_source) == len(unrelated_source) == 4
    assert set(related_source).isdisjoint(set(unrelated_source))
    jobs = few_shot_jobs(("hammer-v3", "stick-push-v3"), [0, 1], [0], ("B", "R", "S"), ("bounded_intention",))
    assert not any(job["task"] == "hammer-v3" and job["condition"] in {"R", "S"} for job in jobs)
    assert any(job["task"] == "stick-push-v3" and job["condition"] == "S" and job["size"] == 0 for job in jobs)


def test_shortlist_uses_the_whole_bank_when_it_is_smaller_than_50():
    small = retrieval_arm("bounded_intention", 3)
    large = retrieval_arm("bounded_intention", 80)
    original = retrieval_arm("original_ema", 10)
    assert small["candidate_m"] == 3
    assert large["candidate_m"] == 50
    assert small["memory_scale"] == 0.5 and small["prefix"] == 5
    assert original["prefix"] == 50 and original["memory_scale"] == 1.0
    assert original["cosine_scaled_exponent"] is True
    assert original["replan"] == small["replan"] == 20


def test_reserved_diagnostic_tail_stays_unused():
    assert_slice_is_screen(DIAGNOSTIC_TASKS[0], 0)
    with pytest.raises(ValueError):
        assert_slice_is_screen(DIAGNOSTIC_TASKS[0], 30)
    with pytest.raises(ValueError):
        assert_slice_is_screen(DIAGNOSTIC_TASKS[0], 60)


def test_executed_windows_cross_replans_and_repeat_the_terminal_action():
    first = torch.zeros(50, 2)
    second = torch.ones(50, 2)
    first[20] = 9
    second[0] = 3
    executed = executed_actions_from_plans([first, second], replan=20, n_executed=25)
    assert executed.shape == (25, 2)
    assert torch.equal(executed[20], second[0])
    assert not torch.equal(executed[20], first[20])
    embeddings = torch.eye(2, 4)
    windows = build_executed_windows(executed, embeddings, [0, 20], chunk_size=8, replan=20, boundaries_only=True)
    assert [window["timestep"] for window in windows] == [0, 20]
    assert windows[0]["observation_time"] == 0
    assert torch.equal(windows[1]["action_chunk"][0], second[0])
    terminal = windows[1]["action_chunk"]
    assert torch.equal(terminal[4], executed[-1])
    assert torch.equal(terminal[-1], executed[-1])
    with pytest.raises(ValueError, match="observation 1"):
        build_executed_windows(executed, embeddings, [0, 20], chunk_size=8, replan=20, boundaries_only=False)


def test_replan_span_windows_use_later_replans_not_five_step_prefix():
    first = torch.arange(50, dtype=torch.float32).unsqueeze(1).repeat(1, 2)
    second = torch.arange(100, 150, dtype=torch.float32).unsqueeze(1).repeat(1, 2)
    embeddings = torch.stack([torch.ones(4), 2 * torch.ones(4)])
    windows = replan_span_windows([first, second], embeddings, n_executed=35, chunk_size=50, replan=20)
    assert [window["timestep"] for window in windows] == [0, 20]
    assert windows[0]["action_chunk"].shape == (50, 2)
    assert torch.equal(windows[0]["action_chunk"][20], second[0])
    assert torch.equal(windows[0]["action_chunk"][34], second[14])
    assert torch.equal(windows[0]["action_chunk"][-1], second[14])
    assert torch.equal(windows[1]["z"], 2 * torch.ones(4))


def test_failed_episodes_and_mismatched_normalization_do_not_enter():
    signature = "norm-a"
    bank = DynamicMemoryBank(ema_mean=torch.zeros(4), normalization_signature=signature, embedding_dim=4, chunk_size=4)
    episode = _episode("push-v3", "ep-fail", stage=0, signature=signature)
    episode["success"] = False
    assert bank.add_windows(_windows("ep-fail"), success=False, episode=episode) == 0
    assert len(bank) == 0
    added = bank.add_windows(_windows("ep-ok"), success=True, episode=_episode("push-v3", "ep-ok", stage=0, signature=signature))
    assert added == 2
    rejected = _episode("push-v3", "ep-other", stage=0, signature="norm-b")
    with pytest.raises(ValueError, match="normalization"):
        bank.add_windows(_windows("ep-other"), success=True, episode=rejected)
    assert len(bank.episodes()) == 1
    bank.assert_ema_frozen()
    bank.ema_mean.add_(1)
    with pytest.raises(AssertionError, match="EMA"):
        bank.assert_ema_frozen()


def test_future_tasks_and_evaluation_episodes_are_excluded():
    signature = "norm-a"
    bank = DynamicMemoryBank(ema_mean=torch.arange(4, dtype=torch.float32), normalization_signature=signature, embedding_dim=4, chunk_size=4)
    bank.set_frontier(("push-v3", "hammer-v3"), stage=1)
    bank.forbid_episodes(["eval-0"])
    with pytest.raises(AssertionError, match="not an acquired"):
        bank.add_windows(
            _windows("ham"),
            success=True,
            episode=_episode("hammer-v3", "ham", stage=1, signature=signature),
        )
    with pytest.raises(AssertionError, match="evaluation"):
        bank.add_windows(
            _windows("eval-0"),
            success=True,
            episode=_episode("push-v3", "eval-0", stage=0, signature=signature),
        )
    bank.add_windows(_windows("ok"), success=True, episode=_episode("push-v3", "ok", stage=0, signature=signature))
    bank.assert_no_future_memories()
    bank.assert_no_evaluation_episodes()
    view = bank.as_bank(excluded_tasks=["push-v3"])
    assert view["episode_id"] == []
    kept = bank.as_bank(excluded_episodes=["other"])
    assert kept["episode_id"] == ["ok", "ok"]
    assert kept["observation_time"] == [0, 20]


def test_snapshots_round_trip_and_eviction_respects_capacity(tmp_path):
    signature = "norm-a"
    mean = torch.tensor([0.25, 0.0, 0.0, 1.0])
    bank = DynamicMemoryBank(ema_mean=mean, normalization_signature=signature, embedding_dim=4, chunk_size=4)
    bank.set_frontier(("push-v3", "sweep-v3"), stage=2)
    bank.forbid_episodes(["eval-1"])
    for index, task in enumerate(("push-v3", "push-v3", "sweep-v3", "sweep-v3")):
        bank.add_windows(
            _windows(f"e{index}", count=1),
            success=True,
            episode=_episode(task, f"e{index}", stage=index // 2, signature=signature, policy="expert" if index < 3 else "vla"),
        )
    path = tmp_path / "bank.npz"
    bank.save(path)
    restored = DynamicMemoryBank.load(path)
    assert torch.equal(restored.ema_mean, mean)
    assert restored.provenance()["n_episodes"] == 4
    assert restored.as_bank()["episode_id"] == bank.as_bank()["episode_id"]
    assert torch.equal(restored.as_bank()["z"], bank.as_bank()["z"])
    assert restored.as_bank()["parent_memory_ids"][0] == ["parent-0"]
    removed = restored.evict(2, "fifo")
    assert removed == 2
    assert restored.episodes() == [("sweep-v3", "e2"), ("sweep-v3", "e3")]
    balanced = DynamicMemoryBank.load(path)
    balanced.evict(2, "task_balanced")
    assert [task for task, _episode in balanced.episodes()].count("push-v3") == 1
    assert [task for task, _episode in balanced.episodes()].count("sweep-v3") == 1
    diverse = DynamicMemoryBank.load(path)
    first = diverse.evict(2, "diversity", seed=0)
    second = DynamicMemoryBank.load(path)
    second.evict(2, "diversity", seed=0)
    assert first == 2
    assert diverse.episodes() == second.episodes()
    random_a = DynamicMemoryBank.load(path)
    random_b = DynamicMemoryBank.load(path)
    random_a.evict(2, "random", seed=4)
    random_b.evict(2, "random", seed=4)
    assert random_a.episodes() == random_b.episodes()
    assert len(random_a.episodes()) == 2


def test_closed_gate_is_zero_memory_weight_and_the_base_velocity():
    assert steered_weight(0.5, 0.0) == 0.0
    assert intervention_gate("G0", {}, {}) == 1.0
    assert intervention_gate("G1", {"cosine": 0.9}, {"cosine": 0.95}) == 0.0
    assert intervention_gate("G3", {"cosine": 0.99, "direction": 0.2}, {"cosine": 0.9, "direction": 0.5}) == 0.0
    assert intervention_gate("G5", {}, {}) == 0.0
    assert intervention_gate("G5", {"direction": 1.0, "direction_margin": 1.0}, {}) == 1.0
    v_base = torch.zeros(1, 2, 2)
    x_t = torch.ones(1, 2, 2)
    prior = torch.full((1, 2, 2), 3.0)
    time = torch.ones(1)
    assert abstention_matches_unsteered(0.5, 0.0, v_base, x_t, prior, time, "pow:1.00000000")
    mixed = steered_weight(0.5, intervention_gate("G2", {"direction": 0.9}, {"direction": 0.5}))
    assert mixed == 0.5


def test_continual_metrics_do_not_assume_a_rising_curve():
    area = learning_curve_area([0, 1, 2], [0.0, 1.0, 0.0])
    assert area == pytest.approx(1.0)
    reached = experiences_to_threshold([0, 1, 3], [0.0, 0.8, 0.2], 0.5)
    assert reached == {"first_n": 1, "sustained": False}
    assert prior_contribution(0.4, 0.5) == pytest.approx(-0.1)
    paired = rescued_and_lost([False, True, True], [True, True, False])
    assert paired == {"rescued": 1, "lost": 1, "n": 3}
    matrix = [
        [0.2, 0.0, 0.0],
        [0.9, 0.5, 0.4],
        [0.4, 0.7, 0.6],
    ]
    metrics = continual_metrics(matrix, [0.2, 0.1, 0.3])
    assert metrics["acc"][0] == pytest.approx(0.2)
    assert metrics["acc"][2] == pytest.approx((0.4 + 0.7 + 0.6) / 3)
    assert metrics["fwt"] == pytest.approx(((0.0 - 0.1) + (0.4 - 0.3)) / 2)
    assert metrics["bwt"] == pytest.approx(((0.4 - 0.2) + (0.7 - 0.5)) / 2)
    assert metrics["forgetting"] == pytest.approx([0.5, 0.0])
    fractions = source_fractions(["push-v3", "hammer-v3", "push-v3"], "push-v3")
    assert fractions["current"] == pytest.approx(2 / 3)
    assert fractions["previous"] == pytest.approx(1 / 3)
    assert memory_storage_bytes(2, embedding_dim=64, chunk_size=50, action_dim=32) == 2 * (128 + 6400)
    changed = shortlist_displacement(
        {"top1": ("e0", 0), "selected": ("e0", 0), "source_task": "push-v3", "cosine": 0.9, "direction": 0.2},
        {
            "shortlist": [("e1", 0), ("e0", 0)],
            "selected": ("e1", 0),
            "source_task": "hammer-v3",
            "cosine": 0.95,
            "direction": 0.1,
            "added": [("e1", 0)],
        },
    )
    assert changed["top1_retained"] is True
    assert changed["selected_changed"] is True
    assert changed["replaced_by_new"] is True
    assert changed["cosine_delta"] == pytest.approx(0.05)
    assert select_fixed_exponent({0.25: 0.4, 0.5: 0.4, 1.0: 0.2}) == 0.25


def test_empty_few_shot_report_does_not_invent_results():
    text = render_few_shot_report({"n_episodes": 0, "cells": []}, None)
    assert "No few-shot episodes have been recorded" in text
    assert "online_eval[30:100]" in text
    assert "`hammer-v3`" in text


def test_adaptive_shortlist_shrinks_with_the_bank_and_caps_at_50():
    assert adaptive_shortlist(0, 0.05) == 0
    assert [(windows, adaptive_shortlist(windows, 0.05)) for windows in (20, 100, 200, 500, 1000, 30000)] == [
        (20, 1),
        (100, 5),
        (200, 10),
        (500, 25),
        (1000, 50),
        (30000, 50),
    ]
    assert set(ADAPTIVE_SHORTLIST_METHODS) == {"KA_0p01", "KA_0p05", "KA_0p1", "KA_0p2"}
    tiny = retrieval_arm("KA_0p05", 20)
    assert tiny["candidate_m"] == 1
    assert tiny["prefix"] == 5 and tiny["memory_scale"] == 0.5 and tiny["replan"] == 20
    with pytest.raises(ValueError):
        adaptive_shortlist(10, 0.0)


def test_fixed_shortlists_keep_steering_fixed_and_reuse_the_whole_small_bank():
    top1 = retrieval_arm("K1", 80)
    assert top1["kind"] == "top1"
    assert top1["prefix"] == 5 and top1["memory_scale"] == 0.5 and top1["cosine_scaled_exponent"] is False
    small = retrieval_arm("K10", 4)
    published = retrieval_arm("bounded_intention", 80)
    current = retrieval_arm("K50", 80)
    assert small["candidate_m"] == 4
    assert small["kind"] == "rerank" and small["prefix"] == 5 and small["memory_scale"] == 0.5
    assert current["candidate_m"] == published["candidate_m"] == 50
    assert current["prefix"] == published["prefix"] and current["memory_scale"] == published["memory_scale"]
    assert retrieval_arm("K3", 0)["kind"] == "base"
    historical = retrieval_arm("original_ema", 12)
    assert historical["prefix"] == 50 and historical["memory_scale"] == 1.0 and historical["cosine_scaled_exponent"] is True
    assert historical["replan"] == 20


def test_similarity_shortlist_keeps_the_best_candidate_and_records_the_uncapped_count():
    indices = torch.arange(6)
    cosines = torch.tensor([0.990, 0.986, 0.970, 0.900, 0.800, 0.100])
    kept, scores, ranks, uncapped = constrain_cosine_shortlist(indices, cosines, 0.01, cap=50)
    assert uncapped == 2
    assert kept.tolist() == [0, 1]
    assert ranks.tolist() == [1, 2]
    assert float(scores[0]) == pytest.approx(0.990)
    wide, _, wide_ranks, wide_count = constrain_cosine_shortlist(indices, cosines, 0.05, cap=3)
    assert wide_count == 3
    assert wide.tolist() == [0, 1, 2]
    assert wide_ranks.tolist() == [1, 2, 3]
    capped, _, capped_ranks, capped_count = constrain_cosine_shortlist(indices, torch.ones(6), 0.05, cap=2)
    assert capped_count == 6
    assert capped.tolist() == [0, 1]
    assert capped_ranks[0].item() == 1
    arm = retrieval_arm("KS_0p01", 80)
    assert arm["similarity_delta"] == pytest.approx(0.01)
    assert arm["candidate_m"] == 80 and arm["similarity_cap"] == 50
    assert arm["prefix"] == 5 and arm["memory_scale"] == 0.5


def test_prior_budgets_are_nested_per_source_and_exclude_the_target():
    bank = _static_bank()
    by_task = {}
    for episode_id, task in zip(bank["episode_id"], bank["task_id"], strict=True):
        by_task.setdefault(task, [])
        if episode_id not in by_task[task]:
            by_task[task].append(episode_id)
    small = prior_budget_episodes(by_task, "stick-push-v3", 1, seed=7)
    large = prior_budget_episodes(by_task, "stick-push-v3", 3, seed=7)
    assert "stick-push-v3" not in small
    assert set(small) == set(large)
    for task, episodes in small.items():
        assert set(episodes) <= set(large[task])
        assert all(not episode.startswith("stick-push") for episode in episodes)
    assert prior_budget_episodes(by_task, "stick-push-v3", 0, seed=7)["push-v3"] == []
    other_seed = prior_budget_episodes(by_task, "stick-push-v3", 1, seed=8)
    assert small["push-v3"] != other_seed["push-v3"] or small["sweep-v3"] != other_seed["sweep-v3"]


def test_dual_pool_retrieval_is_task_aware_and_can_prefer_the_target():
    cosines = torch.tensor([0.1, 0.9, 0.8, 0.4, 0.95, 0.2])
    is_target = torch.tensor([False, True, False, True, False, True])
    pools = dual_pool_shortlist(cosines, is_target, k_target=2, k_prior=1)
    assert pools["target_index"].tolist() == [1, 3]
    assert pools["prior_index"].tolist() == [4]
    assert sum(left + right for left, right in DUAL_POOL_ALLOCATIONS) == 50 * len(DUAL_POOL_ALLOCATIONS)
    target = {"prefix": 0.9, "direction": 0.80}
    prior = {"prefix": 0.4, "direction": 0.95}
    assert select_dual_candidate(target, prior, "direction") == "prior"
    assert select_dual_candidate(target, prior, "joint", alpha=0.5) == "target"
    assert joint_compatibility(0.9, 0.8, 0.5) == pytest.approx(0.85)
    assert select_dual_candidate(target, {"prefix": 0.95, "direction": 0.9}, "prefer_target", alpha=0.5, margin=0.2) == "target"
    assert select_dual_candidate(target, prior, "prior_margin", alpha=0.5, margin=0.1) == "target"
    assert select_dual_candidate(target, None, "direction") == "target"


def test_sequential_eligibility_does_not_expose_the_published_pool():
    bank = _static_bank()
    published_push = [episode for episode, task in zip(bank["episode_id"], bank["task_id"], strict=True) if task == "push-v3"]
    acquired_push = list(dict.fromkeys(published_push))[:2]
    with pytest.raises(ValueError, match="published episode"):
        condition_episodes(
            bank,
            condition="C",
            target_task="stick-push-v3",
            size=0,
            seed=0,
            acquired_tasks=("push-v3",),
        )
    limited = condition_episodes(
        bank,
        condition="C",
        target_task="stick-push-v3",
        size=0,
        seed=0,
        acquired_tasks=("push-v3",),
        acquired_episodes={"push-v3": acquired_push},
    )
    assert limited == acquired_push
    assert len(limited) < len(set(published_push))
    sequence = TASK_SEQUENCES["A_translation"]
    acquired = {task: [f"{task}-a{index}" for index in range(5)] for task in sequence}
    early = sequential_eligible_episodes(acquired, sequence, completed=1, current_task=sequence[1], current_count=1)
    final = sequential_eligible_episodes(acquired, sequence, completed=len(sequence))
    assert early == [f"{sequence[0]}-a0", f"{sequence[0]}-a1", f"{sequence[0]}-a2", f"{sequence[0]}-a3", f"{sequence[0]}-a4", f"{sequence[1]}-a0"]
    assert len(final) == 25
    assert not any(episode.endswith("-published") for episode in final)
    sources = sample_source_tasks(EVAL_TASKS, "stick-push-v3", 4, seed=3)
    assert "stick-push-v3" not in sources and len(sources) == 4
    assert sample_source_tasks(EVAL_TASKS, "stick-push-v3", 4, seed=3) == sources
    assert retrieval_switching(["e0", "e0", "e1"]) == pytest.approx(0.5)
    assert new_memory_contribution(0.6, 0.5) == pytest.approx(0.1)


def test_shared_report_reuses_published_top50_and_hides_unfinished_cells():
    from robot_memory.continual import diagnostic_tasks
    from robot_memory.continual_report import render_optimized_shared_report

    rows = []
    for task in diagnostic_tasks():
        for index in range(30):
            rows.append(
                {
                    "retrieval_method": "bounded_intention",
                    "condition": "TC",
                    "task": task,
                    "memory_size": 1,
                    "acquisition_seed": 0,
                    "episode_id": f"{task}-{index:06d}",
                    "success": True,
                    "n_steps": 10,
                    "n_memory_windows": 100,
                    "replans": [],
                }
            )
    text = render_optimized_shared_report(rows)
    assert "| K50 | — | — | — | — |" in text
    assert "| K50 | 100.0% | — | — | — |" in text
    assert "| K3 | — | — | — | — |" in text
    assert "prior-only bank is not in this screen" in text
