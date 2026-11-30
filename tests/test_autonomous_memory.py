"""Five-step autonomous windows and the expert-versus-autonomous plan."""

from __future__ import annotations

import numpy as np
import torch

from robot_memory.autonomous_memory import (
    autonomous_windows,
    build_comparison_plan,
    diagnostic_candidates,
    memory_quality,
    prefix_to_chunk,
    render_expert_vs_autonomous_report,
    temporal_keep_indices,
)
from robot_memory.flow_steering import action_chunk


def _episode(n_replans: int, n_steps: int):
    executed = np.arange(n_replans * 16 * 4, dtype=np.float32).reshape(n_replans, 16, 4)
    embedding = np.ones((n_replans, 64), dtype=np.float32)
    return autonomous_windows(executed, embedding, n_steps)


def test_windows_drop_commands_after_termination():
    # 22 steps consume 16 of the first chunk and 2 of the second. Five steps fit only the first.
    kept = _episode(2, 22)
    assert len(kept) == 1
    assert kept[0]["timestep"] == 0
    np.testing.assert_allclose(kept[0]["action_chunk"][:5, :4], np.arange(20, dtype=np.float32).reshape(5, 4))
    # 45 steps consume 20, 20, and 5, so all three saved prefixes qualify.
    assert [row["timestep"] for row in _episode(3, 45)] == [0, 20, 40]
    # A four-step tail is generated and then discarded.
    assert [row["timestep"] for row in _episode(2, 24)] == [0]


def test_prefix_chunk_matches_the_steering_pad_and_leaves_unused_dims_zero():
    prefix = np.arange(20, dtype=np.float32).reshape(5, 4) / 10
    chunk = prefix_to_chunk(prefix)
    padded = np.zeros((5, 32), dtype=np.float32)
    padded[:, :4] = prefix
    expected = action_chunk(torch.from_numpy(padded), 0, 50).numpy()
    np.testing.assert_allclose(chunk, expected)
    assert np.max(np.abs(chunk[:, 4:])) == 0
    np.testing.assert_allclose(chunk[5], chunk[4])


def test_temporal_subsample_is_deterministic_and_covers_the_span():
    assert temporal_keep_indices(10, 10) == list(range(10))
    assert temporal_keep_indices(10, 4) == [0, 3, 6, 9]
    assert temporal_keep_indices(10, 1) == [0]
    try:
        temporal_keep_indices(3, 4)
    except ValueError as exc:
        assert "cannot keep" in str(exc)
    else:
        raise AssertionError("a subsample larger than the bank was accepted")


def test_plan_keeps_rare_successes_and_names_missing_sizes():
    auto = {
        "soccer-v3": ["soccer-v3-000001"],
        "basketball-v3": [f"basketball-v3-{index:06d}" for index in range(4)],
        "handle-pull-v3": ["handle-pull-v3-000001", "handle-pull-v3-000002"],
        "push-v3": [f"push-v3-{index:06d}" for index in range(10)],
        "handle-pull-side-v3": [],
        "stick-push-v3": ["stick-push-v3-000001"],
    }
    expert = {task: [f"expert-{task}-{index:03d}" for index in range(50)] for task in auto}
    evaluation = {task: [f"eval-{task}-{index:03d}" for index in range(30)] for task in auto}
    plan = build_comparison_plan(
        eval_tasks=("soccer-v3", "basketball-v3", "handle-pull-v3", "push-v3", "handle-pull-side-v3", "stick-push-v3"),
        easy_tasks=("button-press-v3",),
        diagnostic_tasks=("stick-push-v3",),
        autonomous_ids=auto,
        expert_ids=expert,
        evaluation_ids=evaluation,
    )
    by_task = {row["task"]: row for row in plan["comparisons"]}
    assert set(by_task) == {"soccer-v3", "basketball-v3", "handle-pull-v3", "push-v3"}
    assert by_task["soccer-v3"]["n_subsets"] == 1
    assert [cell["size"] for cell in by_task["soccer-v3"]["cells"]] == [1]
    assert by_task["soccer-v3"]["cells"][0]["autonomous_episodes"] == ["soccer-v3-000001"]
    assert [cell["seed"] for cell in by_task["basketball-v3"]["cells"]] == [0, 1, 2]
    assert all(cell["size"] == 1 for cell in by_task["basketball-v3"]["cells"])
    assert [cell["seed"] for cell in by_task["handle-pull-v3"]["cells"]] == [0, 1]
    push_cells = by_task["push-v3"]["cells"]
    assert {cell["size"] for cell in push_cells} == {1, 5}
    for seed in (0, 1, 2):
        small = next(cell for cell in push_cells if cell["seed"] == seed and cell["size"] == 1)
        large = next(cell for cell in push_cells if cell["seed"] == seed and cell["size"] == 5)
        assert set(small["autonomous_episodes"]) <= set(large["autonomous_episodes"])
        assert set(small["expert_episodes"]) <= set(large["expert_episodes"])
    missing = {row["task"]: row for row in plan["unavailable"]}
    assert "stick-push-v3" in missing
    assert "handle-pull-side-v3" in missing
    assert plan["easy"][0]["task"] == "button-press-v3"
    assert plan["easy"][0]["n_expert_episodes"] == 0
    text = render_expert_vs_autonomous_report(plan, {"autonomous": {}, "expert": {}}, eval_root=__import__("pathlib").Path("/tmp/none"))
    assert "soccer-v3" in text
    assert "N=5: autonomous pool has 1 successful episode" in text
    assert "## Easy tasks" in text
    assert "button-press-v3" not in text.split("## Episode-matched success")[1].split("## Window-matched")[0]


def test_diagnostic_candidates_exclude_online_eval_seeds():
    manifest = {
        "episodes": {
            "online": {"seed": 7},
            "train-a": {"seed": 7},
            "train-b": {"seed": 8},
            "pool": {"seed": 9},
        },
        "roles": {
            "online_eval": ["online"],
            "compressor_train": ["train-a", "train-b"],
            "memory_pool": ["pool"],
            "compressor_val": [],
            "retrieval_test": [],
        },
    }
    assert diagnostic_candidates(manifest, limit=100) == ["train-b", "pool"]


def test_direction_changes_follow_each_axis():
    command = np.zeros((1, 5, 4), dtype=np.float64)
    command[0, :, 0] = [0, 1, 2, 1, 0]
    stats = memory_quality(command, np.ones((1, 64)), [20], [1])
    assert stats["mean_direction_changes"] == 1
    assert stats["mean_gripper_flips"] == 0
