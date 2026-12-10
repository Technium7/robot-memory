"""The adaptation protocol is fixed before any shifted rollout."""

from robot_memory.visual_adaptation import (
    ADAPTING,
    ATTEMPTS,
    CAPACITY,
    CHECKPOINTS,
    FROZEN,
    METHODS,
    OBJECT_COLORS,
    REPEAT_960,
    SEEDS,
    SUCCESS_THRESHOLD,
    TASKS,
    acquisition_sequence,
    adapting,
    attempts_to_threshold,
    learning_curve_auc,
    memory_occupancy,
    representation,
    seeded_source_ids,
    source_ids_removed,
)


def test_tasks_colors_checkpoints_and_seeds_are_the_prespecified_set():
    assert TASKS == (
        "plate-slide-v3",
        "handle-pull-v3",
        "reach-v3",
        "sweep-into-v3",
        "drawer-open-v3",
    )
    assert "push-wall-v3" not in TASKS
    assert OBJECT_COLORS == ("object_cyan", "object_magenta", "object_orange")
    assert CHECKPOINTS == (0, 5, 10, 25, 50, 100)
    assert ATTEMPTS == 100
    assert SEEDS == (0, 1, 2)
    assert SUCCESS_THRESHOLD == 0.5
    assert CAPACITY == 150


def test_pca8_is_the_default_and_the_960d_repeat_is_ours_continual():
    assert REPEAT_960 == "ours_960d_continual"
    assert representation("ours_continual") == "pca8"
    assert representation("ours_frozen") == "pca8"
    assert representation("ours_target_only") == "pca8"
    assert representation(REPEAT_960) == "full_h"
    assert representation("rts_frozen") == "full_h"
    assert representation("rts_continual") == "full_h"
    assert representation("base") is None
    assert adapting("ours_continual")
    assert not adapting("ours_frozen")
    assert set(ADAPTING + FROZEN) == set(METHODS)


def test_acquisition_sequence_is_shared_and_disjoint():
    pool = [f"ep-{index}" for index in range(200)]
    expert = {f"ep-{index}" for index in range(50)}
    evaluation = {f"ep-{index}" for index in range(50, 80)}
    blocked = expert | evaluation
    first = acquisition_sequence(pool, blocked, 0)
    second = acquisition_sequence(pool, blocked, 0)
    other = acquisition_sequence(pool, blocked, 1)
    assert first == second
    assert first != other
    assert len(first) == ATTEMPTS
    assert set(first).isdisjoint(blocked)


def test_curve_metrics_use_attempted_checkpoints():
    rates = [0.0, 0.2, 0.4, 0.5, 0.5, 1.0]
    assert attempts_to_threshold(rates) == 25
    assert attempts_to_threshold([0.1, 0.2, 0.3, 0.4, 0.4, 0.4]) is None
    flat = learning_curve_auc([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    assert abs(flat - 0.5) < 1e-9


def test_occupancy_and_source_eviction():
    rows = [("s1", "expert"), ("s2", "expert"), ("t1", "memory")]
    counts = memory_occupancy(rows, {"s1", "s2"})
    assert counts == {"n_source": 2, "n_target": 1, "n_episodes": 3}
    removed = source_ids_removed({"s1", "s2", "t1"}, {"s2", "t1"}, {"s1", "s2"})
    assert removed == ["s1"]


def test_target_only_does_not_treat_unseeded_experts_as_evicted():
    blocked = {f"expert-{index}" for index in range(50)}
    seeded = seeded_source_ids(None)
    stored: set[str] = set()
    assert source_ids_removed(seeded, stored, seeded) == []
    assert source_ids_removed(blocked, stored, blocked) == sorted(blocked)
    seeded_continual = seeded_source_ids(["s1", "s1", "s2"])
    assert source_ids_removed(seeded_continual, {"s2"}, seeded_continual) == ["s1"]
