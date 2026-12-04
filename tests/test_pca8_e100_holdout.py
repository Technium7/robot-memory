from robot_memory.continual import nested_memory_episodes
from robot_memory.linear_projections import DEFAULT_PROJECTION_WIDTH, DEFAULT_RETRIEVAL_ENCODER
from robot_memory.pca8_defaults import (
    CONFIG_PATH,
    EXPECTED_PCA_TRAIN_ROWS,
    EXPECTED_PCA_TRAIN_TASKS,
    load_pca8_defaults,
)
from robot_memory.task_roster import EVAL_TASKS


def test_pca8_default_config_matches_code_defaults():
    cfg = load_pca8_defaults()
    assert CONFIG_PATH.exists()
    assert DEFAULT_RETRIEVAL_ENCODER == "pca8"
    assert DEFAULT_PROJECTION_WIDTH == 8
    assert cfg["encoder"] == "pca8"
    assert cfg["pca_n_components"] == 8
    assert cfg["pca_whiten"] is False
    assert cfg["pca_n_train_rows"] == EXPECTED_PCA_TRAIN_ROWS
    assert cfg["pca_n_train_tasks"] == EXPECTED_PCA_TRAIN_TASKS
    assert cfg["retrieval"] == "intention_k3"
    assert cfg["retrieval_k"] == 3
    assert cfg["replan"] == 20
    assert cfg["steer_steps"] == 25
    assert cfg["chunk_size"] == 50
    assert cfg["flow_steps"] == 10
    assert cfg["late_stage_cutoff"] == "disabled"
    assert cfg["nested_acquisition_seed"] == 0


def test_e100_is_strict_extension_of_e10_and_e50():
    ids = [f"ep-{i:03d}" for i in range(300)]
    nested = nested_memory_episodes(ids, (10, 50, 100), 0)
    assert nested[10] == nested[50][:10]
    assert nested[50] == nested[100][:50]
    assert set(nested[10]) < set(nested[50]) < set(nested[100])
    assert len(nested[100]) == 100


def test_e100_holdout_roster_is_the_ten_seed42_tasks():
    from eval_ema_holdout10_one_memory import _held_out
    from eval_pca8_e100_holdout import MEMORY_SIZE, NESTED_SIZES

    held = _held_out()
    assert len(held) == 10
    assert set(held).issubset(EVAL_TASKS)
    assert NESTED_SIZES == (10, 50, 100)
    assert MEMORY_SIZE == 100
