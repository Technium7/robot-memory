import numpy as np
import torch

from robot_memory.manifest import config_fingerprint, validate_manifest
from robot_memory.memory_bank import save_bank
from robot_memory.multitask import (
    assert_disjoint_episode_ids,
    assert_filter_parity,
    balanced_episode_sample,
    concat_banks,
    count_source_demonstrations,
    paired_outcomes,
    source_task_summary,
)
from robot_memory.retrieved_steering import CosineRetriever
from robot_memory.tasks import dataset_dir_for, make_episode_id
from robot_memory.train_loop import make_task_balanced_batches


def _scene(index, *, target=None):
    return {
        "obj_init_pos": [float(index), 0.2, 0.02],
        "_target_pos": [0.1, 0.8, 0.02] if target is None else target,
        "goal": [0.12, 0.7, 0.02],
    }


def _manifest(task, roles, *, vary_target=True):
    episodes = {}
    role_ids = {role: [] for role in ("compressor_train", "compressor_val", "retrieval_test", "memory_pool", "online_eval")}
    index = 0
    for role, count in roles.items():
        for _ in range(count):
            index += 1
            episode_id = make_episode_id(task, index)
            target = [0.0, float(index), 0.02] if vary_target else [0.12, 0.7, 0.0]
            scene = _scene(index, target=target)
            episodes[episode_id] = {
                "episode_id": episode_id,
                "role": role,
                "task": task,
                "seed": 1000 + index,
                "success": True if role != "online_eval" else None,
                "has_demo": role != "online_eval",
                "n_steps": 20 if role != "online_eval" else 0,
                "config_fingerprint": config_fingerprint(scene, version=1 if task == "push-wall-v3" else 2, task=task),
                "scene": scene,
            }
            role_ids[role].append(episode_id)
    return {
        "task": task,
        "roles": role_ids,
        "episodes": episodes,
        "expected_sizes": {role: len(ids) for role, ids in role_ids.items()},
        "fingerprint_version": 1 if task == "push-wall-v3" else 2,
    }


def test_push_wall_fingerprint_string_is_unchanged_by_extra_fields():
    scene = {
        "obj_init_pos": [0.1, 0.2, 0.3],
        "_target_pos": [0.4, 0.5, 0.6],
        "goal": [1.0, 2.0, 3.0],
        "_last_rand_vec": [9.0, 9.0, 9.0],
    }
    assert config_fingerprint(scene) == "obj=(0.1, 0.2, 0.3)|target=(0.4, 0.5, 0.6)"
    richer = config_fingerprint(scene, version=2, task="peg-insert-side-v3")
    assert richer.startswith("task=peg-insert-side-v3|")
    assert "goal=" in richer


def test_episode_ids_include_task_and_do_not_collide():
    push = make_episode_id("push-wall-v3", 1)
    peg = make_episode_id("peg-insert-side-v3", 1)
    pick = make_episode_id("bin-picking-v3", 1)
    assert push == "pw-000001"
    assert peg == "peg-insert-side-v3-000001"
    assert len({push, peg, pick}) == 3
    assert dataset_dir_for("push-wall-v3").name == "kv_push_wall"
    assert dataset_dir_for("bin-picking-v3").name == "bin-picking-v3"


def test_bin_picking_may_keep_a_fixed_target():
    manifest = _manifest(
        "bin-picking-v3",
        {"compressor_train": 2, "compressor_val": 1, "retrieval_test": 1, "memory_pool": 1, "online_eval": 1},
        vary_target=False,
    )
    validate_manifest(manifest, None)


def test_push_wall_still_requires_the_target_to_vary():
    manifest = _manifest(
        "push-wall-v3",
        {"compressor_train": 2, "compressor_val": 1, "retrieval_test": 1, "memory_pool": 1, "online_eval": 1},
        vary_target=False,
    )
    try:
        validate_manifest(manifest, None)
    except ValueError as exc:
        assert "_target_pos" in str(exc)
    else:
        raise AssertionError("fixed push-wall target was accepted")


def test_concat_splits_allows_repeated_windows_from_one_episode():
    from robot_memory.train_loop import SplitTensors
    from robot_memory.multitask import concat_splits

    left = SplitTensors(
        features=torch.zeros(2, 1, 4),
        actions=torch.zeros(2, 3, 2),
        episode_ids=["peg-insert-side-v3-000001", "peg-insert-side-v3-000001"],
        timesteps=[0, 16],
        tasks=["peg-insert-side-v3", "peg-insert-side-v3"],
    )
    right = SplitTensors(
        features=torch.ones(1, 1, 4),
        actions=torch.ones(1, 3, 2),
        episode_ids=["bin-picking-v3-000001"],
        timesteps=[0],
        tasks=["bin-picking-v3"],
    )
    combined = concat_splits([left, right])
    assert combined.features.shape[0] == 3
    assert combined.tasks == ["peg-insert-side-v3", "peg-insert-side-v3", "bin-picking-v3"]
    right.episode_ids = ["peg-insert-side-v3-000001"]
    try:
        concat_splits([left, right])
    except ValueError as exc:
        assert "repeat" in str(exc)
    else:
        raise AssertionError("an episode shared by two tasks was accepted")


def test_combined_tasks_keep_disjoint_ids_and_reject_train_memory():
    roles = {"compressor_train": 1, "compressor_val": 1, "retrieval_test": 1, "memory_pool": 2, "online_eval": 1}
    manifests = [_manifest(task, roles) for task in ("push-wall-v3", "peg-insert-side-v3", "bin-picking-v3")]
    assert_disjoint_episode_ids(manifests)
    copied = _manifest("peg-insert-side-v3", roles)
    copied["roles"]["memory_pool"][0] = manifests[0]["roles"]["memory_pool"][0]
    try:
        assert_disjoint_episode_ids([manifests[0], copied])
    except ValueError as exc:
        assert "both" in str(exc)
    else:
        raise AssertionError("shared episode id was accepted")


def test_task_balanced_batches_give_each_task_the_same_count():
    tasks = ["push-wall-v3"] * 8 + ["peg-insert-side-v3"] * 4 + ["bin-picking-v3"] * 12
    episode_ids = [f"ep-{index // 4}" for index in range(len(tasks))]
    timesteps = [index * 20 for index in range(len(tasks))]
    batches = make_task_balanced_batches(episode_ids, timesteps, tasks, batch_size=6, rng=np.random.default_rng(0), min_timestep_gap=16)
    assert batches
    for batch in batches:
        counts = {}
        for index in batch:
            counts[tasks[index]] = counts.get(tasks[index], 0) + 1
        assert len(set(counts.values())) == 1
        assert sum(counts.values()) == 6


def test_task_filter_matches_the_separate_bank_and_blocks_other_tasks():
    task_z = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0], [0.8, 0.2]]), dim=-1)
    other_z = torch.nn.functional.normalize(torch.tensor([[0.0, 1.0], [0.1, 0.9]]), dim=-1)
    task_actions = torch.zeros(2, 2, 2)
    other_actions = torch.ones(2, 2, 2)
    task_bank = {
        "z": task_z,
        "action_chunk": task_actions,
        "episode_id": ["peg-insert-side-v3-000001", "peg-insert-side-v3-000002"],
        "timestep": [0, 4],
        "task_id": ["peg-insert-side-v3", "peg-insert-side-v3"],
    }
    other_bank = {
        "z": other_z,
        "action_chunk": other_actions,
        "episode_id": ["bin-picking-v3-000001", "bin-picking-v3-000002"],
        "timestep": [0, 4],
        "task_id": ["bin-picking-v3", "bin-picking-v3"],
    }
    mixed = concat_banks([task_bank, other_bank])
    queries = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.7, 0.1]])
    assert_filter_parity(task_bank, mixed, "peg-insert-side-v3", queries)
    open_retriever = CosineRetriever(
        mixed["z"],
        mixed["action_chunk"],
        episode_ids=mixed["episode_id"],
        task_ids=mixed["task_id"],
        timesteps=mixed["timestep"],
    )
    open_retriever.retrieve(torch.tensor([0.0, 1.0]))
    assert open_retriever.last_diagnostics["source_tasks"] == ["bin-picking-v3"]
    assert count_source_demonstrations(mixed) == {"bin-picking-v3": 2, "peg-insert-side-v3": 2}


def test_balanced_demonstration_counts_are_not_window_counts():
    pools = {
        "push-wall-v3": [f"pw-{index:06d}" for index in range(50)],
        "peg-insert-side-v3": [f"peg-insert-side-v3-{index:06d}" for index in range(50)],
        "bin-picking-v3": [f"bin-picking-v3-{index:06d}" for index in range(50)],
    }
    small = balanced_episode_sample(pools, 50, seed=1)
    assert sum(len(episodes) for episodes in small.values()) == 50
    assert max(len(episodes) for episodes in small.values()) - min(len(episodes) for episodes in small.values()) <= 1
    full = balanced_episode_sample(pools, 150, seed=1)
    assert {len(episodes) for episodes in full.values()} == {50}


def test_paired_outcomes_count_rescues_and_regressions():
    base = [
        {"episode_id": "a", "success": False},
        {"episode_id": "b", "success": True},
        {"episode_id": "c", "success": True},
    ]
    steered = [
        {"episode_id": "a", "success": True},
        {"episode_id": "b", "success": False},
        {"episode_id": "c", "success": True},
    ]
    counts = paired_outcomes(base, steered)
    assert counts["rescued"] == 1
    assert counts["regressed"] == 1
    assert counts["both_success"] == 1
    summary = source_task_summary(
        [
            {"retrieval": {"source_tasks": ["peg-insert-side-v3", "bin-picking-v3"], "mean_top_score": 0.5}},
            {"retrieval": {"source_tasks": ["peg-insert-side-v3"], "mean_top_score": 0.7}},
        ],
        "peg-insert-side-v3",
    )
    assert summary["fraction_correct_task"] == 2 / 3
    assert abs(summary["cross_task_frequency"] - (1 / 3)) < 1e-8


def test_memory_bank_records_task_and_rejects_train_ids(tmp_path):
    manifest = _manifest(
        "peg-insert-side-v3",
        {"compressor_train": 1, "compressor_val": 1, "retrieval_test": 1, "memory_pool": 1, "online_eval": 1},
    )
    episode_id = manifest["roles"]["memory_pool"][0]
    arrays = {
        "z": torch.zeros(1, 4),
        "action_chunk": torch.zeros(1, 2, 2),
        "episode_id": [episode_id],
        "timestep": [0],
        "task_id": ["peg-insert-side-v3"],
    }
    path = tmp_path / "bank.npz"
    save_bank(path, arrays, {"encoder": "last_h"}, manifest)
    stored = np.load(path)
    assert stored["task_id"].tolist() == ["peg-insert-side-v3"]
    arrays["episode_id"] = [manifest["roles"]["compressor_train"][0]]
    try:
        save_bank(tmp_path / "bad.npz", arrays, {"encoder": "last_h"}, manifest)
    except AssertionError:
        pass
    else:
        raise AssertionError("train episode was stored in a memory bank")
