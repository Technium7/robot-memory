import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from robot_memory.compressors import AllKVCompressor, LastKVCompressor, build_compressor
from robot_memory.contrastive import action_contrastive_loss
from robot_memory.dtw import pairwise_dtw
from robot_memory.features import fit_standardizer, load_windows, save_episode_features, save_standardizer
from robot_memory.kv_cache import freeze_module, pool_kv_tensors
from robot_memory.manifest import (
    assert_memory_episode_ids,
    assert_roles_allowed,
    config_fingerprint,
    validate_manifest,
    write_manifest,
)
from robot_memory.memory_bank import (
    assert_same_memory_contents,
    build_bank_arrays,
    nested_episode_sets,
)
from robot_memory.train_loop import (
    SplitTensors,
    TrainConfig,
    _optimizer_step_succeeded,
    make_batches,
    representative_train_indexes,
    train_compressor,
)


def _manifest(roles):
    episodes = {}
    role_ids = {role: [] for role in ("compressor_train", "compressor_val", "retrieval_test", "memory_pool", "online_eval")}
    index = 0
    for role, count in roles.items():
        for _ in range(count):
            episode_id = f"pw-{index:06d}"
            index += 1
            scene = {
                "obj_init_pos": [float(index), 0.1, 0.02],
                "_target_pos": [0.0, float(index) / 10.0, 0.02],
                "goal": [0.05, 0.8, 0.015],
            }
            episodes[episode_id] = {
                "episode_id": episode_id,
                "role": role,
                "seed": 10000 + index,
                "success": True if role != "online_eval" else None,
                "has_demo": role != "online_eval",
                "n_steps": 20 if role != "online_eval" else 0,
                "config_fingerprint": config_fingerprint(scene),
                "scene": scene,
            }
            role_ids[role].append(episode_id)
    return {
        "roles": role_ids,
        "episodes": episodes,
        "expected_sizes": {role: len(ids) for role, ids in role_ids.items()},
    }


def test_manifest_rejects_shared_episode_ids():
    manifest = _manifest(
        {
            "compressor_train": 2,
            "compressor_val": 1,
            "retrieval_test": 1,
            "memory_pool": 1,
            "online_eval": 1,
        }
    )
    validate_manifest(manifest, None)
    stolen = manifest["roles"]["compressor_train"][0]
    manifest["roles"]["memory_pool"].append(stolen)
    try:
        validate_manifest(manifest, None)
    except ValueError as exc:
        assert "both" in str(exc)
    else:
        raise AssertionError("overlap was accepted")


def test_manifest_rejects_shared_configurations():
    manifest = _manifest(
        {
            "compressor_train": 2,
            "compressor_val": 1,
            "retrieval_test": 1,
            "memory_pool": 1,
            "online_eval": 1,
        }
    )
    first = manifest["roles"]["compressor_train"][0]
    other = manifest["roles"]["online_eval"][0]
    manifest["episodes"][other]["config_fingerprint"] = manifest["episodes"][first]["config_fingerprint"]
    manifest["episodes"][other]["scene"] = manifest["episodes"][first]["scene"]
    try:
        validate_manifest(manifest, None)
    except ValueError as exc:
        assert "configuration" in str(exc)
    else:
        raise AssertionError("shared configuration was accepted")


def test_memory_bank_cannot_use_train_or_online_ids():
    manifest = _manifest(
        {
            "compressor_train": 2,
            "compressor_val": 1,
            "retrieval_test": 1,
            "memory_pool": 2,
            "online_eval": 1,
        }
    )
    assert_memory_episode_ids(manifest["roles"]["memory_pool"], manifest)
    try:
        assert_memory_episode_ids(manifest["roles"]["compressor_train"], manifest)
    except AssertionError:
        pass
    else:
        raise AssertionError("train ids were accepted as memory")
    try:
        assert_roles_allowed(("memory_pool",), ("compressor_train",))
    except AssertionError:
        pass
    else:
        raise AssertionError("memory_pool was readable as training data")


def test_padding_is_excluded_and_suffix_is_rejected():
    valid = torch.tensor([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    keys = []
    values = []
    for layer in range(2):
        key = torch.zeros(2, 2, 3, 4)
        key[0, :, 0, :] = layer + 1
        key[0, :, 1, :] = 100
        key[1, :, 0, :] = 3
        key[1, :, 1, :] = 5
        key[:, :, 2, :] = 100
        value = key + 0.5
        keys.append(key)
        values.append(value)
    pooled = pool_kv_tensors(keys, values, valid.bool())
    # Row 0 keeps only token 0. Row 1 averages tokens 0 and 1. Token 2 is padding.
    assert torch.allclose(pooled.features[0, 0, :8], torch.full((8,), 1.0))
    assert torch.allclose(pooled.features[0, 1, :8], torch.full((8,), 2.0))
    assert torch.allclose(pooled.features[1, 0, :8], torch.full((8,), 4.0))
    keys[0] = torch.zeros(2, 2, 4, 4)
    values[0] = torch.zeros(2, 2, 4, 4)
    try:
        pool_kv_tensors(keys, values, valid.bool())
    except ValueError as exc:
        assert "Suffix" in str(exc)
    else:
        raise AssertionError("longer-than-prefix cache was pooled")


def test_identical_sequences_have_zero_dtw_and_uniform_loss():
    actions = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]] * 4)
    distances = pairwise_dtw(actions)
    assert torch.allclose(distances, torch.zeros_like(distances), atol=1e-5)
    embeddings = torch.nn.functional.normalize(torch.ones(4, 8), dim=-1)
    loss, _ = action_contrastive_loss(embeddings, actions, tau_z=0.1, tau_a=1.0, distances=distances)
    assert torch.allclose(loss, torch.tensor(math.log(3.0)), atol=1e-5)


def test_compressor_outputs_are_unit_vectors_and_receive_gradients():
    last = LastKVCompressor(layer_dim=8, embedding_dim=4)
    linear_layers = [layer for layer in last.mlp.net if isinstance(layer, nn.Linear)]
    assert [tuple(layer.weight.shape) for layer in linear_layers] == [(256, 8), (4, 256)]
    all_kv = AllKVCompressor(n_layers=2, layer_dim=8, embedding_dim=4)
    assert torch.allclose(all_kv.layer_weights(), torch.full((2,), 0.5))
    features = torch.randn(6, 2, 8)
    last_z = last(features[:, -1])
    all_z = all_kv(features)
    assert last_z.shape == (6, 4)
    assert all_z.shape == (6, 4)
    assert torch.allclose(last_z.norm(dim=-1), torch.ones(6), atol=1e-5)
    assert torch.allclose(all_z.norm(dim=-1), torch.ones(6), atol=1e-5)
    actions = torch.randn(6, 4, 2)
    loss, _ = action_contrastive_loss(last_z, actions, tau_z=0.1, tau_a=1.0)
    loss.backward()
    assert last.mlp.net[0].weight.grad.abs().sum() > 0
    frozen = nn.Linear(4, 4)
    freeze_module(frozen)
    assert all(not parameter.requires_grad for parameter in frozen.parameters())


def test_training_separates_action_clusters_without_collapse():
    features = torch.zeros(8, 2, 8)
    features[:4, -1] = torch.tensor([1.0, 0.0, 0.5, -0.5, 0.2, -0.2, 0.1, 0.3])
    features[4:, -1] = torch.tensor([-1.0, 0.4, -0.6, 0.7, -0.2, 0.8, -0.4, 0.1])
    actions = torch.zeros(8, 4, 2)
    actions[4:] = 1
    split_train = SplitTensors(features, actions, ["a", "a", "a", "a", "b", "b", "b", "b"], [0, 20, 40, 60, 0, 20, 40, 60])
    module = build_compressor("last_kv", n_layers=2, layer_dim=8, embedding_dim=4)
    result = train_compressor(
        module,
        "last_kv",
        split_train,
        split_train,
        TrainConfig(
            batch_size=8,
            max_epochs=40,
            early_stopping_patience=40,
            seed=42,
            tau_a=0.5,
            tau_z=0.1,
            min_timestep_gap=16,
            device="cpu",
            learning_rate=1e-2,
        ),
    )
    assert result["history"][-1]["loss"] < result["history"][0]["loss"]
    with torch.no_grad():
        embedding = module(features[:, -1])
    within = torch.dot(embedding[0], embedding[1]).item()
    between = torch.dot(embedding[0], embedding[4]).item()
    assert within > between
    assert embedding.std() > 0.01


def test_centered_training_records_the_train_split_mean():
    features = torch.zeros(8, 1, 8)
    features[:4, 0] = torch.tensor([1.0, 0.0, 0.5, -0.5, 0.2, -0.2, 0.1, 0.3])
    features[4:, 0] = torch.tensor([-1.0, 0.4, -0.6, 0.7, -0.2, 0.8, -0.4, 0.1])
    actions = torch.zeros(8, 4, 2)
    actions[4:] = 1
    episodes = ["a", "a", "b", "b", "c", "c", "d", "d"]
    times = [0, 20, 0, 20, 0, 20, 0, 20]
    split = SplitTensors(features, actions, episodes, times)
    module = build_compressor("last_h", n_layers=1, layer_dim=8, embedding_dim=4)
    result = train_compressor(
        module,
        "last_h",
        split,
        split,
        TrainConfig(
            batch_size=8,
            max_epochs=1,
            early_stopping_patience=1,
            seed=0,
            tau_a=0.5,
            tau_z=0.1,
            min_timestep_gap=16,
            device="cpu",
            center_embeddings=True,
        ),
    )
    assert len(result["center_mean"]) == 4
    assert all(math.isfinite(value) for value in result["center_mean"])
    assert result["ema_centered"] is False
    assert result["ema_mean"] is None


def test_representative_train_indexes_balance_tasks_and_stay_fixed():
    episodes = [f"e{index}" for index in range(6)]
    tasks = ["peg", "peg", "peg", "peg", "bin", "bin"]
    times = [0, 10, 20, 30, 0, 15]
    split = SplitTensors(
        torch.zeros(6, 1, 2),
        torch.zeros(6, 2, 2),
        episodes,
        times,
        tasks,
    )
    first = representative_train_indexes(split)
    assert first == representative_train_indexes(split)
    chosen = [tasks[index] for index in first]
    assert chosen.count("peg") == chosen.count("bin") == 2
    assert representative_train_indexes(
        SplitTensors(torch.zeros(4, 1, 2), torch.zeros(4, 2, 2), episodes[:4], times[:4], None)
    ) == [0, 1, 2, 3]


def test_ema_training_restores_the_mean_from_the_selected_epoch():
    features = torch.zeros(8, 1, 8)
    features[:4, 0] = torch.tensor([1.0, 0.0, 0.5, -0.5, 0.2, -0.2, 0.1, 0.3])
    features[4:, 0] = torch.tensor([-1.0, 0.4, -0.6, 0.7, -0.2, 0.8, -0.4, 0.1])
    actions = torch.zeros(8, 4, 2)
    actions[4:] = 1
    episodes = ["a", "a", "b", "b", "c", "c", "d", "d"]
    times = [0, 20, 0, 20, 0, 20, 0, 20]
    tasks = ["peg", "peg", "bin", "bin", "peg", "peg", "bin", "bin"]
    split = SplitTensors(features, actions, episodes, times, tasks)
    module = build_compressor("last_h", n_layers=1, layer_dim=8, embedding_dim=4)
    result = train_compressor(
        module,
        "last_h",
        split,
        split,
        TrainConfig(
            batch_size=4,
            max_epochs=3,
            early_stopping_patience=3,
            seed=0,
            tau_a=0.5,
            tau_z=0.1,
            min_timestep_gap=16,
            device="cpu",
            ema_centered=True,
            ema_momentum=0.0,
            balance_tasks=True,
            learning_rate=1e-2,
        ),
    )
    assert result["center_mean"] is None
    assert result["ema_centered"] is True
    assert result["ema_momentum"] == 0.0
    assert len(result["ema_mean"]) == 4
    assert all(math.isfinite(value) for value in result["ema_mean"])
    selected = result["history"][result["best_epoch"]]["ema_mean"]
    assert result["ema_mean"] == selected
    assert any(row["ema_mean"] != selected for row in result["history"])
    assert "val_recall_at_1" in result["history"][0]
    assert "val_recall_at_5" in result["history"][0]


def test_ema_update_skips_a_non_finite_step():
    assert not _optimizer_step_succeeded(torch.tensor(float("nan")), [nn.Parameter(torch.zeros(2))])
    assert not _optimizer_step_succeeded(torch.tensor(1.0), [nn.Parameter(torch.tensor([float("inf")]))])
    assert _optimizer_step_succeeded(torch.tensor(1.0), [nn.Parameter(torch.ones(2))])


def test_batch_and_ema_centering_cannot_run_together():
    features = torch.zeros(4, 1, 4)
    actions = torch.zeros(4, 2, 2)
    actions[2:] = 1
    split = SplitTensors(features, actions, ["a", "a", "b", "b"], [0, 20, 0, 20])
    module = build_compressor("last_h", n_layers=1, layer_dim=4, embedding_dim=4)
    try:
        train_compressor(
            module,
            "last_h",
            split,
            split,
            TrainConfig(center_embeddings=True, ema_centered=True, max_epochs=1),
        )
    except ValueError as exc:
        assert "separate" in str(exc)
    else:
        raise AssertionError("batch centering and EMA centering must not combine")


def test_nested_banks_share_actions_and_do_not_train(tmp_path: Path):
    sets = nested_episode_sets(["e0", "e1", "e2", "e3"], [1, 2, 4], seed=42)
    assert sets["1"][0] in sets["2"]
    assert set(sets["2"]) <= set(sets["4"])
    module = LastKVCompressor(layer_dim=4, embedding_dim=4)
    before = {name: parameter.detach().clone() for name, parameter in module.named_parameters()}
    episodes = []
    for episode_id in sets["2"]:
        episodes.append(
            {
                "episode_id": episode_id,
                "features": torch.randn(3, 2, 4),
                "timesteps": [0, 4, 8],
                "actions_padded": torch.randn(12, 6),
            }
        )
    arrays = build_bank_arrays(module, "last_kv", episodes, chunk_size=6, device="cpu")
    for name, parameter in module.named_parameters():
        assert torch.equal(before[name], parameter.detach())
    other = dict(arrays)
    other["z"] = torch.randn_like(arrays["z"])
    assert_same_memory_contents(arrays, other)
    assert arrays["action_chunk"].shape[1:] == (6, 6)
    manifest = _manifest(
        {
            "compressor_train": 1,
            "compressor_val": 1,
            "retrieval_test": 1,
            "memory_pool": 2,
            "online_eval": 1,
        }
    )
    # The synthetic bank uses e* ids, so the assertion is exercised on the manifest helper above.
    write_manifest(tmp_path / "manifest.json", manifest)


def test_batches_keep_adjacent_windows_apart():
    episodes = ["a", "a", "a", "b"]
    timesteps = [0, 4, 20, 0]
    batches = make_batches(episodes, timesteps, batch_size=4, rng=np.random.default_rng(0), min_timestep_gap=16)
    for batch in batches:
        chosen = [(episodes[index], timesteps[index]) for index in batch]
        for left_index, left in enumerate(chosen):
            for right in chosen[left_index + 1 :]:
                if left[0] == right[0]:
                    assert abs(left[1] - right[1]) >= 16


def test_feature_loader_refuses_memory_pool(tmp_path: Path):
    manifest = _manifest(
        {
            "compressor_train": 1,
            "compressor_val": 1,
            "retrieval_test": 1,
            "memory_pool": 1,
            "online_eval": 1,
        }
    )
    (tmp_path / "episodes").mkdir()
    for episode_id, record in manifest["episodes"].items():
        directory = tmp_path / "episodes" / episode_id
        directory.mkdir()
        (directory / "meta.json").write_text(__import__("json").dumps(record))
        if record["has_demo"]:
            actions = np.zeros((20, 4), dtype=np.float32)
            np.save(directory / "actions.npy", actions)
            features = np.zeros((2, 2, 4), dtype=np.float16)
            save_episode_features(
                tmp_path / "features" / f"{episode_id}.npz",
                pooled=features,
                timesteps=np.asarray([0, 4], dtype=np.int32),
                actions_norm=actions,
                actions_padded=np.zeros((20, 8), dtype=np.float32),
                action_horizon=16,
            )
    (tmp_path / "features" / "index.json").write_text('{"action_horizon": 16}')
    stats = fit_standardizer(torch.zeros(2, 2, 4))
    save_standardizer(tmp_path / "features" / "train_standardizer.npz", stats, source_role="compressor_train")
    try:
        save_standardizer(tmp_path / "features" / "bad.npz", stats, source_role="memory_pool")
    except AssertionError:
        pass
    else:
        raise AssertionError("standardizer accepted memory_pool")
    load_windows(tmp_path, manifest, "compressor_train", allowed=("compressor_train",))
    try:
        load_windows(tmp_path, manifest, "memory_pool", allowed=("compressor_train",))
    except AssertionError:
        pass
    else:
        raise AssertionError("training loader read memory_pool")
    try:
        load_windows(tmp_path, manifest, "retrieval_test", allowed=("compressor_val",))
    except AssertionError:
        pass
    else:
        raise AssertionError("validation loader read retrieval_test")


def test_transform_network_starts_at_identity_and_rotates_the_prior():
    import math

    from robot_memory.action_invariant import (
        ActionTransformNet,
        apply_normalized_transform,
        invariant_alignment,
        transformation_loss,
    )

    network = ActionTransformNet(8)
    z = torch.zeros(2, 2, 8)
    scale, theta = network(z, z)
    assert torch.allclose(scale, torch.ones_like(scale), atol=1e-5)
    assert torch.allclose(theta, torch.zeros_like(theta), atol=1e-5)
    assert float(transformation_loss(scale, theta, scale, theta)) == 0.0

    step = torch.tensor([[1.0, 0.0, 0.0, 0.5]])
    rotated = apply_normalized_transform(
        step,
        torch.tensor(2.0),
        torch.tensor(math.pi / 2),
        mean=torch.zeros(4),
        std=torch.ones(4),
    )
    assert torch.allclose(rotated, torch.tensor([[0.0, 2.0, 0.0, 0.5]]), atol=1e-5)

    forward = torch.zeros(4, 4)
    forward[:, 0] = 0.2
    sideways = torch.zeros(4, 4)
    sideways[:, 1] = 0.2
    _distance, chosen_scale, chosen_theta = invariant_alignment(torch.stack([forward, sideways]))
    assert abs(float(chosen_scale[0, 1]) - 1.0) < 1e-5
    wrapped = math.atan2(math.sin(float(chosen_theta[0, 1]) + math.pi / 2), math.cos(float(chosen_theta[0, 1]) + math.pi / 2))
    assert abs(wrapped) < 1e-4


def test_prefill_prefix_returns_the_final_prefix_residual():
    from robot_memory.kv_cache import prefill_prefix

    class _Config:
        use_cache = True

    class _Vlm(nn.Module):
        def forward(self, attention_mask, position_ids, past_key_values, inputs_embeds, use_cache):
            del attention_mask, position_ids, past_key_values, use_cache
            return [inputs_embeds[0] + 3, None], "cache"

    class _Model:
        config = _Config()

        def __init__(self):
            self.vlm_with_expert = _Vlm()

        def embed_prefix(self, images, img_masks, lang_tokens, lang_masks, state):
            del images, img_masks, lang_tokens, lang_masks, state
            embeddings = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)
            pad = torch.tensor([[True, True, False]])
            attention = torch.zeros(1, 3, dtype=torch.bool)
            return embeddings, pad, attention

    cache, mask, prefix_out = prefill_prefix(_Model(), None, None, None, None, None)
    assert cache == "cache"
    assert torch.equal(mask, torch.tensor([[True, True, False]]))
    assert torch.allclose(prefix_out, torch.arange(12, dtype=torch.float32).reshape(1, 3, 4) + 3)


def test_hidden_mean_excludes_padding_tokens():
    from robot_memory.kv_cache import pool_hidden

    hidden = torch.tensor([[[1.0, 10.0], [3.0, 30.0], [100.0, 1000.0]]])
    mask = torch.tensor([[True, True, False]])
    pooled = pool_hidden(hidden, mask)
    assert torch.allclose(pooled, torch.tensor([[2.0, 20.0]]))


def test_invariant_dtw_matches_a_rotated_chunk_and_keeps_gripper():
    from robot_memory.action_invariant import invariant_pairwise_dtw

    forward = torch.zeros(4, 4)
    forward[:, 0] = 0.2
    sideways = torch.zeros(4, 4)
    sideways[:, 1] = 0.2
    actions = torch.stack([forward, sideways], dim=0)
    raw = pairwise_dtw(actions)[0, 1]
    invariant = invariant_pairwise_dtw(actions)[0, 1]
    assert float(invariant) < float(raw) * 0.05
    assert float(invariant) <= float(raw) + 1e-5

    closed = forward.clone()
    closed[:, 3] = 1.0
    gripper = torch.stack([forward, closed], dim=0)
    assert float(invariant_pairwise_dtw(gripper)[0, 1]) > 0.5


def test_path_invariant_dtw_aligns_relative_paths_and_preserves_gripper_phase():
    import math

    from robot_memory.action_invariant import path_invariant_alignment, path_invariant_pairwise_dtw

    curved = torch.tensor(
        [[0.2, 0.0, 0.0, -1.0], [0.0, 0.1, 0.0, -1.0], [0.1, 0.0, 0.0, 1.0]]
    )
    rotated = torch.stack([-curved[:, 1], curved[:, 0], curved[:, 2], curved[:, 3]], dim=-1)
    distance, scale, theta = path_invariant_alignment(torch.stack([curved, rotated]))
    assert float(distance[0, 1]) < 1e-5
    assert float(scale[0, 1]) == 1.0
    wrapped = math.atan2(math.sin(float(theta[0, 1]) + math.pi / 2), math.cos(float(theta[0, 1]) + math.pi / 2))
    assert abs(wrapped) < 1e-4

    wrong_gripper = rotated.clone()
    wrong_gripper[:, 3] = torch.tensor([1.0, -1.0, -1.0])
    distances = path_invariant_pairwise_dtw(torch.stack([curved, wrong_gripper]))
    assert float(distances[0, 1]) > 0.5


def test_cmass_aal_dtw_is_yaw_and_scale_invariant_with_optional_action_channels():
    from robot_memory.action_invariant import cmass_invariant_pairwise_dtw

    curved = torch.tensor(
        [[0.2, 0.0, 0.02, -1.0], [0.0, 0.1, -0.01, -1.0], [-0.1, 0.1, 0.03, 1.0]]
    )
    rotated_and_scaled = torch.stack(
        [-2.0 * curved[:, 1], 2.0 * curved[:, 0], 2.0 * curved[:, 2], curved[:, 3]], dim=-1
    )
    actions = torch.stack([curved, rotated_and_scaled])
    distances = cmass_invariant_pairwise_dtw(actions)
    assert float(distances[0, 1]) < 1e-5

    different_z = rotated_and_scaled.clone()
    different_z[:, 2] += 0.2
    assert float(cmass_invariant_pairwise_dtw(torch.stack([curved, different_z]))[0, 1]) > 0.1

    different_gripper = rotated_and_scaled.clone()
    different_gripper[:, 3] = -different_gripper[:, 3]
    assert float(cmass_invariant_pairwise_dtw(torch.stack([curved, different_gripper]))[0, 1]) > 0.5
    assert float(
        cmass_invariant_pairwise_dtw(torch.stack([curved, different_gripper]), gripper_weight=0.0)[0, 1]
    ) < 1e-5
