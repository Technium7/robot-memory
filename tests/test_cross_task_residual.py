"""Tests for held-out filtering, oracle retrieval, masks, alignment, and residuals."""

from __future__ import annotations

import numpy as np
import torch

from robot_memory.action_conditioned import (
    ActionConditionedCompressor,
    cross_task_contrastive_loss,
    direction_distance,
    predicted_action_prefix,
)
from robot_memory.action_metrics import chunk_distance_record, direction_cosine
from robot_memory.flow_steering import integrate_noise_at_one, steering_prior_weight
from robot_memory.geometric_alignment import align_commands
from robot_memory.heldout import assert_protocol, candidate_mask
from robot_memory.online_oracle import LiveOracleSteerer
from robot_memory.oracle_retrieval import argmin_dtw, select_query_rows
from robot_memory.retrieved_steering import RetrievedActionSteerer
from robot_memory.residual_memory import (
    apply_residual,
    average_base_prediction,
    first_step_clean_action,
    integrate_toward_target,
    parallel_perpendicular,
    prediction_variance,
    residual_chunk,
)
from robot_memory.transfer_stats import mcnemar_pvalue, paired_counts


class _IdentityNormalizer:
    def _normalize_action(self, actions, inverse=False):
        del inverse
        return actions


class _RawEnv:
    def __init__(self) -> None:
        self.data = object()
        self.model = object()

    def _get_obs(self):
        return np.zeros(4)


def test_held_out_mask_drops_the_query_task_and_same_episode():
    tasks = ["stick-push-v3", "sweep-into-v3", "stick-push-v3"]
    episodes = ["ep-a", "ep-b", "ep-c"]
    cross = candidate_mask(tasks, "stick-push-v3", same_task=False)
    assert cross == [False, True, False]
    same = candidate_mask(
        tasks,
        "stick-push-v3",
        same_task=True,
        episode_ids=episodes,
        query_episode="ep-a",
    )
    assert same == [False, False, True]
    assert_protocol("memory-held-out", "stick-push-v3", ["stick-push-v3"])
    try:
        assert_protocol("strict", "stick-push-v3", ["stick-push-v3", "sweep-into-v3"])
    except ValueError as exc:
        assert "strict" in str(exc)
    else:
        raise AssertionError("strict protocol accepted a task that was used in training")


def test_query_rows_are_deterministic_and_cover_each_episode():
    tasks = ["a", "a", "a", "b"]
    episodes = ["a-1", "a-1", "a-0", "b-0"]
    times = [0, 8, 0, 0]
    rows = select_query_rows(tasks, episodes, times, "a", windows_per_episode=1)
    assert rows == [2, 1]


def test_oracle_dtw_skips_the_query_task_even_when_it_is_closer():
    bank = torch.tensor(
        [
            [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
            [[1.0, 0.2, 0.0, 0.0], [1.0, 0.2, 0.0, 0.0]],
            [[0.0, 4.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0]],
        ]
    )
    allowed = torch.tensor([False, True, True])
    index, distance = argmin_dtw(bank[0], bank, allowed)
    assert index == 1
    assert distance < argmin_dtw(bank[0], bank, torch.tensor([False, False, True]))[1]


def test_near_zero_direction_is_withheld():
    still = torch.zeros(1, 4, 4)
    moving = still.clone()
    moving[..., 0] = 1
    cosine, valid = direction_cosine(still, moving)
    assert not bool(valid[0].item())
    assert cosine[0].isnan().item()
    record = chunk_distance_record(
        still[0],
        moving[0],
        mean=torch.zeros(4),
        std=torch.ones(4),
    )
    assert record["direction_cosine"] is None
    assert record["direction_valid"] is False


def test_prefix_mask_uses_published_prior_weight_and_leaves_the_tail_unsteered():
    time = torch.tensor([0.25, 0.5])
    mask = torch.tensor([[[1.0], [1.0], [0.0]], [[1.0], [0.0], [0.0]]])
    weight = steering_prior_weight(time, mask, exponent=2.0)
    expected_time = time.square().reshape(2, 1, 1)
    assert torch.allclose(weight, expected_time * mask)


def test_dimension_mask_leaves_the_gripper_on_the_base_sample():
    torch.manual_seed(0)
    noise = torch.randn(1, 3, 4)
    prior = torch.randn(1, 3, 4)

    def denoise(x, _time):
        return torch.zeros_like(x)

    steered = integrate_noise_at_one(
        denoise,
        noise,
        prior,
        num_steps=6,
        beta=1.0,
        schedule="constant",
        dim_mask=torch.tensor([1.0, 1.0, 1.0, 0.0]),
    )
    assert torch.allclose(steered[..., :3], prior[..., :3], atol=1e-5)
    assert torch.allclose(steered[..., 3], noise[..., 3], atol=1e-5)


def test_alignment_rotates_and_scales_xyz_without_touching_the_gripper():
    commands = torch.tensor([[1.0, 0.0, 0.0, 0.4], [1.0, 0.0, 0.0, 0.4]])
    reference = torch.tensor([[0.0, 2.0, 0.0, -0.7], [0.0, 2.0, 0.0, -0.7]])
    aligned, info = align_commands(commands, reference, "both")
    assert not info["rejected"]
    assert torch.allclose(aligned[:, :3], reference[:, :3], atol=1e-4)
    assert torch.allclose(aligned[:, 3], commands[:, 3])
    rejected, rejected_info = align_commands(torch.zeros(3, 4), reference[:3], "rotation")
    assert rejected_info["rejected"]
    assert rejected_info["reason"] == "near_zero_displacement"
    assert torch.equal(rejected, torch.zeros(3, 4))


def test_scale_outside_the_bound_is_rejected():
    commands = torch.ones(2, 4)
    reference = commands.clone()
    reference[:, :3] *= 100
    _aligned, info = align_commands(commands, reference, "scale")
    assert info["rejected"]
    assert info["reason"] == "scale_out_of_bounds"


def test_first_step_estimate_inverts_the_noise_at_one_field():
    noise = torch.randn(2, 5, 4)
    clean = torch.randn(2, 5, 4)
    velocity = noise - clean
    assert torch.allclose(first_step_clean_action(noise, velocity), clean)


def test_residual_reconstructs_the_expert_and_splits_parallel_motion():
    base = torch.tensor([[0.2, -0.1, 0.0, 0.5], [0.2, -0.1, 0.0, 0.5]])
    expert = torch.tensor([[0.6, 0.3, 0.0, -0.25], [0.6, 0.3, 0.0, -0.25]])
    delta = residual_chunk(expert, base)
    restored, _info = apply_residual(base, delta, weight=1.0, max_correction=0.0)
    assert torch.allclose(restored, expert)
    samples = torch.stack([base, base + 0.2], dim=0)
    assert torch.allclose(average_base_prediction(samples), base + 0.1)
    assert torch.all(prediction_variance(samples) >= 0)
    parallel, perpendicular, valid = parallel_perpendicular(
        delta[:, :3],
        torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
    )
    assert bool(valid.all().item())
    assert torch.allclose(parallel[:, 0], torch.full((2,), 0.4), atol=1e-5)
    assert torch.allclose(perpendicular[:, 1], torch.full((2,), 0.4), atol=1e-5)
    still, _perp, still_valid = parallel_perpendicular(delta[:, :3], torch.zeros(2, 3))
    assert not bool(still_valid.any().item())
    assert torch.equal(still, torch.zeros_like(still))
    xyz_only, xyz_info = apply_residual(base, delta, weight=1.0, parts="xyz", max_correction=0.0)
    assert torch.allclose(xyz_only[:, :3], expert[:, :3])
    assert torch.allclose(xyz_only[:, 3], base[:, 3])
    assert xyz_info["clip_fraction"] == 0.0


def test_residual_integration_uses_the_first_velocity_once():
    calls = {"n": 0}

    def denoise(x, _time):
        calls["n"] += 1
        return torch.zeros_like(x)

    noise = torch.zeros(1, 2, 4)
    target = torch.ones(1, 2, 4)

    def build(x, velocity):
        assert calls["n"] == 1
        assert torch.allclose(first_step_clean_action(x, velocity), noise)
        return target

    out = integrate_toward_target(denoise, noise, build, num_steps=4, beta=1.0, schedule="constant")
    assert calls["n"] == 4
    assert torch.allclose(out, target, atol=1e-5)


def test_action_conditioned_embedding_and_cross_task_loss():
    module = ActionConditionedCompressor(mode="both", scene_dim=8, action_steps=2, action_dim=4, embed_dim=4)
    scene = torch.randn(6, 8)
    actions = torch.zeros(6, 2, 4)
    actions[:3, :, 0] = 1
    actions[3:, :, 0] = -1
    embedding = module(scene, actions)
    assert embedding.shape == (6, 4)
    assert torch.allclose(embedding.norm(dim=-1), torch.ones(6), atol=1e-5)
    same = direction_distance(actions[:1].expand(2, -1, -1))
    opposite_actions = torch.cat([actions[:1], actions[3:4]], dim=0)
    opposite = direction_distance(opposite_actions)
    assert float(opposite[0, 1]) > float(same[0, 1])
    loss, _distances, stats = cross_task_contrastive_loss(
        embedding.detach(),
        actions,
        tau_z=0.1,
        tau_a=0.1,
        episode_ids=["e0", "e0", "e1", "e1", "e2", "e2"],
        kind="direction_gripper",
    )
    assert torch.isfinite(loss)
    assert stats["dtw"] > 0
    scene_only = ActionConditionedCompressor(mode="scene", scene_dim=8, action_steps=2, embed_dim=4)
    assert scene_only(scene).shape == (6, 4)
    expert = torch.zeros(2, 4, 4)
    expert[:, :, 0] = 1
    delta = torch.zeros_like(expert)
    delta[:, :, 0] = 0.25
    prefix = predicted_action_prefix(expert, delta, steps=2)
    assert prefix.shape == (2, 2, 4)
    assert torch.allclose(prefix[:, :, 0], torch.full((2, 2), 0.75))


def test_fused_query_reads_the_prefix_and_the_first_step_action():
    fuse = ActionConditionedCompressor(mode="both", scene_dim=4, action_steps=2, action_dim=4, embed_dim=4)
    steerer = RetrievedActionSteerer(
        policy=object(),
        compressor=fuse,
        encoder="last_h",
        retriever=object(),
        beta=1.0,
        schedule="constant",
        action_fuse=fuse,
    )
    target = torch.zeros(1, 2, 4)
    target[0, :, 0] = 0.5

    class Model:
        calls = 0

        def denoise_step(self, **kwargs):
            self.calls += 1
            return kwargs["x_t"] - target

    model = Model()
    embedding = steerer._fused_query(torch.ones(1, 4), model, None, None, torch.zeros(1, 2, 4))
    assert model.calls == 1
    assert embedding.shape == (1, 4)
    assert torch.allclose(embedding.norm(dim=-1), torch.ones(1), atol=1e-5)


def test_live_oracle_retrieves_a_different_task_than_the_planted_query():
    bank = torch.zeros(3, 2, 4)
    bank[0, :, 0] = 1
    bank[1, :, 0] = 1.1
    bank[2, :, 1] = 5
    tasks = ["query-task", "other-task", "far-task"]

    def expert_chunk(_raw, _expert, n_steps):
        commands = np.zeros((n_steps, 4), dtype=np.float32)
        commands[:, 0] = 1
        return commands, {"complete": True, "n_steps": n_steps, "error": None}

    steerer = LiveOracleSteerer(
        policy=object(),
        env=_RawEnv(),
        bank_chunks=bank,
        task_ids=tasks,
        query_task="query-task",
        normalizer=_IdentityNormalizer(),
        beta=1.0,
        schedule="early",
        expert_chunk_fn=expert_chunk,
        distance_block=2,
    )
    prior = steerer._prior_chunk(2)
    assert steerer.retrieval_log[-1]["source_tasks"] == ["other-task"]
    assert torch.allclose(prior, bank[1])


def test_oracle_alignment_rotates_the_retrieved_chunk_onto_the_expert():
    from robot_memory.online_oracle import ActionDistanceSteerer

    bank = torch.zeros(2, 2, 4)
    bank[0, :, 0] = 1
    bank[1, :, 1] = 1.1
    tasks = ["query-task", "other-task"]

    def expert_chunk(_raw, _expert, n_steps):
        commands = np.zeros((n_steps, 4), dtype=np.float32)
        commands[:, 0] = 1
        return commands, {"complete": True, "n_steps": n_steps, "error": None}

    steerer = LiveOracleSteerer(
        policy=object(),
        env=_RawEnv(),
        bank_chunks=bank,
        task_ids=tasks,
        query_task="query-task",
        normalizer=_IdentityNormalizer(),
        beta=1.0,
        schedule="early",
        expert_chunk_fn=expert_chunk,
        distance_block=2,
        align_mode="both",
        action_mean=torch.zeros(4),
        action_std=torch.ones(4),
    )
    prior = steerer._prior_chunk(2)
    assert steerer.retrieval_log[-1]["source_tasks"] == ["other-task"]
    assert steerer.retrieval_log[-1]["align_rejected"] is False
    assert abs(steerer.retrieval_log[-1]["align_angle_deg"] - 90.0) < 1.0
    assert torch.allclose(prior[:, 0], torch.ones(2), atol=1e-4)
    assert torch.allclose(prior[:, 1], torch.zeros(2), atol=1e-4)
    assert torch.allclose(prior[:, 3], torch.zeros(2))

    distance = ActionDistanceSteerer(
        policy=object(),
        bank_chunks=bank,
        task_ids=tasks,
        query_task="query-task",
        beta=1.0,
        schedule="early",
        steer_steps=2,
        distance_block=2,
    )
    query = torch.zeros(2, 4)
    query[:, 0] = 1
    chosen = distance.retrieve_chunk(query, 2)
    assert distance.retrieval_log[-1]["source_tasks"] == ["other-task"]
    assert torch.allclose(chosen, bank[1])


def test_residual_builder_uses_the_retrieved_row():
    from robot_memory.residual_memory import make_residual_prior_builder

    deltas = torch.zeros(2, 2, 4)
    deltas[1, :, 0] = 0.4
    log = [{"indices": [1]}]
    builder = make_residual_prior_builder(deltas, log, weight=1.0, max_correction=0.0)
    target = builder(torch.zeros(2, 4), torch.zeros(1, 2, 4), torch.zeros(1, 2, 4))
    assert torch.allclose(target[:, 0], torch.full((2,), 0.4))
    assert log[-1]["residual_clip_fraction"] == 0.0


def test_mcnemar_counts_rescues_and_losses():
    counts = paired_counts([False, True, True, False], [True, False, True, False])
    assert counts["rescued"] == 1
    assert counts["lost"] == 1
    assert mcnemar_pvalue(0, 0) == 1.0
    assert mcnemar_pvalue(8, 0) < 0.01


def test_simulator_restore_matches_an_uninterrupted_copy():
    os = __import__("os")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    pytest = __import__("pytest")
    try:
        from lerobot.envs.metaworld import MetaworldEnv
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Meta-World is unavailable: {exc}")
    from robot_memory.sim_state import capture_env_state, expert_action_chunk, restore_env_state

    left = MetaworldEnv(task="stick-push-v3", obs_type="pixels_agent_pos", render_mode="rgb_array")
    right = MetaworldEnv(task="stick-push-v3", obs_type="pixels_agent_pos", render_mode="rgb_array")
    try:
        left.reset(seed=7)
        right.reset(seed=7)
        raw_left = left._env
        raw_right = right._env
        rng = np.random.default_rng(7)
        prefix = rng.uniform(-0.5, 0.5, size=(3, 4)).astype(np.float32)
        for action in prefix:
            raw_left.step(action)
            raw_right.step(action)
        token = capture_env_state(raw_left)
        expert = left.expert_policy
        commands, info = expert_action_chunk(raw_left, expert, 6)
        assert info["complete"]
        assert commands.shape == (6, 4)
        restore_env_state(raw_left, token)
        assert raw_left.curr_path_length == raw_right.curr_path_length
        assert np.allclose(raw_left.data.qpos, raw_right.data.qpos, atol=1e-8)
        follow = rng.uniform(-0.5, 0.5, size=(4, 4)).astype(np.float32)
        for action in follow:
            raw_left.step(action)
            raw_right.step(action)
        assert np.allclose(raw_left.data.qpos, raw_right.data.qpos, atol=1e-8)
        assert np.allclose(raw_left.data.qvel, raw_right.data.qvel, atol=1e-8)
        assert np.allclose(raw_left.data.mocap_pos, raw_right.data.mocap_pos, atol=1e-8)
        draw_left = float(raw_left.np_random.random())
        draw_right = float(raw_right.np_random.random())
        assert draw_left == draw_right
    finally:
        left.close()
        right.close()
