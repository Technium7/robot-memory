import math

import numpy as np
import torch

from robot_memory.action_blend import BlendedRetriever, blend_candidates
from robot_memory.flow_steering import integrate_noise_at_one, mask_weight_sum, temporal_mask_values
from robot_memory.motion_metrics import action_variation, boundary_stats, direction_stats, episode_smoothness, physical_stats
from robot_memory.retrieved_steering import retrieval_weights
from robot_memory.smoothness_protocol import duty_cycle, execution_coordinates, memory_due


def _chunks():
    time = 4
    top = torch.zeros(time, 6)
    top[:, 0] = 1.0
    top[:, 4] = 3.0
    opposite = torch.zeros(time, 6)
    opposite[:, 0] = -1.0
    opposite[:, 3] = 1.0
    opposite[:, 4] = 9.0
    aligned = top.clone()
    aligned[:, 3] = -1.0
    stationary = torch.zeros(time, 6)
    stationary[:, 4] = 7.0
    return torch.stack([top, stationary, opposite, aligned])


def _blend(chunks, scores, **kwargs):
    defaults = dict(
        mode="consensus",
        temperature=0.05,
        prefix_steps=4,
        mean=torch.zeros(4),
        std=torch.ones(4),
        gripper_mode="both",
        threshold=0.5,
    )
    defaults.update(kwargs)
    return blend_candidates(chunks, scores, **defaults)


def test_softmax_weights_sum_to_one_and_prefer_the_larger_score():
    scores = torch.tensor([0.9, 0.6, 0.3])
    weights = retrieval_weights(scores, "softmax", 0.05)
    assert torch.allclose(weights.sum(), torch.tensor(1.0), atol=1e-6)
    assert torch.all(weights > 0)
    assert float(weights[0]) > float(weights[1]) > float(weights[2])
    shifted = scores / 0.05
    manual = torch.exp(shifted - shifted.max())
    manual = manual / manual.sum()
    assert torch.allclose(weights, manual, atol=1e-6)
    # A wide gap must stay finite. Float32 may underflow the far tail to zero.
    extreme = retrieval_weights(torch.tensor([1000.0, 999.0, 998.0]), "softmax", 0.01)
    assert torch.isfinite(extreme).all()
    assert torch.allclose(extreme.sum(), torch.tensor(1.0), atol=1e-6)
    assert float(extreme[0]) > float(extreme[1]) >= float(extreme[2])


def test_uniform_and_weighted_blends_do_not_average_padding():
    chunks = _chunks()[:3]
    scores = torch.tensor([0.9, 0.8, 0.7])
    uniform = _blend(chunks, scores, mode="uniform")
    assert torch.allclose(uniform["weights"], torch.full((3,), 1.0 / 3.0))
    assert torch.allclose(uniform["prior"][:, :4], chunks[:, :, :4].mean(dim=0))
    assert torch.equal(uniform["prior"][:, 4:], chunks[0, :, 4:])
    weighted = _blend(chunks, scores, mode="softmax")
    assert math.isclose(sum(weighted["weights"].tolist()), 1.0, abs_tol=1e-6)
    mixed = (weighted["weights"][:, None, None] * chunks[:, :, :4]).sum(dim=0)
    assert torch.allclose(weighted["prior"][:, :4], mixed)
    assert torch.equal(weighted["prior"][:, 4:], chunks[0, :, 4:])


def test_consensus_drops_stationary_and_opposing_chunks():
    chunks = _chunks()[:3]
    scores = torch.tensor([0.9, 0.8, 0.2])
    result = _blend(chunks, scores)
    assert result["cosines"][0] == 1.0
    assert result["cosines"][1] is None
    assert result["stationary"][1] is True
    assert result["cosines"][2] < 0.5
    assert result["keep"] == [True, False, False]
    assert result["fallback_top1"] is True
    assert result["use_memory"] is True
    assert torch.allclose(result["weights"], torch.tensor([1.0, 0.0, 0.0]))
    assert torch.allclose(result["prior"][:, :4], chunks[0, :, :4])


def test_consensus_keeps_an_aligned_chunk_and_renormalizes():
    chunks = torch.stack([_chunks()[0], _chunks()[3]])
    scores = torch.tensor([0.2, 0.1])
    result = _blend(chunks, scores, temperature=0.05)
    assert result["keep"] == [True, True]
    assert result["fallback_top1"] is False
    base = retrieval_weights(scores, "softmax", 0.05)
    assert torch.allclose(result["weights"], base)
    assert result["variance_xyz"] is not None and result["variance_xyz"] < 1e-6


def test_stationary_reference_is_not_treated_as_compatible_with_movers():
    chunks = torch.stack([_chunks()[1], _chunks()[0], _chunks()[3]])
    result = _blend(chunks, torch.tensor([0.9, 0.8, 0.7]))
    assert result["reference_stationary"] is True
    assert result["cosines"][1] is None
    assert result["cosines"][2] is None
    assert result["keep"] == [True, False, False]
    assert result["fallback_top1"] is True


def test_intent_rejection_falls_back_to_the_unsteered_policy():
    chunks = _chunks()[:3]
    intent = torch.tensor([[0.0, 1.0, 0.0]] * 4)
    result = _blend(chunks, torch.tensor([0.9, 0.8, 0.7]), reference="intent", intent_steps=intent)
    assert result["use_memory"] is False
    assert result["prior"] is None
    assert result["rejected_fraction"] == 1.0


def test_knn_size_one_matches_top1_for_every_blend_mode():
    chunks = _chunks()[:1]
    scores = torch.tensor([0.4])
    top = _blend(chunks, scores, mode="top1")
    for mode in ("uniform", "softmax", "consensus"):
        other = _blend(chunks, scores, mode=mode)
        assert other["use_memory"] is True
        assert torch.allclose(other["prior"], top["prior"])
        assert torch.allclose(other["weights"], torch.tensor([1.0]))


def test_held_out_task_is_absent_from_the_top_k():
    embeddings = torch.tensor(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.2, 0.8],
            [0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    chunks = torch.zeros(4, 2, 4)
    chunks[:, :, 0] = torch.tensor([1.0, 2.0, 3.0, 4.0])[:, None]
    retriever = BlendedRetriever(
        embeddings,
        chunks,
        episode_ids=["q", "a", "b", "c"],
        task_ids=["query-task", "other-a", "other-b", "query-task"],
        timesteps=[0, 1, 2, 3],
        allowed_tasks={"other-a", "other-b"},
        top_k=3,
        mode="softmax",
        prefix_steps=2,
        action_mean=torch.zeros(4),
        action_std=torch.ones(4),
    )
    prior = retriever.retrieve(embeddings[0])
    tasks = retriever.last_diagnostics["source_tasks"]
    assert "query-task" not in tasks
    assert tasks[0] == "other-a"
    assert prior.shape == chunks.shape[1:]


def test_one_candidate_per_episode_skips_duplicate_windows():
    embeddings = torch.tensor([[1.0, 0.0], [0.95, 0.05], [0.2, 1.0], [0.1, 0.9]], dtype=torch.float32)
    chunks = torch.arange(4 * 2 * 4, dtype=torch.float32).reshape(4, 2, 4)
    retriever = BlendedRetriever(
        embeddings,
        chunks,
        episode_ids=["ep-a", "ep-a", "ep-b", "ep-c"],
        task_ids=["t1", "t1", "t2", "t3"],
        timesteps=[0, 5, 1, 2],
        top_k=3,
        mode="uniform",
        one_per_episode=True,
        prefix_steps=2,
        action_mean=torch.zeros(4),
        action_std=torch.ones(4),
    )
    retriever.retrieve(embeddings[0])
    assert retriever.last_diagnostics["episode_ids"] == ["ep-a", "ep-b", "ep-c"]
    assert retriever.last_diagnostics["n_distinct_episodes"] == 3
    assert retriever.last_diagnostics["mean_temporal_separation"] is None


def test_sparse_intervention_resets_with_the_replan_index():
    assert [memory_due(index, 1) for index in range(4)] == [True, True, True, True]
    assert [memory_due(index, 2) for index in range(6)] == [True, False, True, False, True, False]
    assert [memory_due(index, 3) for index in range(6)] == [True, False, False, True, False, False]
    assert math.isclose(duty_cycle(5, 20, 1), 0.25)
    assert math.isclose(duty_cycle(10, 20, 2), 0.25)
    assert math.isclose(duty_cycle(10, 20, 3), 10 / 60)


def test_replan_boundaries_use_executed_chunk_indices():
    memory = [True, False, True]
    replan, index, active, steered = execution_coordinates(45, 20, 5, memory)
    assert (int(replan[0]), int(index[0]), bool(steered[0])) == (0, 0, True)
    assert (int(replan[4]), int(index[4]), bool(steered[4])) == (0, 4, True)
    assert (int(replan[5]), int(index[5]), bool(steered[5])) == (0, 5, False)
    assert (int(replan[19]), int(index[19]), bool(steered[19])) == (0, 19, False)
    assert (int(replan[20]), int(index[20]), bool(active[20]), bool(steered[20])) == (1, 0, False, False)
    assert (int(replan[40]), int(index[40]), bool(steered[40])) == (2, 0, True)
    assert (int(replan[44]), int(index[44]), bool(steered[44])) == (2, 4, True)
    xyz = torch.zeros(45, 3)
    xyz[20, 0] = 1.0
    stats = boundary_stats(xyz.numpy(), steered, 20)
    assert stats["n_boundaries"] == 2
    assert stats["unsteered_to_unsteered_n"] == 1
    assert math.isclose(stats["unsteered_to_unsteered_mean"], 1.0)
    assert stats["unsteered_to_steered_n"] == 1


def test_smoothness_on_a_known_trajectory():
    xyz = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]).numpy()
    variation = action_variation(xyz)
    # Squared step lengths are 1, 0, 1.
    assert math.isclose(variation["j_delta"], (1.0 + 0.0 + 1.0) / 3.0)
    assert math.isclose(variation["rms_delta"], math.sqrt(variation["j_delta"]))
    # Second differences are [-1, 0, 0] and [-1, 0, 0].
    assert math.isclose(variation["j_delta2"], 1.0)
    directions = direction_stats(xyz)
    assert directions["n_valid"] == 1
    assert math.isclose(directions["fraction_stationary"], 2.0 / 3.0)
    positions = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.03, 0.0, 0.0], [0.06, 0.0, 0.0]], dtype=np.float64)
    physical = physical_stats(positions, control_dt=0.01)
    assert math.isclose(physical["path_length_m"], 0.06)
    assert math.isclose(physical["net_displacement_m"], 0.06)
    assert math.isclose(physical["path_efficiency"], 1.0)
    assert math.isclose(physical["rms_speed_m_s"], math.sqrt((1 + 4 + 9) / 3))
    assert math.isclose(physical["rms_acceleration_m_s2"], 100.0)
    assert math.isclose(physical["rms_jerk_m_s3"], 0.0, abs_tol=1e-8)
    gripper = torch.zeros(4)
    steered = torch.tensor([True, True, False, False]).numpy()
    metrics = episode_smoothness(xyz, gripper.numpy(), steered, positions, n_action_steps=2, control_dt=0.01, window=100)
    assert metrics["xyz_j_delta"] == variation["j_delta"]
    assert "window100_xyz_j_delta" not in metrics


def test_masks_handle_a_single_step_and_decay_to_zero():
    assert float(temporal_mask_values(5, 1, "cosine")[0]) == 1.0
    assert float(temporal_mask_values(5, 1, "linear").sum()) == 1.0
    cosine = temporal_mask_values(6, 4, "cosine")
    assert torch.allclose(cosine[0], torch.tensor(1.0))
    assert torch.allclose(cosine[3], torch.tensor(0.0), atol=1e-6)
    assert torch.all(cosine[4:] == 0)
    assert mask_weight_sum(6, 4, "hard") == 4
    assert mask_weight_sum(6, 4, "cosine") < 4
    noise = torch.zeros(1, 4, 1)
    prior = torch.ones(1, 4, 1)

    def denoise(x, _time):
        return torch.zeros_like(x)

    cleaned = integrate_noise_at_one(
        denoise, noise, prior, num_steps=8, beta=1.0, schedule="constant", steer_steps=3, mask_type="cosine"
    )
    assert torch.allclose(cleaned[:, 0], torch.ones(1, 1), atol=1e-5)
    assert torch.allclose(cleaned[:, 2], torch.zeros(1, 1), atol=1e-5)
    assert torch.allclose(cleaned[:, 3], torch.zeros(1, 1), atol=1e-5)


def test_executed_commands_clip_and_drop_a_terminal_autoreset():
    from robot_memory.motion_trace import executed_xyz, observed_ee_positions

    action = np.array([[2.0, -1.5, 0.2], [0.0, 0.0, 0.0]], dtype=np.float64)
    assert np.allclose(executed_xyz(action), [[1.0, -1.0, 0.2], [0.0, 0.0, 0.0]])
    before = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.02, 0.0, 0.0]], dtype=np.float64)
    after = np.array([[0.01, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.0, 0.2]], dtype=np.float64)
    time_before = np.array([0.0, 0.0125, 0.025])
    reset_after = np.array([0.0125, 0.025, 0.0])
    positions, reset = observed_ee_positions(before, after, time_before, reset_after)
    assert reset
    assert np.allclose(positions, before)
    kept, reset = observed_ee_positions(before, after, time_before, np.array([0.0125, 0.025, 0.0375]))
    assert not reset
    assert kept.shape == (4, 3)
    assert np.allclose(kept[-1], after[-1])
