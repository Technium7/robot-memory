import numpy as np
import torch

from robot_memory.retrieve_then_steer import (
    HOLDOUT_RTS,
    UPSTREAM_DEFAULTS,
    EliteDTWRetriever,
    adaptive_t0,
    dtw_consistency,
    elite_prior,
    expected_euler_steps,
    integrate_from_start_time,
    mix_start_state,
    plan_elite_action,
    retrieve_shortlist,
    retrieve_topk,
    softmax_weights,
)


def test_paired_counts_scores_the_second_log_as_the_method():
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts"))
    from eval_holdout10_representation_ablation import paired_counts

    baseline = [{"episode_id": "a", "success": False}, {"episode_id": "b", "success": True}]
    method = [{"episode_id": "a", "success": True}, {"episode_id": "b", "success": False}]
    assert paired_counts(baseline, method) == {"n_paired": 2, "rescued": 1, "lost": 1}


def test_dtw_filter_drops_the_outlier_when_enabled():
    horizon = 4
    base = np.zeros((4, horizon, 4), dtype=np.float32)
    base[0, :, 0] = np.linspace(0, 1, horizon)
    base[1, :, 0] = np.linspace(0, 1.05, horizon)
    base[2, :, 0] = np.linspace(0, 0.95, horizon)
    base[3, :, 0] = np.linspace(0, 8, horizon)
    similarities = np.array([0.9, 0.88, 0.87, 0.99], dtype=np.float32)
    off = dtw_consistency(base, similarities, {**UPSTREAM_DEFAULTS, "dtw_filter": False})
    assert off[0].shape[0] == 4
    on = dtw_consistency(base, similarities, {**UPSTREAM_DEFAULTS, "dtw_filter": True, "dtw_drop_fraction": 0.25})
    assert on[0].shape[0] == 3
    assert on[2]["removed"] == 1


def test_adaptive_t0_moves_toward_one_when_similarity_is_low():
    high = np.array([0.9995, 0.9994], dtype=np.float32)
    low = np.array([0.2, 0.1], dtype=np.float32)
    assert adaptive_t0(high) < adaptive_t0(low)
    assert 0.75 <= adaptive_t0(high) <= 1.0


def test_elite_prior_is_a_softmax_average():
    actions = np.zeros((2, 3, 4), dtype=np.float32)
    actions[0, :, 0] = 1
    actions[1, :, 0] = 3
    prior = elite_prior(actions, np.array([0.0, 0.0], dtype=np.float32), tau=0.05)
    assert np.allclose(prior[:, 0], 2.0)


def test_shortlist_applies_the_similarity_gate():
    keys = np.eye(4, dtype=np.float32)
    actions = np.arange(16, dtype=np.float32).reshape(4, 1, 4)
    kept_actions, kept_sim = retrieve_shortlist(keys[0], keys, actions, top_k=3, threshold=0.5)
    assert kept_actions.shape[0] == 1
    assert kept_sim[0] > 0.9


def test_start_time_one_keeps_the_noise():
    noise = torch.randn(1, 5, 4)
    prior = torch.ones_like(noise)
    mixed = mix_start_state(prior, noise, 1.0)
    assert torch.equal(mixed, noise)

    def denoise(state, time):
        del time
        return torch.zeros_like(state)

    out, steps = integrate_from_start_time(denoise, mixed, 1.0, num_steps=10)
    assert steps == 10
    assert torch.equal(out, noise)


def test_t0_point_six_takes_six_euler_steps():
    assert expected_euler_steps(0.6, 10) == 6
    noise = torch.zeros(1, 3, 4)
    prior = torch.ones_like(noise)

    def denoise(state, time):
        del time
        return torch.zeros_like(state)

    mixed = mix_start_state(prior, noise, 0.6)
    assert torch.allclose(mixed, 0.4 * prior)
    out, steps = integrate_from_start_time(denoise, mixed, 0.6, num_steps=10)
    assert steps == 6
    assert torch.allclose(out, mixed)


def test_retrieve_topk_has_no_similarity_gate():
    keys = np.eye(4, dtype=np.float32)
    actions = np.arange(16, dtype=np.float32).reshape(4, 1, 4)
    kept, sims, order = retrieve_topk(keys[0], keys, actions, top_k=10)
    assert kept.shape[0] == 4
    assert order[0] == 0
    assert sims[0] > sims[-1]


def test_dtw_uses_four_action_dims_not_padding():
    horizon = 4
    actions = np.zeros((4, horizon, 32), dtype=np.float32)
    actions[0, :, 0] = np.linspace(0, 1, horizon)
    actions[1, :, 0] = np.linspace(0, 1.05, horizon)
    actions[2, :, 0] = np.linspace(0, 0.95, horizon)
    actions[3, :, 0] = np.linspace(0, 8, horizon)
    actions[0, :, 16] = 80
    similarities = np.array([0.9, 0.88, 0.87, 0.99], dtype=np.float32)
    config = {**UPSTREAM_DEFAULTS, "dtw_filter": True, "dtw_drop_fraction": 0.25}
    padded = dtw_consistency(actions, similarities, config)
    sliced = dtw_consistency(actions, similarities, config, n_action=4)
    assert padded[2]["removed"] == 1
    assert sliced[2]["removed"] == 1
    assert 0 not in padded[2]["selected"]
    assert 3 not in sliced[2]["selected"]


def test_holdout_dtw_keeps_five_of_ten():
    horizon = 6
    actions = np.zeros((10, horizon, 4), dtype=np.float32)
    for index in range(9):
        actions[index, :, 0] = np.linspace(0, 1 + 0.01 * index, horizon)
    actions[9, :, 0] = np.linspace(0, 12, horizon)
    similarities = np.linspace(0.99, 0.80, 10).astype(np.float32)
    kept, kept_sim, info = dtw_consistency(
        actions,
        similarities,
        {**UPSTREAM_DEFAULTS, "dtw_filter": True, "dtw_drop_fraction": 0.5, "dtw_min_candidates": 3},
        n_action=4,
    )
    assert kept.shape[0] == 5
    assert info["after"] == 5
    assert abs(float(softmax_weights(kept_sim, 0.05).sum()) - 1.0) < 1e-6


def test_identical_candidates_make_the_same_elite():
    keys = np.ones((6, 8), dtype=np.float32)
    keys = keys / np.linalg.norm(keys, axis=1, keepdims=True)
    actions = np.zeros((6, 5, 32), dtype=np.float32)
    actions[:, :, :4] = np.linspace(0, 1, 5)[None, :, None]
    query = keys[0]
    first, info = plan_elite_action(query, keys, actions, config=HOLDOUT_RTS)
    second, _ = plan_elite_action(query, keys, actions, config=HOLDOUT_RTS)
    assert np.allclose(first, second)
    assert abs(float(info["weights"].sum()) - 1.0) < 1e-6
    assert first.shape == (5, 32)


def test_elite_dtw_retriever_returns_the_softmax_prior_and_cosine_scores():
    keys = np.eye(8, dtype=np.float32)[:6]
    actions = np.zeros((6, 5, 32), dtype=np.float32)
    for index in range(6):
        actions[index, :, 0] = float(index)
    retriever = EliteDTWRetriever(keys, actions, episode_ids=[f"e{index}" for index in range(6)])
    prior = retriever.retrieve(torch.tensor(keys[0]))
    planned, info = plan_elite_action(keys[0], keys, actions, config=HOLDOUT_RTS)
    assert torch.allclose(prior, torch.as_tensor(planned))
    assert retriever.last_diagnostics["scores"]
    assert retriever.last_diagnostics["top1_cosine"] == retriever.last_diagnostics["scores"][0]
    assert retriever.last_diagnostics["mode"] == "elite_dtw"
    assert info["dtw"]["after"] >= HOLDOUT_RTS["dtw_min_candidates"]
