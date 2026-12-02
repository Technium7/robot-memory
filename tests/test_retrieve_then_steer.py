import numpy as np
import torch

from robot_memory.retrieve_then_steer import (
    UPSTREAM_DEFAULTS,
    adaptive_t0,
    dtw_consistency,
    elite_prior,
    integrate_from_start_time,
    mix_start_state,
    retrieve_shortlist,
)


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
