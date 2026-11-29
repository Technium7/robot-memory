import torch

from robot_memory.action_reranking import action_rerank_distances, fit_planar_rotation
from robot_memory.action_invariant import apply_padded_prior


def test_hybrid_preserves_direction_while_cmass_matches_rotation():
    query = torch.tensor([[1., 0., 0., 0.], [1., 1., 0., 0.], [0., 1., 0., 1.]])
    rotated = query.clone()
    rotated[:, 0] = -query[:, 1]
    rotated[:, 1] = query[:, 0]
    candidates = torch.stack([rotated, query])
    mixed, raw, cmass = action_rerank_distances(query, candidates, cmass_weight=0.5)
    assert raw[0] > raw[1]
    assert cmass[0] < 1e-5 and cmass[1] < 1e-5
    assert mixed.argmin().item() == 1
    assert torch.allclose(mixed, 0.5 * (raw + cmass))


def test_gripper_and_weight_endpoints():
    query = torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.]])
    different = query.clone()
    different[:, 3] = 1
    candidates = torch.stack([query, different])
    raw_only, raw, cmass = action_rerank_distances(query, candidates, cmass_weight=0, raw_scale=2)
    cmass_only, _, _ = action_rerank_distances(query, candidates, cmass_weight=1, cmass_scale=3)
    assert raw[1] > raw[0] and cmass[1] > cmass[0]
    assert torch.allclose(raw_only, raw / 2)
    assert torch.allclose(cmass_only, cmass / 3)


def test_fitted_yaw_rotates_raw_commands_and_preserves_other_channels():
    memory = torch.tensor([[1., 0., 0.2, 0.7], [0.5, 0., -0.1, -0.4]])
    query = torch.tensor([[0., 1., 0.2, 0.7], [0., 0.5, -0.1, -0.4]])
    mean = torch.tensor([0.2, -0.4, 0.1, 0.3])
    std = torch.tensor([2., 0.5, 3., 2.])
    padded = torch.cat(((memory - mean) / std, torch.full((2, 2), 9.)), dim=-1)
    theta = fit_planar_rotation(query, memory)
    corrected = apply_padded_prior(padded, theta.new_ones(()), theta, mean, std)
    assert torch.allclose(corrected[:, :4] * std + mean, query, atol=1e-6)
    assert torch.equal(corrected[:, 4:], padded[:, 4:])


def test_fitted_yaw_is_identity_when_xy_alignment_is_undefined():
    assert fit_planar_rotation(torch.zeros(3, 4), torch.zeros(3, 4)).item() == 0.0


def test_reranker_steers_with_rotated_selected_memory(monkeypatch):
    from types import SimpleNamespace
    import robot_memory.kv_cache as cache
    from robot_memory.retrieved_steering import CosineRetriever, RetrievedActionSteerer

    monkeypatch.setattr(cache, "pooled_prefix_output", lambda *args: (None, None, torch.tensor([[1., 0.]])))
    query = torch.tensor([[[0., 1., 0., 0.], [0., 0.5, 0., 0.]]])

    class Model:
        config = SimpleNamespace(chunk_size=2, max_action_dim=4, num_steps=1)

        def denoise_step(self, **kwargs):
            return -query

    memory = torch.tensor([[[1., 0., 0., 0.], [0.5, 0., 0., 0.]]])
    retriever = CosineRetriever(torch.tensor([[1., 0.]]), memory, mode="uniform")
    steerer = RetrievedActionSteerer(
        SimpleNamespace(model=Model()), None, "full_h", retriever, beta=1, schedule="constant",
        action_mean=torch.zeros(4), action_std=torch.ones(4),
        rerank={"horizon": 2, "cmass_weight": 1., "raw_scale": 1., "cmass_scale": 1.,
                "cmass_keep_scale": False},
    )
    result = steerer._sample_actions(None, None, None, None, torch.zeros(1, 1), noise=torch.zeros_like(query))
    assert torch.allclose(result, query, atol=1e-6)
    assert steerer.retrieval_log[0]["rerank"]["steering_yaw_radians"] > 1.5
