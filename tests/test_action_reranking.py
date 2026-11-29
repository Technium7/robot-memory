import torch

from robot_memory.action_reranking import action_rerank_distances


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
