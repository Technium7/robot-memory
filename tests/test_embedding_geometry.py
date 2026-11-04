import numpy as np
import torch

from robot_memory.dtw import dtw_between
from robot_memory.embedding_geometry import (
    EmaEmbeddingCenter,
    action_dtw_between,
    apply_mean_center,
    centering_recommendation,
    checkpoint_retrieval_center,
    cosine_offdiag_summary,
    cross_episode_pairs,
    mean_center_embeddings,
    overlapping_pairs,
    query_rank_correlation,
    rank_correlation,
    retrieval_from_matrices,
)
from robot_memory.train_loop import retrieval_dtw_against_bank


def test_overlap_uses_the_action_horizon_and_ignores_other_episodes():
    episodes = ["a", "a", "a", "b"]
    times = [0, 8, 16, 0]
    overlap = overlapping_pairs(episodes, times, horizon=16)
    assert overlap[0, 1] and overlap[1, 0]
    assert not overlap[0, 2]
    assert not overlap[0, 3]
    assert not overlap[2, 3]
    assert overlap.diagonal().all()
    cross = cross_episode_pairs(episodes)
    assert cross[0, 3] and not cross[0, 1]
    assert not cross.diagonal().any()


def test_batch_center_is_differentiable_and_shrinks_the_mean():
    layer = torch.nn.Linear(4, 4)
    raw = layer(torch.tensor([[1.0, 0.2, 0.0, 0.0], [1.0, -0.2, 0.0, 0.0], [1.0, 0.05, 0.0, 0.0], [0.9, 0.0, 0.1, 0.0]]))
    from robot_memory.embedding_geometry import batch_center

    centered = batch_center(raw)
    raw_mean = torch.nn.functional.normalize(raw.detach(), dim=-1).mean(dim=0).norm()
    assert centered.mean(dim=0).norm() < raw_mean
    centered.sum().backward()
    assert layer.weight.grad.abs().sum() > 0


def test_ema_center_stops_the_mean_and_follows_the_update_rule():
    center = EmaEmbeddingCenter(torch.zeros(2), momentum=0.5)
    raw = torch.tensor([[3.0, 0.0], [0.0, 4.0]], requires_grad=True)
    before = center.mean.clone()
    centered = center.center(raw)
    centered.sum().backward()
    assert torch.equal(center.mean, before)
    assert raw.grad is not None
    assert not center.mean.requires_grad
    center.mean.requires_grad_(True)
    other = raw.detach().clone().requires_grad_(True)
    again = center.center(other)
    again.sum().backward()
    assert center.mean.grad is None
    assert other.grad is not None
    center.mean.requires_grad_(False)
    center.update(raw.detach())
    assert torch.allclose(center.mean, torch.tensor([0.25, 0.25]))
    center.update(torch.tensor([[3.0, 0.0], [0.0, 4.0]]))
    assert torch.allclose(center.mean, torch.tensor([0.375, 0.375]))


def test_checkpoint_retrieval_center_prefers_the_ema_mean():
    assert checkpoint_retrieval_center({}) == (None, None)
    legacy, legacy_source = checkpoint_retrieval_center({"center_mean": [1.0, 0.0]})
    assert legacy_source == "compressor_train"
    assert torch.equal(legacy, torch.tensor([1.0, 0.0]))
    ema, ema_source = checkpoint_retrieval_center(
        {"ema_centered": True, "ema_mean": [0.0, 2.0], "center_mean": [1.0, 0.0]}
    )
    assert ema_source == "ema"
    assert torch.equal(ema, torch.tensor([0.0, 2.0]))
    try:
        checkpoint_retrieval_center({"ema_centered": True})
    except ValueError as exc:
        assert "ema_mean" in str(exc)
    else:
        raise AssertionError("an EMA checkpoint without a mean must fail")


def test_mean_centering_removes_the_shared_direction():
    raw = torch.tensor([[1.0, 0.2], [1.0, -0.2], [1.0, 0.05], [0.9, 0.0]])
    centered, mean = mean_center_embeddings(raw)
    assert mean.norm() > 0.9
    summary = cosine_offdiag_summary(centered)
    raw_summary = cosine_offdiag_summary(raw)
    assert summary["mean_direction_norm"] < raw_summary["mean_direction_norm"] * 0.5
    assert summary["mean"] < raw_summary["mean"]
    assert summary["fraction_below_0"] > 0.0
    again = apply_mean_center(torch.nn.functional.normalize(raw.float(), dim=-1), mean)
    assert torch.allclose(again, centered)


def test_spearman_tracks_negative_dtw_order():
    cosine = np.array(
        [
            [1.0, 0.9, 0.4, 0.1],
            [0.9, 1.0, 0.5, 0.2],
            [0.4, 0.5, 1.0, 0.3],
            [0.1, 0.2, 0.3, 1.0],
        ]
    )
    dtw = np.array(
        [
            [0.0, 0.1, 0.5, 0.9],
            [0.1, 0.0, 0.4, 0.8],
            [0.5, 0.4, 0.0, 0.6],
            [0.9, 0.8, 0.6, 0.0],
        ]
    )
    keep = ~np.eye(4, dtype=bool)
    ranked = rank_correlation(cosine, dtw, keep)
    assert ranked["pooled_spearman"] == 1.0
    assert ranked["per_query_mean"] == 1.0
    reversed_dtw = dtw.max() - dtw
    np.fill_diagonal(reversed_dtw, 0.0)
    opposite = rank_correlation(cosine, reversed_dtw, keep)
    assert opposite["pooled_spearman"] == -1.0


def test_cross_episode_spearman_drops_the_same_episode_pair():
    cosine = np.array(
        [
            [1.0, 0.99, 0.2, 0.1],
            [0.99, 1.0, 0.3, 0.0],
            [0.2, 0.3, 1.0, 0.8],
            [0.1, 0.0, 0.8, 1.0],
        ]
    )
    dtw = np.array(
        [
            [0.0, 0.9, 0.2, 0.3],
            [0.9, 0.0, 0.1, 0.4],
            [0.2, 0.1, 0.0, 0.15],
            [0.3, 0.4, 0.15, 0.0],
        ]
    )
    keep = cross_episode_pairs(["a", "a", "b", "b"])
    ranked = rank_correlation(cosine, dtw, keep)
    assert ranked["n_pairs"] == 4
    assert ranked["pooled_spearman"] is not None
    assert ranked["pooled_spearman"] > 0.5


def test_retrieval_matrices_match_the_bank_scorer():
    queries = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]]), dim=-1)
    bank = torch.nn.functional.normalize(torch.tensor([[1.0, 0.1], [0.1, 1.0], [-1.0, 0.2], [0.2, -1.0]]), dim=-1)
    query_actions = torch.tensor([[[0.0], [0.0]], [[1.0], [1.0]], [[0.4], [0.4]]])
    bank_actions = torch.tensor([[[0.1], [0.0]], [[1.1], [1.0]], [[3.0], [3.0]], [[0.5], [0.2]]])
    expected = retrieval_dtw_against_bank(queries, query_actions, bank, bank_actions)
    similarity = queries @ bank.transpose(0, 1)
    distances = dtw_between(query_actions, bank_actions)
    scored = retrieval_from_matrices(similarity, distances)
    assert abs(scored["mean_dtw"] - expected["mean_dtw"]) < 1e-6
    assert abs(scored["recall_at_1"] - expected["recall_at_1"]) < 1e-6
    assert abs(scored["recall_at_5"] - expected["recall_at_5"]) < 1e-6


def test_parallel_dtw_matches_the_reference_block():
    generator = torch.Generator().manual_seed(4)
    left = torch.randn(7, 5, 3, generator=generator)
    right = torch.randn(9, 5, 3, generator=generator)
    expected = dtw_between(left, right)
    scored = action_dtw_between(left, right, block=4, workers=2)
    assert torch.allclose(scored, expected)


def test_query_rank_correlation_scores_each_held_out_row():
    cosine = np.array([[0.9, 0.2, 0.1], [0.1, 0.8, 0.4]])
    dtw = np.array([[0.1, 0.4, 0.9], [0.7, 0.2, 0.5]])
    ranked = query_rank_correlation(cosine, dtw)
    assert ranked["n_queries"] == 2
    assert ranked["per_query_mean"] == 1.0
    assert ranked["pooled_spearman"] is not None
    assert ranked["pooled_spearman"] > 0.8


def test_centering_recommendation_requires_a_real_retrieval_gain():
    raw = {"mean_dtw": 0.20, "recall_at_1": 0.30}
    assert centering_recommendation(raw, {"mean_dtw": 0.20, "recall_at_1": 0.30}) == "no_retrieval_difference"
    assert centering_recommendation(raw, {"mean_dtw": 0.15, "recall_at_1": 0.34}) == "use_centering"
    assert centering_recommendation(raw, {"mean_dtw": 0.18, "recall_at_1": 0.20}) == "keep_uncentered"
    assert centering_recommendation(raw, {"mean_dtw": 0.25, "recall_at_1": 0.40}) == "keep_uncentered"
