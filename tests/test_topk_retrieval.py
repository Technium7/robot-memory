import math

import torch

from robot_memory.retrieved_steering import (
    CosineRetriever,
    action_disagreement,
    aggregate_chunks,
    retrieval_result_suffix,
    retrieval_weights,
)
from robot_memory.topk_report import write_topk_report


def _bank():
    embeddings = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.0, 1.0, 0.0],
            [0.2, 0.2, 0.9],
            [-1.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    chunks = torch.arange(5 * 2 * 3, dtype=torch.float32).reshape(5, 2, 3)
    episodes = ["ep-a", "ep-a", "ep-b", "ep-c", "ep-d"]
    return embeddings, chunks, episodes


def _expected_scores(embeddings: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    bank = torch.nn.functional.normalize(embeddings.float(), dim=-1)
    return torch.nn.functional.normalize(query.float().reshape(1, -1), dim=-1) @ bank.transpose(0, 1)


def test_result_names_match_the_comparison_grid():
    assert retrieval_result_suffix(1, "top1", 0.05) == "k1_top1"
    assert retrieval_result_suffix(5, "uniform", 0.05) == "k5_uniform"
    assert retrieval_result_suffix(5, "softmax", 0.02) == "k5_softmax_t0p02"
    assert retrieval_result_suffix(5, "softmax", 0.05) == "k5_softmax_t0p05"
    assert retrieval_result_suffix(5, "softmax", 0.10) == "k5_softmax_t0p10"


def test_top1_returns_the_argmax_chunk_unchanged():
    embeddings, chunks, episodes = _bank()
    query = embeddings[0]
    default = CosineRetriever(embeddings, chunks)
    explicit = CosineRetriever(embeddings, chunks, episode_ids=episodes, top_k=1, mode="top1", temperature=0.05)
    scores = _expected_scores(embeddings, query).reshape(-1)
    index = int(scores.argmax().item())
    assert index == 0
    assert torch.equal(default.retrieve(query), chunks[index])
    assert torch.equal(explicit.retrieve(query), chunks[index])
    assert explicit.last_diagnostics["indices"] == [0]
    assert explicit.last_diagnostics["episode_ids"] == ["ep-a"]
    assert explicit.last_diagnostics["weights"] == [1.0]
    assert explicit.last_diagnostics["disagreement"] == 0.0
    assert math.isclose(explicit.last_diagnostics["scores"][0], 1.0, abs_tol=1e-6)


def test_centering_retrieves_with_the_bank_mean_removed():
    embeddings = torch.tensor([[1.0, 0.05], [1.0, -0.05], [0.2, 1.0]])
    chunks = torch.tensor([[[0.0]], [[1.0]], [[2.0]]])
    query = torch.tensor([1.2, 0.8])
    plain = CosineRetriever(embeddings, chunks)
    centered = CosineRetriever(embeddings, chunks, center=True)
    assert int(plain.retrieve(query)[0, 0].item()) == 0
    assert int(centered.retrieve(query)[0, 0].item()) == 2
    from robot_memory.embedding_geometry import apply_mean_center

    query_centered = apply_mean_center(query.reshape(1, -1), centered.center_mean)[0]
    scores = query_centered @ centered.embeddings.transpose(0, 1)
    assert int(scores.argmax().item()) == centered.last_diagnostics["indices"][0]


def test_top1_tie_keeps_the_first_maximum():
    embeddings = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    chunks = torch.tensor([[[1.0]], [[2.0]], [[3.0]]])
    retriever = CosineRetriever(embeddings, chunks, mode="top1", top_k=1)
    retrieved = retriever.retrieve(torch.tensor([3.0, 0.0]))
    assert torch.equal(retrieved, chunks[0])
    assert retriever.last_diagnostics["indices"] == [0]


def test_topk_indices_and_uniform_average():
    embeddings, chunks, episodes = _bank()
    retriever = CosineRetriever(
        embeddings, chunks, episode_ids=episodes, top_k=3, mode="uniform", temperature=0.05
    )
    prior = retriever.retrieve(embeddings[0])
    scores = _expected_scores(embeddings, embeddings[0]).reshape(-1)
    expected_index = torch.topk(scores, k=3).indices.tolist()
    assert expected_index == [0, 1, 3]
    assert retriever.last_diagnostics["indices"] == expected_index
    assert retriever.last_diagnostics["episode_ids"] == ["ep-a", "ep-a", "ep-c"]
    assert retriever.last_diagnostics["n_distinct_episodes"] == 2
    expected = chunks[expected_index].mean(dim=0)
    assert prior.shape == chunks.shape[1:]
    assert torch.allclose(prior, expected)
    assert all(math.isclose(weight, 1.0 / 3.0, abs_tol=1e-6) for weight in retriever.last_diagnostics["weights"])


def test_softmax_weights_match_the_definition_and_keep_the_chunk_shape():
    scores = torch.tensor([0.9, 0.8, 0.7])
    temperature = 0.05
    weights = retrieval_weights(scores, "softmax", temperature)
    shifted = [value / temperature for value in scores.tolist()]
    peak = max(shifted)
    manual = torch.tensor([math.exp(value - peak) for value in shifted])
    manual = manual / manual.sum()
    assert torch.allclose(weights, manual, atol=1e-6)
    chunks = torch.tensor(
        [
            [[1.0, 2.0], [3.0, 4.0]],
            [[0.0, 1.0], [1.0, 0.0]],
            [[4.0, 4.0], [4.0, 4.0]],
        ]
    )
    prior = aggregate_chunks(chunks, weights)
    expected = (weights[:, None, None] * chunks).sum(dim=0)
    assert prior.shape == (2, 2)
    assert torch.allclose(prior, expected)
    disagreement = action_disagreement(chunks, weights, prior)
    residual = (chunks - prior).square().sum(dim=(1, 2))
    assert torch.allclose(disagreement, (weights * residual).sum())


def test_lower_temperature_concentrates_weight_on_the_nearest_chunk():
    scores = torch.tensor([1.0, 0.0])
    cold = retrieval_weights(scores, "softmax", 0.02)
    warm = retrieval_weights(scores, "softmax", 0.10)
    assert cold[0] > warm[0] > 0.5
    chunks = torch.zeros(2, 1, 1)
    chunks[0, 0, 0] = 10.0
    cold_prior = aggregate_chunks(chunks, cold)
    warm_prior = aggregate_chunks(chunks, warm)
    assert cold_prior.item() > warm_prior.item()
    assert torch.allclose(aggregate_chunks(chunks[:1], retrieval_weights(scores[:1], "softmax", 0.05)), chunks[0])


def test_disagreement_is_the_weighted_squared_frobenius_distance():
    chunks = torch.tensor([[[0.0, 0.0], [0.0, 0.0]], [[2.0, 0.0], [0.0, 0.0]]])
    weights = torch.tensor([0.5, 0.5])
    prior = aggregate_chunks(chunks, weights)
    assert torch.equal(prior, torch.tensor([[1.0, 0.0], [0.0, 0.0]]))
    assert torch.allclose(action_disagreement(chunks, weights), torch.tensor(1.0))


def test_topk_larger_than_the_bank_uses_every_entry():
    embeddings, chunks, _episodes = _bank()
    retriever = CosineRetriever(embeddings, chunks, top_k=10, mode="uniform")
    prior = retriever.retrieve(embeddings[3])
    assert prior.shape == (2, 3)
    assert retriever.last_diagnostics["top_k"] == 5
    assert len(retriever.last_diagnostics["indices"]) == 5


def test_invalid_retrieval_settings_raise():
    embeddings, chunks, _episodes = _bank()
    try:
        CosineRetriever(embeddings, chunks, top_k=5, mode="top1")
    except ValueError:
        pass
    else:
        raise AssertionError("top1 with k=5 should fail")
    try:
        retrieval_weights(torch.tensor([0.2, 0.1]), "softmax", 0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("non-positive temperature should fail")
    try:
        CosineRetriever(embeddings, chunks, episode_ids=["only-one"], mode="uniform", top_k=2)
    except ValueError:
        pass
    else:
        raise AssertionError("mismatched episode ids should fail")


def test_report_leaves_unrun_conditions_blank(tmp_path):
    import json

    result = tmp_path / "topk"
    result.mkdir()
    payload = {
        "method": "last_h",
        "memory_episodes": 50,
        "retrieval_mode": "top1",
        "retrieval_k": 1,
        "retrieval_temperature": None,
        "schedule": "square",
        "beta": 1.0,
        "n_success": 4,
        "n_episodes": 5,
        "success_rate": 0.8,
        "wilson_low": 0.376,
        "wilson_high": 0.964,
        "mean_action_disagreement": 0.0,
        "mean_distinct_source_episodes": 1.0,
        "mean_top_score": 0.9,
        "checkpoint_sha256": "abc",
        "bank_path": "banks/last_h/m50.npz",
        "episodes": [
            {"episode_id": "pw-1", "seed": 1, "success": False, "n_steps": 500, "retrieval": {"mean_disagreement": 0.0, "mean_distinct_source_episodes": 1}},
            {"episode_id": "pw-2", "seed": 2, "success": True, "n_steps": 80, "retrieval": {"mean_disagreement": 0.0, "mean_distinct_source_episodes": 1}},
        ],
    }
    (result / "last_h_m50_k1_top1.json").write_text(json.dumps(payload))
    other = dict(payload)
    other.update(
        {
            "retrieval_mode": "softmax",
            "retrieval_k": 5,
            "retrieval_temperature": 0.05,
            "n_success": 5,
            "success_rate": 1.0,
            "mean_action_disagreement": 0.25,
            "mean_distinct_source_episodes": 3.0,
            "episodes": [
                {"episode_id": "pw-1", "seed": 1, "success": True, "n_steps": 90, "retrieval": {"mean_disagreement": 0.4, "mean_distinct_source_episodes": 4}},
                {"episode_id": "pw-2", "seed": 2, "success": True, "n_steps": 70, "retrieval": {"mean_disagreement": 0.1, "mean_distinct_source_episodes": 2}},
            ],
        }
    )
    (result / "last_h_m50_k5_softmax_t0p05.json").write_text(json.dumps(other))
    path = write_topk_report(result, tmp_path / "topk_steering.md", bank_root=tmp_path / "missing-banks")
    text = path.read_text()
    assert "4/5 = 0.800" in text
    assert "5/5 = 1.000" in text
    assert "pw-1" in text
    assert "not run" in text
    assert "The closed-loop evaluation has not been run" not in text
    csv_text = (tmp_path / "topk_steering.csv").read_text()
    assert "not_run" in csv_text
    assert "last_kv" in csv_text
