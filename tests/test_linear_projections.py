import numpy as np
import torch

from robot_memory.linear_projections import (
    DEFAULT_PROJECTION_WIDTH,
    apply_pca,
    apply_random,
    fit_pca,
    last_h_rows,
    random_projection_matrix,
    slice_pca,
)


def test_default_projection_width_is_pca8():
    assert DEFAULT_PROJECTION_WIDTH == 8
from robot_memory.retrieved_steering import RetrievedActionSteerer


def test_pca_is_centered_unwhitened_and_l2_normalized():
    rng = np.random.default_rng(0)
    hidden = rng.normal(size=(200, 16)).astype(np.float32) + np.array([3.0] + [0.0] * 15, dtype=np.float32)
    projection = fit_pca([hidden], n_components=4, random_state=0)
    assert projection["whiten"] is False
    assert projection["n_train_rows"] == 200
    encoded = apply_pca(hidden, projection).numpy()
    assert encoded.shape == (200, 4)
    assert np.allclose(np.linalg.norm(encoded, axis=1), 1.0, atol=1e-5)
    reconstructed = (hidden - projection["mean"]) @ projection["components"].T
    reconstructed /= np.linalg.norm(reconstructed, axis=1, keepdims=True)
    assert np.allclose(encoded, reconstructed, atol=1e-5)
    assert projection["total_explained_variance_ratio"] <= 1.0 + 1e-6


def test_slice_pca_width_two_keeps_the_leading_components():
    hidden = np.random.default_rng(0).normal(size=(80, 12)).astype(np.float32)
    full = fit_pca([hidden], n_components=6)
    sliced = slice_pca(full, 2)
    assert sliced["n_components"] == 2
    assert sliced["components"].shape == (2, 12)
    assert np.allclose(sliced["components"], full["components"][:2])


def test_slice_pca_keeps_the_leading_components():
    hidden = np.random.default_rng(0).normal(size=(80, 12)).astype(np.float32)
    full = fit_pca([hidden], n_components=6)
    sliced = slice_pca(full, 3)
    assert sliced["n_components"] == 3
    assert sliced["components"].shape == (3, 12)
    assert np.allclose(sliced["components"], full["components"][:3])
    assert sliced["total_explained_variance_ratio"] <= full["total_explained_variance_ratio"] + 1e-6


def test_pca_two_pass_matches_stacked_fit():
    a = np.random.default_rng(1).normal(size=(40, 8)).astype(np.float32)
    b = np.random.default_rng(2).normal(size=(25, 8)).astype(np.float32)
    stacked = fit_pca([np.concatenate([a, b], axis=0)], n_components=3)
    streamed = fit_pca(lambda: [a, b], n_components=3)
    assert np.allclose(stacked["mean"], streamed["mean"], atol=1e-6)
    assert np.allclose(stacked["components"], streamed["components"], atol=1e-5)


def test_random_projection_is_seeded_and_shared():
    first = random_projection_matrix(0, hidden_dim=32, n_components=8)
    second = random_projection_matrix(0, hidden_dim=32, n_components=8)
    other = random_projection_matrix(1, hidden_dim=32, n_components=8)
    assert first.shape == (32, 8)
    assert np.allclose(first, second)
    assert not np.allclose(first, other)
    hidden = torch.randn(5, 32)
    encoded = apply_random(hidden, first)
    assert encoded.shape == (5, 8)
    assert torch.allclose(encoded.norm(dim=-1), torch.ones(5), atol=1e-5)


def test_last_h_rows_drop_the_layer_axis():
    stacked = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    assert torch.equal(last_h_rows(stacked), stacked[:, -1, :])


class _Policy:
    def __init__(self):
        self.model = type("M", (), {"_rtc_enabled": lambda self: False})()

    def parameters(self):
        yield torch.nn.Parameter(torch.zeros(1))

    def reset(self):
        return None


def test_projected_h_rejects_a_compressor_and_requires_a_transform():
    retriever = type("R", (), {"retrieve": lambda self, embedding: torch.zeros(1, 4)})()
    try:
        RetrievedActionSteerer(_Policy(), None, "projected_h", retriever, beta=1.0, schedule="early")
        raise AssertionError("expected missing transform")
    except ValueError as exc:
        assert "key_transform" in str(exc)
    try:
        RetrievedActionSteerer(
            _Policy(),
            torch.nn.Linear(4, 4),
            "projected_h",
            retriever,
            beta=1.0,
            schedule="early",
            key_transform=lambda hidden: hidden,
        )
        raise AssertionError("expected compressor rejection")
    except ValueError as exc:
        assert "no compressor" in str(exc)
