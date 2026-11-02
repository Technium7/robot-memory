import pytest
import torch

from robot_memory.compressor import (
    Compressor,
    contrastive_loss,
    dtw_distances,
    euclidean_distances,
    retrieve,
)


def _slow_dtw(a: torch.Tensor, b: torch.Tensor) -> float:
    length = a.shape[0]
    table = torch.full((length + 1, length + 1), float("inf"))
    table[0, 0] = 0.0
    for i in range(length):
        for j in range(length):
            cost = torch.linalg.vector_norm(a[i] - b[j])
            table[i + 1, j + 1] = cost + min(table[i, j], table[i, j + 1], table[i + 1, j])
    return float(table[length, length] / length)


def test_dtw_matches_a_direct_implementation():
    torch.manual_seed(0)
    a, b = torch.randn(3, 8, 4), torch.randn(2, 8, 4)
    distances = dtw_distances(a, b)
    assert distances.shape == (3, 2)
    for i in range(3):
        for j in range(2):
            assert distances[i, j].item() == pytest.approx(_slow_dtw(a[i], b[j]), abs=1e-5)


def test_dtw_is_zero_on_itself_and_tolerates_a_time_shift():
    ramp = torch.linspace(0, 1, 20)[:, None]
    shifted = torch.roll(ramp, 1, dims=0)
    shifted[0] = ramp[0]
    pair_a, pair_b = ramp[None], shifted[None]
    assert dtw_distances(pair_a, pair_a).item() == 0.0
    assert dtw_distances(pair_a, pair_b) < euclidean_distances(pair_a, pair_b)


def test_loss_prefers_latents_that_match_action_neighbors():
    distances = torch.tensor(
        [[0.0, 0.1, 5.0, 5.0], [0.1, 0.0, 5.0, 5.0], [5.0, 5.0, 0.0, 0.1], [5.0, 5.0, 0.1, 0.0]]
    )
    matching = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    crossed = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    good = contrastive_loss(matching, distances, tau_a=1.0, tau_z=0.1)
    bad = contrastive_loss(crossed, distances, tau_a=1.0, tau_z=0.1)
    assert good < bad


def test_loss_stays_finite_when_distances_are_large():
    latents = torch.randn(4, 3, requires_grad=True)
    loss = contrastive_loss(latents, torch.full((4, 4), 1e4), tau_a=0.01, tau_z=0.1)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(latents.grad).all()


def test_training_reduces_the_loss():
    torch.manual_seed(0)
    hidden = torch.randn(32, 16)
    actions = hidden[:, :2].unsqueeze(1).repeat(1, 5, 1)
    distances = euclidean_distances(actions, actions)
    model = Compressor(16, latent_dim=8, hidden_dim=32)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = None
    for _ in range(100):
        loss = contrastive_loss(model(hidden), distances, tau_a=0.5, tau_z=0.1)
        first = loss.item() if first is None else first
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < first


def test_retrieve_uses_cosine_similarity():
    memory = torch.tensor([[1.0, 0.0], [0.0, 10.0]])
    assert retrieve(torch.tensor([[0.0, 0.5], [3.0, 0.0]]), memory).tolist() == [1, 0]
