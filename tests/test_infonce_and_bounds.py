import math

import torch

from robot_memory.contrastive import action_contrastive_loss, single_positive_infonce_loss
from robot_memory.flow_steering import nearest_action_index
from robot_memory.memory_bank import raw_hidden_bank


def test_cross_episode_loss_drops_same_episode_pairs():
    actions = torch.tensor(
        [
            [[0.0], [0.0]],
            [[0.2], [0.0]],
            [[3.0], [0.0]],
        ]
    )
    embeddings = torch.nn.functional.normalize(
        torch.tensor([[1.0, 0.0], [0.2, 1.0], [0.0, 1.0]]),
        dim=-1,
    )
    loss, distances = action_contrastive_loss(
        embeddings,
        actions,
        tau_z=0.2,
        tau_a=0.5,
        episode_ids=["a", "a", "b"],
    )
    blocked = torch.tensor([[1, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=torch.bool)
    target_logits = (-distances / 0.5).masked_fill(blocked, float("-inf"))
    finite = torch.isfinite(target_logits)
    safe = target_logits.masked_fill(~finite, 0.0)
    targets = torch.softmax(safe, dim=-1) * finite
    targets = targets / targets.sum(dim=-1, keepdim=True)
    logits = (embeddings @ embeddings.T / 0.2).masked_fill(blocked, float("-inf"))
    log_probs = torch.log_softmax(logits, dim=-1).masked_fill(blocked, 0.0)
    manual = -(targets * log_probs).sum(dim=-1).mean()
    assert torch.allclose(loss, manual)
    assert targets[0, 1] == 0
    assert torch.allclose(targets[0, 2], torch.tensor(1.0))
    try:
        action_contrastive_loss(
            embeddings, actions, tau_z=0.2, tau_a=0.5, episode_ids=["a", "a", "a"]
        )
    except ValueError as exc:
        assert "cross-episode" in str(exc)
    else:
        raise AssertionError("a single-episode batch should not train")


def test_single_positive_is_the_nearest_action_and_matches_infonce():
    actions = torch.tensor(
        [
            [[0.0, 0.0], [0.0, 0.0]],
            [[0.1, 0.0], [0.0, 0.0]],
            [[4.0, 0.0], [0.0, 0.0]],
        ]
    )
    embeddings = torch.nn.functional.normalize(
        torch.tensor([[1.0, 0.0, 0.0], [0.8, 0.2, 0.0], [0.0, 0.0, 1.0]]),
        dim=-1,
    )
    loss, distances = single_positive_infonce_loss(embeddings, actions, tau_z=0.2)
    positive = distances.masked_fill(torch.eye(3, dtype=torch.bool), float("inf")).argmin(dim=-1)
    assert positive.tolist() == [1, 0, 0]
    logits = embeddings @ embeddings.T / 0.2
    logits = logits.masked_fill(torch.eye(3, dtype=torch.bool), float("-inf"))
    manual = -torch.log_softmax(logits, dim=-1)[torch.arange(3), positive].mean()
    assert torch.allclose(loss, manual)
    mixture, _ = action_contrastive_loss(embeddings, actions, tau_z=0.2, tau_a=1.0, distances=distances)
    assert not torch.allclose(loss, mixture)


def test_identical_actions_give_every_off_diagonal_the_same_infonce_mass():
    actions = torch.zeros(4, 3, 2)
    embeddings = torch.nn.functional.normalize(torch.ones(4, 8), dim=-1)
    loss, _ = single_positive_infonce_loss(embeddings, actions, tau_z=0.1)
    assert torch.allclose(loss, torch.tensor(math.log(3.0)), atol=1e-5)


def test_nearest_action_index_breaks_ties_toward_the_first_row():
    bank = torch.tensor(
        [
            [[0.0, 1.0]],
            [[0.0, 1.0]],
            [[5.0, 0.0]],
        ]
    )
    index, distance = nearest_action_index(bank, torch.tensor([[0.0, 1.0]]))
    assert index == 0
    assert torch.allclose(distance[:2], torch.zeros(2))
    assert distance[2] > 0


def test_raw_hidden_bank_keeps_the_reference_actions_and_normalizes():
    reference = {
        "episode_id": ["ep-a", "ep-a"],
        "timestep": torch.tensor([0, 4]),
        "action_chunk": torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]]),
    }
    episodes = {
        "ep-a": {
            "timesteps": [0, 4],
            "features": torch.tensor([[[3.0, 0.0]], [[0.0, 4.0]]]),
        }
    }
    bank = raw_hidden_bank(reference, episodes)
    assert bank["episode_id"] == ["ep-a", "ep-a"]
    assert torch.equal(bank["action_chunk"], reference["action_chunk"])
    assert bank["z"].shape == (2, 2)
    assert torch.allclose(bank["z"].norm(dim=-1), torch.ones(2))
    assert torch.allclose(bank["z"][0], torch.tensor([1.0, 0.0]))
