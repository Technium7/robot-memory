import math

import torch
from torch import nn

from robot_memory.command_correction import CommandCorrectionNet, apply_command_correction
from robot_memory.embedding_geometry import apply_mean_center
from robot_memory.trajectory_correction import (
    TrajectoryCorrectionNet,
    apply_trajectory_correction,
    prepare_correction_embeddings,
    valid_action_length,
)


def test_zero_correction_reproduces_the_original_actions():
    actions = torch.tensor(
        [
            [0.4, -0.2, 0.1, 0.5],
            [-0.3, 0.7, -0.4, -1.0],
            [1.5, -2.0, 0.2, 0.25],
        ]
    )
    corrected, info = apply_trajectory_correction(
        actions,
        torch.zeros(3),
        torch.tensor(0.0),
        translation_limit=torch.tensor([0.25, 0.25, 0.25]),
        rotation_limit=math.pi / 2,
    )
    assert torch.equal(corrected, actions)
    assert info["fallback"] is False
    net = TrajectoryCorrectionNet(8, mode="rigid")
    z = torch.randn(2, 8)
    translation, theta, _gate = net(z, z)
    assert torch.allclose(translation, torch.zeros_like(translation))
    assert torch.allclose(theta, torch.zeros_like(theta))


def test_pure_rotation_turns_xyz_and_keeps_the_gripper():
    actions = torch.tensor([[1.0, 0.0, 0.25, 0.4], [0.0, 1.0, -0.5, -0.2]])
    corrected, info = apply_trajectory_correction(
        actions,
        torch.zeros(3),
        torch.tensor(math.pi / 2),
        translation_limit=torch.tensor([0.25, 0.25, 0.25]),
        rotation_limit=math.pi,
    )
    assert info["fallback"] is False
    assert torch.allclose(corrected[:, 0], torch.tensor([0.0, -1.0]), atol=1e-5)
    assert torch.allclose(corrected[:, 1], torch.tensor([1.0, 0.0]), atol=1e-5)
    assert torch.allclose(corrected[:, 2], actions[:, 2])
    assert torch.equal(corrected[:, 3], actions[:, 3])


def test_translation_is_applied_once_across_the_trajectory():
    length = 10
    actions = torch.zeros(length, 4)
    actions[:, 0] = 0.2
    actions[:, 3] = 1.0
    translation = torch.tensor([0.10, -0.04, 0.02])
    corrected, info = apply_trajectory_correction(
        actions,
        translation,
        torch.tensor(0.0),
        action_scale=0.01,
        translation_limit=torch.tensor([0.25, 0.25, 0.25]),
        rotation_limit=math.pi / 2,
    )
    assert info["fallback"] is False
    added = (corrected[:, :3] - actions[:, :3]).sum(dim=0) * 0.01
    assert torch.allclose(added, translation, atol=1e-5)
    per_step = corrected[:, :3] - actions[:, :3]
    assert not torch.allclose(per_step, translation / 0.01)
    assert float(per_step[:, 0].std()) > 0.0
    assert torch.equal(corrected[:, 3], actions[:, 3])


def test_padding_does_not_receive_the_translation():
    actions = torch.zeros(6, 4)
    actions[:3, 0] = torch.tensor([0.2, 0.1, -0.2])
    actions[3:] = actions[2]
    assert valid_action_length(actions) == 3
    translation = torch.tensor([0.05, 0.0, 0.0])
    corrected, info = apply_trajectory_correction(
        actions,
        translation,
        torch.tensor(0.0),
        valid_length=3,
        translation_limit=torch.tensor([0.25, 0.25, 0.25]),
        rotation_limit=1.0,
    )
    assert info["fallback"] is False
    assert torch.equal(corrected[3:], actions[3:])
    added = (corrected[:3, 0] - actions[:3, 0]).sum() * 0.01
    assert torch.allclose(added, torch.tensor(0.05), atol=1e-5)


def test_centering_is_applied_to_the_pair_once():
    query = torch.tensor([[1.0, 0.2], [0.8, 0.1]])
    memory = torch.tensor([[1.0, -0.2], [0.2, 1.0]])
    mean = torch.tensor([0.4, 0.0])
    once_q, once_m = prepare_correction_embeddings(query, memory, mean, already_centered=False)
    assert torch.allclose(once_q, apply_mean_center(query, mean))
    assert torch.allclose(once_m, apply_mean_center(memory, mean))
    twice_q, twice_m = prepare_correction_embeddings(once_q, once_m, mean, already_centered=True)
    assert torch.equal(twice_q, once_q)
    assert torch.equal(twice_m, once_m)
    again_q, _again_m = prepare_correction_embeddings(once_q, once_m, mean, already_centered=False)
    assert not torch.allclose(again_q, once_q)


def test_only_the_correction_head_is_optimized():
    compressor = nn.Linear(4, 4)
    head = TrajectoryCorrectionNet(4, mode="rigid")
    center = torch.nn.Parameter(torch.zeros(4))
    before_compressor = {name: value.detach().clone() for name, value in compressor.named_parameters()}
    before_center = center.detach().clone()
    for parameter in compressor.parameters():
        parameter.requires_grad_(False)
    center.requires_grad_(False)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-2)
    query = torch.randn(8, 4)
    memory = torch.randn(8, 4)
    translation, theta, _gate = head(query, memory)
    loss = translation.square().mean() + theta.square().mean() + 0.1
    # A nonzero target so the zero-initialized head actually moves.
    loss = (translation - 0.01).square().mean() + (theta - 0.01).square().mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    for name, value in compressor.named_parameters():
        assert torch.equal(before_compressor[name], value.detach())
    assert torch.equal(before_center, center.detach())
    assert any(value.grad is not None and float(value.grad.abs().sum()) > 0 for value in head.parameters())


def test_excessive_correction_falls_back_to_the_original_chunk():
    actions = torch.tensor([[0.2, 0.0, 0.0, 1.0], [0.2, 0.0, 0.0, 1.0]])
    limit = torch.tensor([0.05, 0.05, 0.05])
    corrected, info = apply_trajectory_correction(
        actions,
        torch.tensor([0.05, 0.0, 0.0]),
        torch.tensor(0.0),
        translation_limit=limit,
        rotation_limit=0.2,
    )
    assert info["fallback"] is True
    assert info["saturated"] is True
    assert torch.equal(corrected, actions)


def test_legacy_per_step_correction_is_unchanged():
    actions = torch.tensor([[0.2, -0.1, 0.3, 0.7]])
    corrected = apply_command_correction(
        actions,
        torch.tensor([0.1, 0.0, -0.2]),
        torch.tensor(0.0),
        torch.tensor(1.0),
    )
    assert torch.allclose(corrected[0, :3], torch.tensor([0.3, -0.1, 0.1]))
    assert torch.equal(corrected[:, 3], actions[:, 3])
    net = CommandCorrectionNet(4, with_scale=False)
    translation, theta, scale = net(torch.zeros(1, 4), torch.zeros(1, 4))
    assert torch.allclose(translation, torch.zeros_like(translation))
    assert torch.allclose(scale, torch.ones_like(scale))
    assert float(theta.abs()) < 1e-5
