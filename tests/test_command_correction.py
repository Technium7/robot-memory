import math

import torch

from robot_memory.command_correction import (
    CommandCorrectionNet,
    apply_command_correction,
    best_command_correction,
)


def test_command_correction_starts_at_identity():
    net = CommandCorrectionNet(8, with_scale=True)
    rigid = CommandCorrectionNet(8, with_scale=False)
    z = torch.randn(3, 8)
    correction, theta, scale = net(z, z)
    assert torch.allclose(correction, torch.zeros_like(correction))
    assert torch.allclose(theta, torch.zeros_like(theta), atol=1e-5)
    assert torch.allclose(scale, torch.ones_like(scale), atol=1e-5)
    _, _, rigid_scale = rigid(z, z)
    assert torch.allclose(rigid_scale, torch.ones_like(rigid_scale))


def test_best_correction_inverts_a_known_transform():
    time = 6
    query = torch.zeros(1, time, 4)
    query[0, :, 0] = torch.linspace(-0.8, 0.8, time)
    query[0, :, 1] = 0.25
    query[0, :, 2] = -0.15
    query[0, :, 3] = 1.0
    correction = torch.tensor([0.2, -0.1, 0.05])
    memory = apply_command_correction(query, correction, torch.tensor(math.pi / 2), torch.tensor(2.0))
    found_c, found_theta, found_scale = best_command_correction(torch.cat([query, memory], dim=0), with_scale=True)
    recovered = apply_command_correction(memory, found_c[0, 1], found_theta[0, 1], found_scale[0, 1])
    assert torch.allclose(recovered[..., :3], query[..., :3], atol=1e-4)
    assert torch.allclose(recovered[..., 3], memory[..., 3])
    rigid_memory = apply_command_correction(query, correction, torch.tensor(math.pi / 2), torch.tensor(1.0))
    found_c, found_theta, found_scale = best_command_correction(
        torch.cat([query, rigid_memory], dim=0),
        with_scale=False,
    )
    assert torch.allclose(found_scale, torch.ones_like(found_scale))
    recovered = apply_command_correction(rigid_memory, found_c[0, 1], found_theta[0, 1], found_scale[0, 1])
    assert torch.allclose(recovered[..., :3], query[..., :3], atol=1e-4)
