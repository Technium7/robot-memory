"""Executable-command clipping, separate from the mocap workspace limit."""

import numpy as np
import torch

from robot_memory.action_clip import (
    assert_matching_representations,
    clip_environment_commands,
    clipped_normalized_actions,
    executable_commands,
)


def test_clip_keeps_the_callers_array_and_the_padding():
    raw = np.array([[1.5, -4.0, 0.2, 2.0, 7.0]], dtype=np.float32)
    original = raw.copy()
    clipped = clip_environment_commands(raw)
    assert np.array_equal(raw, original)
    assert np.allclose(clipped, np.array([[1.0, -1.0, 0.2, 1.0, 7.0]], dtype=np.float32))
    assert np.array_equal(clip_environment_commands(np.array([1.5, 4.0, -0.2, -3.0])), np.array([1.0, 1.0, -0.2, -1.0], dtype=np.float32))


def test_normalized_clip_uses_environment_units_and_the_original_statistics():
    mean = torch.tensor([0.0, 0.0, 0.0, 0.0])
    std = torch.tensor([2.0, 2.0, 2.0, 1.0])
    normalized = torch.tensor([[0.75, -2.0, 0.1, 3.0, 9.0]])
    clipped = clipped_normalized_actions(normalized, mean, std)
    # 0.75 * 2 = 1.5 clips to 1 and renormalizes to 0.5. -2 * 2 = -4 clips to -1.
    assert torch.allclose(clipped[0, :4], torch.tensor([0.5, -0.5, 0.1, 1.0]))
    assert float(clipped[0, 4]) == 9.0
    inside = torch.tensor([[0.2, -0.2, 0.0, 0.4]])
    restored = clipped_normalized_actions(inside, mean, std)
    assert torch.allclose(restored, inside)
    commands = executable_commands(normalized, mean, std)
    assert torch.allclose(commands[0], torch.tensor([1.0, -1.0, 0.2, 1.0]))


def test_oracle_representations_must_match():
    assert_matching_representations("clipped", "clipped")
    try:
        assert_matching_representations("clipped", "raw")
    except ValueError as exc:
        assert "clipped" in str(exc)
    else:
        raise AssertionError("mixed oracle representations were accepted")
