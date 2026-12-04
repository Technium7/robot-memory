"""PCA-8 closed-loop banks do not use the EMA compressor mean."""

from __future__ import annotations

import torch

from robot_memory.continual import DynamicMemoryBank, replan_span_windows
from robot_memory.linear_projections import DEFAULT_PROJECTION_WIDTH


def test_default_encoder_is_pca8():
    assert DEFAULT_PROJECTION_WIDTH == 8


def test_continual_methods_are_ours_t01_and_rts():
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    scripts = root / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    from run_holdout10_pca8_continual import METHODS

    assert METHODS == ("ours", "t01", "rts")


def test_dynamic_bank_accepts_pca8_without_ema(tmp_path):
    signature = '{"mean":[0,0,0,0],"std":[1,1,1,1]}'
    bank = DynamicMemoryBank(
        ema_mean=None,
        normalization_signature=signature,
        embedding_dim=DEFAULT_PROJECTION_WIDTH,
        chunk_size=50,
    )
    bank.set_frontier(("handle-pull-v3",), stage=1)
    embedding = torch.nn.functional.normalize(torch.arange(8, dtype=torch.float32), dim=0)
    windows = [
        {
            "z": embedding,
            "action_chunk": torch.zeros(50, 4),
            "timestep": 0,
            "observation_time": 0,
            "replan_boundary": True,
        }
    ]
    episode = {
        "source_task": "handle-pull-v3",
        "source_episode": "expert-0",
        "success": True,
        "acquisition_stage": 0,
        "acquisition_policy": "expert",
        "normalization_signature": signature,
        "action_representation": "raw_normalized",
        "parent_memory_ids": [],
    }
    assert bank.add_windows(windows, success=True, episode=episode) == 1
    assert bank.ema_mean is None
    assert bank.embedding_dim == 8
    path = tmp_path / "bank.npz"
    bank.save(path)
    restored = DynamicMemoryBank.load(path)
    assert restored.ema_mean is None
    assert restored.embedding_dim == 8
    assert restored.as_bank()["z"].shape[-1] == 8


def test_replan_span_windows_keep_eight_dimensional_keys():
    first = torch.arange(50, dtype=torch.float32).unsqueeze(1).repeat(1, 2)
    second = torch.arange(100, 150, dtype=torch.float32).unsqueeze(1).repeat(1, 2)
    embeddings = torch.stack([torch.ones(8), 2 * torch.ones(8)])
    windows = replan_span_windows([first, second], embeddings, n_executed=35, chunk_size=50, replan=20)
    assert windows[0]["z"].shape == (8,)
    assert windows[1]["z"].shape == (8,)
    assert torch.equal(windows[1]["z"], 2 * torch.ones(8))
