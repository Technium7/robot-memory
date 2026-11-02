import pytest
import torch
from types import SimpleNamespace

from torch import nn

from robot_memory.hidden_states import HiddenStateRecorder, pool_prefix


class _Vlm(nn.Module):
    def forward(self, attention_mask=None, inputs_embeds=None):
        return list(inputs_embeds), None


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.action_out_proj = nn.Linear(8, 4)
        self.vlm_with_expert = _Vlm()


def test_pool_prefix_ignores_padded_tokens():
    prefix = torch.tensor([[[1.0, 1.0], [3.0, 3.0], [100.0, 100.0]]])
    mask = torch.tensor([[[True, True, False], [True, True, False], [False, False, False]]])
    assert torch.equal(pool_prefix(prefix, mask), torch.tensor([[2.0, 2.0]]))


def test_prefix_is_recorded_only_for_the_prefix_call():
    model = _Model()
    prefix = torch.ones(1, 3, 6)
    mask = torch.ones(1, 3, 3, dtype=torch.bool)
    # SmolVLA calls forward() directly, so the test must too.
    with HiddenStateRecorder(model) as recorder:
        model.vlm_with_expert.forward(attention_mask=mask, inputs_embeds=[prefix, None])
        model.vlm_with_expert.forward(attention_mask=mask, inputs_embeds=[None, torch.ones(1, 5, 8)])
    assert len(recorder.prefix) == 1
    assert recorder.prefix[0].shape == (1, 6)
    recorder.clear()
    assert recorder.prefix == []
    model.vlm_with_expert.forward(attention_mask=mask, inputs_embeds=[prefix, None])
    assert recorder.prefix == []


def test_last_kv_comes_from_the_final_layer_of_the_prefix_cache():
    keys = torch.tensor([[[[1.0], [3.0], [100.0]]]])
    cache = SimpleNamespace(layers=[SimpleNamespace(keys=keys * 9, values=keys * 9), SimpleNamespace(keys=keys, values=keys)])
    model = _Model()
    model.vlm_with_expert.forward = lambda attention_mask=None, inputs_embeds=None: (list(inputs_embeds), cache)
    mask = torch.tensor([[[True, True, False], [True, True, False], [False, False, False]]])
    with HiddenStateRecorder(model) as recorder:
        model.vlm_with_expert.forward(attention_mask=mask, inputs_embeds=[torch.ones(1, 3, 6), None])
    assert torch.equal(recorder.last_kv[0], torch.tensor([[2.0, 2.0]]))


def test_records_projection_input_for_each_denoising_step():
    model = _Model()
    inputs = [torch.randn(2, 5, 8) for _ in range(3)]
    with HiddenStateRecorder(model) as recorder:
        outputs = [model.action_out_proj(x) for x in inputs]
    stacked = recorder.stacked()
    assert stacked.shape == (3, 2, 5, 8)
    assert torch.equal(stacked[0], inputs[0])
    assert torch.equal(stacked[2], inputs[2])
    assert outputs[0].shape == (2, 5, 4)
    assert not stacked.requires_grad


def test_hook_does_not_change_the_output():
    model = _Model()
    x = torch.randn(1, 5, 8)
    before = model.action_out_proj(x)
    with HiddenStateRecorder(model):
        hooked = model.action_out_proj(x)
    assert torch.equal(before, hooked)


def test_uninstall_stops_recording_and_clear_empties():
    model = _Model()
    recorder = HiddenStateRecorder(model)
    recorder.install()
    model.action_out_proj(torch.zeros(1, 5, 8))
    recorder.uninstall()
    model.action_out_proj(torch.zeros(1, 5, 8))
    assert len(recorder.captured) == 1
    recorder.clear()
    with pytest.raises(RuntimeError):
        recorder.stacked()
