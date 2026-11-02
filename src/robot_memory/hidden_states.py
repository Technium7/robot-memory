"""Capture SmolVLA's action expert hidden states for the memory.

H_i is ``suffix_out``, the expert's final hidden states, which ``denoise_step``
passes to ``action_out_proj``. A forward hook reads that input from outside the
model. The hook fires once per denoising step, so one plan yields ``num_steps``
tensors, starting at t = 1. Each depends on x_t, so it depends on the flow
noise, and every step after the first also depends on any steering applied.

The VLM's prefix output is the alternative. It is computed once per plan from
the images, language, and state, before any noise enters. It is pooled over the
real tokens because the prefix length changes with the instruction.
"""

from __future__ import annotations

import torch
from torch import Tensor

from robot_memory.kv_cache import pool_prefix_kv


def pool_prefix(prefix_out: Tensor, attention_mask: Tensor) -> Tensor:
    """Mean-pool (batch, tokens, width) over tokens the 2-D mask keeps.

    A padded token's row in the (batch, tokens, tokens) mask is all false.
    """
    keep = attention_mask.any(dim=-1).unsqueeze(-1).to(dtype=prefix_out.dtype)
    return (prefix_out * keep).sum(dim=1) / keep.sum(dim=1).clamp_min(1)


class HiddenStateRecorder:
    """Record ``action_out_proj`` inputs and the pooled VLM prefix output."""

    def __init__(self, model) -> None:
        self.model = model
        self.captured: list[Tensor] = []
        self.prefix: list[Tensor] = []
        self.last_kv: list[Tensor] = []
        self._handle = None
        self._original_forward = None

    def install(self) -> None:
        if self._handle is not None:
            return
        self._handle = self.model.action_out_proj.register_forward_hook(self._hook)
        # SmolVLA calls vlm_with_expert.forward() directly, which skips forward hooks.
        vlm = self.model.vlm_with_expert
        self._original_forward = vlm.forward
        vlm.forward = self._forward

    def uninstall(self) -> None:
        if self._handle is None:
            return
        self._handle.remove()
        self._handle = None
        self.model.vlm_with_expert.forward = self._original_forward
        self._original_forward = None

    def __enter__(self) -> HiddenStateRecorder:
        self.install()
        return self

    def __exit__(self, *exc) -> None:
        self.uninstall()

    def _hook(self, _module, inputs, _output) -> None:
        self.captured.append(inputs[0].detach().to(dtype=torch.float32, device="cpu"))

    def _forward(self, *args, **kwargs):
        output = self._original_forward(*args, **kwargs)
        prefix_out = output[0][0]
        # Denoising calls pass only the suffix, so this records once per plan.
        if prefix_out is not None:
            pooled = pool_prefix(prefix_out.detach().to(dtype=torch.float32), kwargs["attention_mask"])
            self.prefix.append(pooled.cpu())
            if output[1] is not None:
                pad_masks = kwargs["attention_mask"].any(dim=-1)
                self.last_kv.append(pool_prefix_kv(output[1], pad_masks).features[:, -1].cpu())
        return output

    def clear(self) -> None:
        self.captured.clear()
        self.prefix.clear()
        self.last_kv.clear()

    def stacked(self) -> Tensor:
        """Return (denoise_steps, batch, chunk, width), with t = 1 first."""
        if not self.captured:
            raise RuntimeError("no hidden states were captured")
        return torch.stack(self.captured, dim=0)
