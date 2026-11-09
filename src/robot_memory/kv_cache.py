"""Prefill SmolVLA's VLM and pool the prefix KV cache.

The tensors are the cache written by ``VLAFlowMatching`` before action
denoising. Mean pooling runs over valid prefix tokens only. It does not
replace the cache the action expert reads.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

# SmolVLM2-500M text config, restricted to SmolVLA's first 16 layers:
# 5 key/value heads, head dim 64. Each layer feature is flatten(K) | flatten(V).
EXPECTED_LAYERS = 16
EXPECTED_KV_HEADS = 5
EXPECTED_HEAD_DIM = 64
EXPECTED_LAYER_DIM = EXPECTED_KV_HEADS * EXPECTED_HEAD_DIM * 2  # 640

POOLING_NOTE = (
    "Masked mean pooling over valid prefix tokens. Keys are the post-RoPE "
    "vectors stored in the VLM prefill cache, so this average discards token "
    "position. Action-expert suffix tokens are not included."
)


@dataclass(frozen=True)
class PooledKV:
    """Pooled prefix features and the shapes they were reduced from."""

    features: Tensor  # (batch, layers, layer_dim), float32
    n_layers: int
    n_heads: int
    head_dim: int
    n_prefix_tokens: int
    n_valid_tokens: Tensor  # (batch,)


def prefill_prefix(
    model,
    images,
    img_masks,
    lang_tokens,
    lang_masks,
    state,
) -> tuple[object, Tensor, Tensor]:
    """Run the VLM prefix prefill used by ``sample_actions``.

    The forward call matches ``VLAFlowMatching.sample_actions``: prefix
    embeddings only, an empty suffix, and ``use_cache=True``. The returned
    cache is the one denoising would read. Callers that only need a retrieval
    key must copy or pool it before ``denoise_step``, which appends suffix KV
    and then crops the cache back.

    The third tensor is the VLM prefix output, ``outputs_embeds[0]``: the
    prefix residual after the last layer and the final RMSNorm. It has shape
    ``(batch, prefix_len, hidden)``. Suffix tokens are not included.
    """
    from lerobot.policies.common.vla_utils import make_att_2d_masks

    if not model.config.use_cache:
        raise RuntimeError("SmolVLA use_cache is false; prefix KV is not stored.")
    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
        images, img_masks, lang_tokens, lang_masks, state=state
    )
    prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    outputs, past_key_values = model.vlm_with_expert.forward(
        attention_mask=prefix_att_2d_masks,
        position_ids=prefix_position_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=True,
    )
    prefix_out = outputs[0]
    if prefix_out is None:
        raise RuntimeError("VLM prefix output was not returned")
    if prefix_out.shape[:2] != prefix_pad_masks.shape:
        raise RuntimeError(
            f"prefix output shape {tuple(prefix_out.shape)} does not match pad mask {tuple(prefix_pad_masks.shape)}"
        )
    return past_key_values, prefix_pad_masks, prefix_out


def pooled_prefix_output(
    model,
    images,
    img_masks,
    lang_tokens,
    lang_masks,
    state,
) -> tuple[object, Tensor, Tensor]:
    """Masked mean of the VLM prefix residual after the final RMSNorm.

    Offline feature extraction and online retrieval both call this function.
    The third tensor has shape ``(batch, hidden)``.
    """
    past_key_values, prefix_pad_masks, prefix_out = prefill_prefix(
        model, images, img_masks, lang_tokens, lang_masks, state
    )
    return past_key_values, prefix_pad_masks, pool_hidden(prefix_out, prefix_pad_masks)


def pool_kv_tensors(
    keys: list[Tensor] | tuple[Tensor, ...],
    values: list[Tensor] | tuple[Tensor, ...],
    prefix_pad_masks: Tensor,
    *,
    expect_smolvla: bool = False,
) -> PooledKV:
    """Masked-mean pool a prefix cache.

    ``keys[i]`` and ``values[i]`` have shape ``(batch, heads, seq, head_dim)``,
    which is how ``DynamicCache`` stores them. ``prefix_pad_masks`` is True on
    valid prefix tokens and has shape ``(batch, seq)``.
    """
    if len(keys) != len(values):
        raise ValueError(f"{len(keys)} key layers and {len(values)} value layers")
    if len(keys) == 0:
        raise ValueError("KV cache has no layers")
    mask = prefix_pad_masks.bool()
    if mask.ndim != 2:
        raise ValueError(f"prefix pad mask must be (batch, seq), got {tuple(mask.shape)}")
    counts = mask.sum(dim=1)
    if bool((counts == 0).any().item()):
        raise ValueError("prefix mask has a row with no valid tokens")

    pooled = []
    n_heads = None
    head_dim = None
    seq = mask.shape[1]
    for layer_index, (key, value) in enumerate(zip(keys, values, strict=True)):
        if key.shape != value.shape:
            raise ValueError(
                f"layer {layer_index} key shape {tuple(key.shape)} != value shape {tuple(value.shape)}"
            )
        if key.ndim != 4:
            raise ValueError(f"layer {layer_index} KV must be (batch, heads, seq, dim), got {tuple(key.shape)}")
        if key.shape[0] != mask.shape[0] or key.shape[2] != seq:
            raise ValueError(
                f"layer {layer_index} seq {key.shape[2]} does not match prefix mask seq {seq}. "
                "Suffix action-token KV must not be pooled."
            )
        if n_heads is None:
            n_heads = int(key.shape[1])
            head_dim = int(key.shape[3])
        elif key.shape[1] != n_heads or key.shape[3] != head_dim:
            raise ValueError(f"layer {layer_index} head shape changed")
        key_mean = _masked_token_mean(key.float(), mask)
        value_mean = _masked_token_mean(value.float(), mask)
        pooled.append(torch.cat([key_mean.reshape(key.shape[0], -1), value_mean.reshape(value.shape[0], -1)], dim=-1))

    features = torch.stack(pooled, dim=1).contiguous()
    if expect_smolvla:
        if features.shape[1] != EXPECTED_LAYERS or features.shape[2] != EXPECTED_LAYER_DIM:
            raise ValueError(
                f"expected SmolVLA pooled KV {(EXPECTED_LAYERS, EXPECTED_LAYER_DIM)}, "
                f"got {tuple(features.shape[1:])} from {n_heads} heads of dim {head_dim}"
            )
        if n_heads != EXPECTED_KV_HEADS or head_dim != EXPECTED_HEAD_DIM:
            raise ValueError(f"expected {EXPECTED_KV_HEADS} heads of dim {EXPECTED_HEAD_DIM}, got {n_heads} x {head_dim}")
    return PooledKV(
        features=features,
        n_layers=int(features.shape[1]),
        n_heads=int(n_heads),
        head_dim=int(head_dim),
        n_prefix_tokens=int(seq),
        n_valid_tokens=counts.to(dtype=torch.long),
    )


def prefill_last_attention(
    model,
    images,
    img_masks,
    lang_tokens,
    lang_masks,
    state,
) -> tuple[object, Tensor, Tensor]:
    """Prefill once and return the cache plus the last layer's attention output.

    The extra tensor is the QKV attention output of the final VLM layer, the
    input of that layer's ``o_proj``, before the output projection, residual,
    and MLP. It covers prefix tokens only. The hook is removed before the
    caller denoises, so suffix tokens are not included.
    """
    vlm = model.vlm_with_expert
    layer = vlm.get_vlm_model().text_model.layers[vlm.num_vlm_layers - 1]
    captured: dict[str, Tensor] = {}

    def _capture(_module, inputs, _output) -> None:
        captured["h"] = inputs[0].detach()

    handle = layer.self_attn.o_proj.register_forward_hook(_capture)
    try:
        cache, mask, _prefix_out = prefill_prefix(model, images, img_masks, lang_tokens, lang_masks, state)
    finally:
        handle.remove()
    if "h" not in captured:
        raise RuntimeError("last-layer attention output was not captured")
    hidden = captured["h"]
    if hidden.shape[1] != mask.shape[1]:
        raise RuntimeError(
            f"last attention output length {hidden.shape[1]} != prefix mask length {mask.shape[1]}"
        )
    return cache, mask, hidden


def pool_hidden(hidden: Tensor, prefix_pad_masks: Tensor) -> Tensor:
    """Masked mean of ``(batch, seq, dim)`` attention outputs over valid tokens."""
    if hidden.ndim != 3:
        raise ValueError(f"attention output must be (batch, seq, dim), got {tuple(hidden.shape)}")
    mask = prefix_pad_masks.bool()
    if hidden.shape[:2] != mask.shape:
        raise ValueError(f"attention output {tuple(hidden.shape)} does not match mask {tuple(mask.shape)}")
    weights = mask.to(dtype=hidden.dtype)[:, :, None]
    counts = weights.sum(dim=1).clamp_min(1.0)
    if bool((mask.sum(dim=1) == 0).any().item()):
        raise ValueError("prefix mask has a row with no valid tokens")
    return (hidden.float() * weights).sum(dim=1) / counts


def pool_prefix_kv(past_key_values, prefix_pad_masks: Tensor, *, expect_smolvla: bool = False) -> PooledKV:
    """Pool ``past_key_values.layers[i].keys`` and ``.values``."""
    layers = getattr(past_key_values, "layers", None)
    if not layers:
        raise ValueError("past_key_values has no layers; prefill did not fill a DynamicCache")
    keys = []
    values = []
    for layer in layers:
        if not hasattr(layer, "keys") or not hasattr(layer, "values"):
            raise ValueError("cache layer is missing keys or values")
        if layer.keys.numel() == 0:
            raise ValueError("cache layer is empty")
        keys.append(layer.keys)
        values.append(layer.values)
    return pool_kv_tensors(keys, values, prefix_pad_masks, expect_smolvla=expect_smolvla)


def _masked_token_mean(tensor: Tensor, mask: Tensor) -> Tensor:
    """Mean over the sequence axis. ``tensor`` is (batch, heads, seq, dim)."""
    weights = mask.to(dtype=tensor.dtype)[:, None, :, None]
    total = weights.sum(dim=2).clamp_min(1.0)
    return (tensor * weights).sum(dim=2) / total


def freeze_module(module) -> None:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)


def assert_frozen(module) -> None:
    trainable = [name for name, parameter in module.named_parameters() if parameter.requires_grad]
    if trainable:
        raise AssertionError(f"module still has trainable parameters: {trainable[:8]}")
