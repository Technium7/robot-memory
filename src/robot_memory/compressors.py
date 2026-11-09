"""Action-supervised KV compressors.

Both encoders map pooled features to a 64-D L2-normalized embedding. The
default MLP is one hidden layer of width 256. Last-KV reads the final layer.
All-KV mixes every layer with a learned softmax before the same MLP. Last-H
uses this MLP on the pooled VLM prefix output.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


def l2_normalize(embedding: Tensor) -> Tensor:
    return torch.nn.functional.normalize(embedding, p=2, dim=-1)


class _MLP(nn.Module):
    """Hidden layers of width 256, then the embedding.

    The default is one hidden layer: Linear, GELU, Linear. ``hidden_layers`` 2
    inserts another Linear(256, 256) and GELU. LayerNorm stays outside this
    module. The embedding is L2-normalized here.
    """

    def __init__(self, input_dim: int, embedding_dim: int, hidden_layers: int = 1) -> None:
        super().__init__()
        depth = int(hidden_layers)
        if depth not in (1, 2):
            raise ValueError(f"hidden_layers must be 1 or 2, got {hidden_layers}")
        layers: list[nn.Module] = [nn.Linear(input_dim, 256), nn.GELU()]
        if depth == 2:
            layers.extend([nn.Linear(256, 256), nn.GELU()])
        layers.append(nn.Linear(256, embedding_dim))
        self.net = nn.Sequential(*layers)
        self.hidden_layers = depth

    def forward(self, features: Tensor) -> Tensor:
        return l2_normalize(self.net(features))


class LastKVCompressor(nn.Module):
    """Compress the final-layer pooled KV feature ``(batch, layer_dim)``."""

    encoder_name = "last_kv"

    def __init__(self, layer_dim: int = 640, embedding_dim: int = 64, mlp_hidden_layers: int = 1) -> None:
        super().__init__()
        self.layer_dim = int(layer_dim)
        self.embedding_dim = int(embedding_dim)
        self.norm = nn.LayerNorm(self.layer_dim)
        self.mlp = _MLP(self.layer_dim, self.embedding_dim, mlp_hidden_layers)

    def forward(self, kv_features: Tensor) -> Tensor:
        if kv_features.ndim != 2 or kv_features.shape[-1] != self.layer_dim:
            raise ValueError(
                f"LastKV expects (batch, {self.layer_dim}), got {tuple(kv_features.shape)}"
            )
        return self.mlp(self.norm(kv_features))

    def layer_weights(self) -> None:
        return None


class AllKVCompressor(nn.Module):
    """Mix all VLM layers, then apply the Last-KV MLP.

    ``kv_features`` has shape ``(batch, n_layers, layer_dim)``. Layer logits
    start at zero, so the initial mixture is a uniform average of per-layer
    LayerNorm outputs.
    """

    encoder_name = "all_kv"

    def __init__(
        self, n_layers: int = 16, layer_dim: int = 640, embedding_dim: int = 64, mlp_hidden_layers: int = 1
    ) -> None:
        super().__init__()
        self.n_layers = int(n_layers)
        self.layer_dim = int(layer_dim)
        self.embedding_dim = int(embedding_dim)
        self.layer_norms = nn.ModuleList(nn.LayerNorm(self.layer_dim) for _ in range(self.n_layers))
        self.layer_logits = nn.Parameter(torch.zeros(self.n_layers))
        self.mlp = _MLP(self.layer_dim, self.embedding_dim, mlp_hidden_layers)

    def forward(self, kv_features: Tensor) -> Tensor:
        if kv_features.ndim != 3 or kv_features.shape[1:] != (self.n_layers, self.layer_dim):
            raise ValueError(
                f"AllKV expects (batch, {self.n_layers}, {self.layer_dim}), got {tuple(kv_features.shape)}"
            )
        normalized = torch.stack(
            [self.layer_norms[index](kv_features[:, index, :]) for index in range(self.n_layers)],
            dim=1,
        )
        alpha = self.layer_weights()
        mixed = (normalized * alpha[None, :, None]).sum(dim=1)
        return self.mlp(mixed)

    def layer_weights(self) -> Tensor:
        return torch.softmax(self.layer_logits, dim=0)


def mlp_hidden_layers_from_checkpoint(checkpoint: dict) -> int:
    """Return 1 or 2. Older files are inferred from the state dict."""
    if "mlp_hidden_layers" in checkpoint:
        depth = int(checkpoint["mlp_hidden_layers"])
        if depth not in (1, 2):
            raise ValueError(f"mlp_hidden_layers must be 1 or 2, got {depth}")
        return depth
    state = checkpoint.get("state_dict") or {}
    return 2 if any(str(key).startswith("mlp.net.4.") for key in state) else 1


def build_compressor(
    encoder: str,
    *,
    n_layers: int = 16,
    layer_dim: int = 640,
    embedding_dim: int = 64,
    mlp_hidden_layers: int = 1,
) -> nn.Module:
    if encoder in {"last_kv", "last_h"}:
        return LastKVCompressor(
            layer_dim=layer_dim, embedding_dim=embedding_dim, mlp_hidden_layers=mlp_hidden_layers
        )
    if encoder == "all_kv":
        return AllKVCompressor(
            n_layers=n_layers,
            layer_dim=layer_dim,
            embedding_dim=embedding_dim,
            mlp_hidden_layers=mlp_hidden_layers,
        )
    raise ValueError(f"encoder must be 'last_kv' or 'all_kv', got {encoder!r}")


def compressor_input(features: Tensor, encoder: str) -> Tensor:
    """Slice a ``(batch, layers, dim)`` tensor into the encoder's input."""
    if features.ndim != 3:
        raise ValueError(f"pooled features must be (batch, layers, dim), got {tuple(features.shape)}")
    if encoder in {"last_kv", "last_h"}:
        return features[:, -1, :]
    if encoder == "all_kv":
        return features
    raise ValueError(f"encoder must be 'last_kv' or 'all_kv', got {encoder!r}")
