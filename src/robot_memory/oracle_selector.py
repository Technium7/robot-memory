"""Oracle-distilled candidate scorer and the asymmetric query adapter.

The scorer reranks a visual shortlist. Its features are the frozen cosine and
the five-step comparison between the live intention and each stored command.
Training targets are the expert-action distances inside that shortlist. The
expert is not used when the scorer runs.

The query adapter exposes the asymmetric query tower to the existing
action-conditioned retrieval path. Memory embeddings are precomputed.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from robot_memory.intent_retrieval import prefix_signals


class CandidateScorer(nn.Module):
    """Score one shortlist row from deployment-available features."""

    def __init__(self, width: int = 8) -> None:
        super().__init__()
        if width < 1:
            raise ValueError(f"feature width must be positive, got {width}")
        self.width = int(width)
        self.net = nn.Sequential(
            nn.LayerNorm(self.width),
            nn.Linear(self.width, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, features: Tensor) -> Tensor:
        if features.shape[-1] != self.width:
            raise ValueError(f"expected {self.width} features, got {tuple(features.shape)}")
        return self.net(features.float()).squeeze(-1)


def selector_features(cosine: Tensor, signals: dict[str, Tensor]) -> Tensor:
    """Eight features per candidate. Undefined directions contribute a zero and a flag."""
    if cosine.ndim != 1 or cosine.shape != signals["l2"].shape:
        raise ValueError("cosine and the action signals must be vectors of the same length")
    direction = torch.nan_to_num(signals["direction"].float(), nan=0.0)
    return torch.stack(
        (
            cosine.float(),
            direction,
            signals["direction_valid"].float(),
            signals["l2"].float(),
            signals["displacement"].float(),
            signals["gripper"].float(),
            signals["query_stationary"].float(),
            signals["memory_stationary"].float(),
        ),
        dim=-1,
    )


class DistilledReranker:
    """Pick one visual candidate with a scorer trained on oracle distances."""

    def __init__(
        self,
        retriever,
        scorer: CandidateScorer,
        mean: Tensor,
        std: Tensor,
        *,
        horizon: int = 5,
        candidate_m: int = 50,
    ) -> None:
        if horizon < 1 or candidate_m < 1:
            raise ValueError("horizon and candidate_m must be positive")
        self.retriever = retriever
        self.scorer = scorer.eval()
        for parameter in self.scorer.parameters():
            parameter.requires_grad_(False)
        self.mean = mean.detach().float().cpu()
        self.std = std.detach().float().cpu()
        self.horizon = int(horizon)
        self.candidate_m = int(candidate_m)
        self.last_diagnostics: dict | None = None
        self.last_selected_chunks: Tensor | None = None
        self.last_weights: Tensor | None = None
        self.last_embedding: Tensor | None = None
        self._indices: Tensor | None = None
        self._cosine: Tensor | None = None
        self._chunks: Tensor | None = None

    def retrieve(self, embedding: Tensor) -> Tensor:
        indices, cosine = self.retriever.rank(embedding, self.candidate_m)
        self._indices = indices
        self._cosine = cosine
        self._chunks = self.retriever.action_chunks.index_select(0, indices)
        self.last_embedding = self.retriever.embeddings[int(indices[0].item())]
        self.last_selected_chunks = self._chunks[:1]
        self.last_weights = torch.ones(1)
        self.last_diagnostics = self._diagnostics(cosine, anchor=0)
        return self._chunks[0]

    def rerank_clean_action(self, estimate: Tensor) -> Tensor | None:
        if self._chunks is None or self._cosine is None or self._indices is None:
            raise RuntimeError("distilled reranking ran before cosine retrieval")
        estimate = estimate.detach().float().cpu()
        horizon = min(self.horizon, int(estimate.shape[0]), int(self._chunks.shape[1]))
        signals = prefix_signals(estimate, self._chunks, self.mean, self.std, horizon=horizon)
        features = selector_features(self._cosine, signals)
        with torch.inference_mode():
            scores = self.scorer(features)
        anchor = int(torch.argmax(scores).item())
        prior = self._chunks[anchor]
        self.last_selected_chunks = prior.unsqueeze(0)
        self.last_weights = torch.ones(1)
        self.last_diagnostics = self._diagnostics(scores, anchor=anchor)
        return prior

    def _diagnostics(self, scores: Tensor, *, anchor: int) -> dict:
        indices = self._indices
        assert indices is not None and self._cosine is not None
        task_ids = getattr(self.retriever, "task_ids", None)
        episode_ids = getattr(self.retriever, "episode_ids", None)
        weights = [0.0] * int(indices.numel())
        weights[anchor] = 1.0
        return {
            "scores": [float(value) for value in scores.detach().float().cpu().tolist()],
            "indices": [int(value) for value in indices.tolist()],
            "source_tasks": None if task_ids is None else [task_ids[int(value)] for value in indices.tolist()],
            "episode_ids": None if episode_ids is None else [episode_ids[int(value)] for value in indices.tolist()],
            "weights": weights,
            "disagreement": 0.0,
            "n_distinct_episodes": 1,
            "mode": "oracle_distilled_selector",
            "top_k": int(indices.numel()),
            "temperature": None,
            "top1_cosine": float(self._cosine[0].item()),
            "candidate_m": self.candidate_m,
            "selected_rank": int(anchor) + 1,
            "selected_index": int(indices[anchor].item()),
            "abstain": False,
            "intent_kept": True,
        }


class AsymmetricQueryEncoder(nn.Module):
    """Query tower used by the live action-conditioned retrieval path."""

    def __init__(self, compressor: nn.Module) -> None:
        super().__init__()
        self.compressor = compressor
        self.mode = "both"
        self.scene_dim = int(compressor.query_encoder.scene_dim)

    def forward(self, scene: Tensor | None, actions: Tensor | None) -> Tensor:
        return self.compressor.encode_query(scene, actions)
