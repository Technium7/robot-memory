"""Unsupervised linear projections of pooled Last-H (no action labels).

PCA matches sklearn's centered, unwhitened PCA: subtract the training mean,
project onto the top principal components, then L2-normalize. Random
projection uses a fixed Gaussian matrix with variance ``1 / 64``. Neither
path applies the EMA compressor mean.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor


HIDDEN_DIM = 960
EMBEDDING_DIM = 64
# E50 holdout: PCA-8 matches Last-H (69.0%). Keep the 64-D fit and slice.
# Default retrieval encoder for nested E50 evals is this PCA, not the compressor.
DEFAULT_PROJECTION_WIDTH = 8
DEFAULT_RETRIEVAL_ENCODER = f"pca{DEFAULT_PROJECTION_WIDTH}"


def last_h_rows(features: Tensor) -> Tensor:
    """Compressor Last-H input: last layer of ``(n, layers, dim)`` or ``(n, dim)``."""
    if features.ndim == 3:
        return features[:, -1, :].float()
    if features.ndim == 2:
        return features.float()
    raise ValueError(f"features must be (n, dim) or (n, layers, dim), got {tuple(features.shape)}")


def _svd_flip(components: np.ndarray) -> np.ndarray:
    """Match sklearn: make the largest-magnitude entry of each component positive."""
    flipped = np.array(components, dtype=np.float64, copy=True)
    for row in flipped:
        peak = int(np.argmax(np.abs(row)))
        if row[peak] < 0:
            row *= -1.0
    return flipped


def fit_pca(
    batches,
    *,
    n_components: int = EMBEDDING_DIM,
    random_state: int = 0,
) -> dict[str, Any]:
    """Two-pass covariance PCA. ``batches`` is a callable that yields ``(n, 960)`` arrays.

    ``random_state`` is recorded for provenance. Component signs follow sklearn's
    ``svd_flip``. Whitening is not applied.
    """
    del random_state
    iterator = batches if callable(batches) else (lambda: batches)
    total = 0
    dim = None
    sum_vec = None
    for batch in iterator():
        rows = np.asarray(batch, dtype=np.float64)
        if rows.ndim != 2:
            raise ValueError(f"PCA batch must be (n, dim), got {rows.shape}")
        if dim is None:
            dim = int(rows.shape[1])
            sum_vec = np.zeros(dim, dtype=np.float64)
        elif int(rows.shape[1]) != dim:
            raise ValueError(f"PCA batch dim {rows.shape[1]} != {dim}")
        total += int(rows.shape[0])
        sum_vec += rows.sum(axis=0)
    if total < 2 or dim is None or sum_vec is None:
        raise ValueError("PCA needs at least two training rows")
    if n_components < 1 or n_components > dim:
        raise ValueError(f"n_components must be in 1..{dim}, got {n_components}")
    mean = sum_vec / total
    outer = np.zeros((dim, dim), dtype=np.float64)
    for batch in iterator():
        rows = np.asarray(batch, dtype=np.float64) - mean
        outer += rows.T @ rows
    covariance = outer / (total - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    components = _svd_flip(eigenvectors[:, order[:n_components]].T)
    explained = eigenvalues[order[:n_components]]
    total_variance = float(np.maximum(eigenvalues[order].sum(), 0.0))
    ratios = explained / total_variance if total_variance > 0 else np.zeros_like(explained)
    return {
        "kind": "pca",
        "n_components": int(n_components),
        "hidden_dim": int(dim),
        "n_train_rows": int(total),
        "mean": mean.astype(np.float32),
        "components": components.astype(np.float32),
        "explained_variance": explained.astype(np.float32),
        "explained_variance_ratio": ratios.astype(np.float32),
        "total_explained_variance_ratio": float(ratios.sum()),
        "whiten": False,
        "random_state": 0,
    }


def slice_pca(projection: dict[str, Any], n_components: int) -> dict[str, Any]:
    """Keep the leading principal components of a fitted PCA."""
    width = int(n_components)
    stored = int(projection["n_components"])
    if width < 1 or width > stored:
        raise ValueError(f"cannot slice {width} components from a {stored}-D PCA")
    explained = np.asarray(projection["explained_variance_ratio"], dtype=np.float32)[:width]
    return {
        **projection,
        "n_components": width,
        "components": np.asarray(projection["components"], dtype=np.float32)[:width],
        "explained_variance": np.asarray(projection["explained_variance"], dtype=np.float32)[:width],
        "explained_variance_ratio": explained,
        "total_explained_variance_ratio": float(explained.sum()),
        "sliced_from": stored,
    }


def random_projection_matrix(seed: int = 0, *, hidden_dim: int = HIDDEN_DIM, n_components: int = EMBEDDING_DIM) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    return rng.normal(0.0, 1.0 / np.sqrt(n_components), size=(hidden_dim, n_components)).astype(np.float32)


def apply_pca(hidden: Tensor | np.ndarray, projection: dict[str, Any]) -> Tensor:
    rows = _as_hidden(hidden, int(projection["hidden_dim"]))
    mean = torch.as_tensor(projection["mean"], dtype=torch.float32)
    components = torch.as_tensor(projection["components"], dtype=torch.float32)
    centered = rows - mean.to(device=rows.device, dtype=rows.dtype)
    projected = centered @ components.to(device=rows.device, dtype=rows.dtype).T
    return torch.nn.functional.normalize(projected, dim=-1)


def apply_random(hidden: Tensor | np.ndarray, weight: Tensor | np.ndarray) -> Tensor:
    rows = _as_hidden(hidden, int(np.asarray(weight).shape[0]))
    matrix = torch.as_tensor(weight, dtype=torch.float32, device=rows.device)
    return torch.nn.functional.normalize(rows @ matrix, dim=-1)


def _as_hidden(hidden: Tensor | np.ndarray, dim: int) -> Tensor:
    rows = torch.as_tensor(hidden, dtype=torch.float32)
    if rows.ndim == 1:
        rows = rows.unsqueeze(0)
    if rows.ndim != 2 or int(rows.shape[-1]) != dim:
        raise ValueError(f"hidden must be (n, {dim}), got {tuple(rows.shape)}")
    return rows


def projection_hash(payload: dict[str, Any]) -> str:
    blob = json.dumps(_jsonable(payload), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def save_pca(path: Path, projection: dict[str, Any], *, extra: dict[str, Any] | None = None) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {**projection, **(extra or {})}
    digest = projection_hash(
        {
            "kind": record["kind"],
            "mean": record["mean"],
            "components": record["components"],
            "train_tasks": record.get("train_tasks"),
            "n_train_rows": record.get("n_train_rows"),
            "n_components": record.get("n_components"),
        }
    )
    np.savez_compressed(
        path,
        mean=np.asarray(record["mean"], dtype=np.float32),
        components=np.asarray(record["components"], dtype=np.float32),
        explained_variance=np.asarray(record["explained_variance"], dtype=np.float32),
        explained_variance_ratio=np.asarray(record["explained_variance_ratio"], dtype=np.float32),
    )
    sidecar = {
        "kind": "pca",
        "n_components": int(record["n_components"]),
        "hidden_dim": int(record["hidden_dim"]),
        "n_train_rows": int(record["n_train_rows"]),
        "total_explained_variance_ratio": float(record["total_explained_variance_ratio"]),
        "whiten": False,
        "random_state": 0,
        "train_tasks": record.get("train_tasks"),
        "per_task_rows": record.get("per_task_rows"),
        "sha256": digest,
        "npz": path.name,
    }
    path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2) + "\n")
    return digest


def load_pca(path: Path) -> dict[str, Any]:
    path = Path(path)
    arrays = np.load(path)
    sidecar = json.loads(path.with_suffix(".json").read_text())
    return {
        **sidecar,
        "mean": arrays["mean"],
        "components": arrays["components"],
        "explained_variance": arrays["explained_variance"],
        "explained_variance_ratio": arrays["explained_variance_ratio"],
    }


def save_random(path: Path, weight: np.ndarray, *, seed: int, extra: dict[str, Any] | None = None) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.asarray(weight, dtype=np.float32)
    digest = hashlib.sha256(matrix.tobytes() + f"seed={seed}".encode()).hexdigest()
    np.savez_compressed(path, weight=matrix)
    sidecar = {
        "kind": "random",
        "seed": int(seed),
        "hidden_dim": int(matrix.shape[0]),
        "n_components": int(matrix.shape[1]),
        "scale": 1.0 / float(np.sqrt(matrix.shape[1])),
        "sha256": digest,
        "npz": path.name,
        **(extra or {}),
    }
    path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2) + "\n")
    return digest


def load_random(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    path = Path(path)
    arrays = np.load(path)
    sidecar = json.loads(path.with_suffix(".json").read_text())
    return arrays["weight"], sidecar


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.astype(np.float32).tolist()
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value
