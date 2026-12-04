"""Authoritative PCA-8 intention defaults. Historical scripts keep their own copies."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from robot_memory.linear_projections import DEFAULT_PROJECTION_WIDTH, DEFAULT_RETRIEVAL_ENCODER, load_pca

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "pca8_default.yaml"
EXPECTED_PCA_TRAIN_ROWS = 125386
EXPECTED_PCA_TRAIN_TASKS = 40


def load_pca8_defaults() -> dict[str, Any]:
    payload = yaml.safe_load(CONFIG_PATH.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"{CONFIG_PATH} is not a mapping")
    return payload


def pca8_path(defaults: dict[str, Any] | None = None) -> Path:
    cfg = defaults if defaults is not None else load_pca8_defaults()
    return ROOT / str(cfg["pca_path"])


def require_pca8_fit(defaults: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = defaults if defaults is not None else load_pca8_defaults()
    if DEFAULT_PROJECTION_WIDTH != 8 or DEFAULT_RETRIEVAL_ENCODER != "pca8":
        raise SystemExit("code default retrieval encoder is not PCA-8")
    if int(cfg["pca_n_components"]) != 8 or bool(cfg["pca_whiten"]):
        raise SystemExit("pca8_default.yaml is not an unwhitened 8-D PCA")
    path = pca8_path(cfg)
    if not path.exists():
        raise SystemExit(f"missing PCA-8 fit {path}")
    if "general_last_h_ema" in str(path):
        raise SystemExit(f"PCA path looks like an EMA checkpoint: {path}")
    projection = load_pca(path)
    n_tasks = len(projection.get("train_tasks") or [])
    n_rows = int(projection.get("n_train_rows") or 0)
    if int(projection["n_components"]) != 8 or bool(projection.get("whiten")):
        raise SystemExit(f"{path} is not an unwhitened 8-D PCA")
    if n_tasks != EXPECTED_PCA_TRAIN_TASKS or n_tasks != int(cfg["pca_n_train_tasks"]):
        raise SystemExit(f"PCA-8 train_tasks is {n_tasks}")
    if n_rows != EXPECTED_PCA_TRAIN_ROWS or n_rows != int(cfg["pca_n_train_rows"]):
        raise SystemExit(f"PCA-8 n_train_rows is {n_rows}")
    print(
        f"PCA8_FIT_OK path={path} n_components=8 n_train_tasks={n_tasks} "
        f"n_train_rows={n_rows} not_ema_compressor=1",
        flush=True,
    )
    return projection
