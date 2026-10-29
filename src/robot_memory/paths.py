"""Project paths from environment variables, with defaults inside the repo."""

from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    env = os.environ.get("PROJECT_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


def results_dir() -> Path:
    env = os.environ.get("RESULTS_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return project_root() / "results"


def data_dir() -> Path:
    env = os.environ.get("DATA_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return project_root() / "data"


def reports_dir() -> Path:
    env = os.environ.get("REPORTS_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return project_root() / "reports"


def hf_home() -> Path:
    env = os.environ.get("HF_HOME")
    if env:
        return Path(env).expanduser().resolve()
    return project_root() / ".cache" / "huggingface"


def apply_default_env() -> None:
    """Set cache and output locations when the caller has not set them."""
    os.environ.setdefault("PROJECT_ROOT", str(project_root()))
    os.environ.setdefault("HF_HOME", str(hf_home()))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(hf_home() / "hub"))
    os.environ.setdefault("RESULTS_DIR", str(results_dir()))
    os.environ.setdefault("DATA_DIR", str(data_dir()))
    os.environ.setdefault("REPORTS_DIR", str(reports_dir()))
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    for path in (results_dir(), data_dir(), reports_dir(), hf_home()):
        path.mkdir(parents=True, exist_ok=True)
