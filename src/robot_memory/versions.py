"""Collect the software versions used for a baseline run."""

from __future__ import annotations

import json
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any


def _pkg(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def lerobot_commit(root: Path) -> str | None:
    submodule = root / "third_party" / "lerobot"
    if not submodule.exists():
        return None
    try:
        return subprocess.check_output(
            ["git", "-C", str(submodule), "rev-parse", "HEAD"],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def collect_versions(root: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "lerobot_commit": lerobot_commit(root),
        "packages": {
            name: _pkg(name)
            for name in (
                "lerobot",
                "torch",
                "torchvision",
                "metaworld",
                "mujoco",
                "gymnasium",
                "transformers",
                "numpy",
            )
        },
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["torch_cuda"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            free, total = torch.cuda.mem_get_info(0)
            info["gpu_vram_total_mib"] = round(total / (1024**2), 1)
            info["gpu_vram_free_mib"] = round(free / (1024**2), 1)
    except Exception as exc:  # noqa: BLE001 — report the failure, do not invent versions
        info["torch_error"] = str(exc)
    try:
        info["ffmpeg"] = subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]
    except (OSError, subprocess.CalledProcessError):
        info["ffmpeg"] = None
    return info


def write_versions(path: Path, root: Path) -> dict[str, Any]:
    info = collect_versions(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2) + "\n")
    return info
