#!/usr/bin/env python3
"""Print a readable check of Python, CUDA, LeRobot, Meta-World, and MuJoCo."""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env, reports_dir  # noqa: E402
from robot_memory.versions import collect_versions  # noqa: E402


def _check(label: str, fn) -> str:
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 — this script reports failures
        return f"FAIL ({type(exc).__name__}: {exc})"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-report", action="store_true")
    args = parser.parse_args()
    apply_default_env()

    lines: list[str] = []

    def add(line: str) -> None:
        lines.append(line)
        print(line)

    add("Robot Memory environment")
    add("-------------------------")
    info = collect_versions(ROOT)
    add(f"Python: {info.get('python')}")
    add(f"FFmpeg: {info.get('ffmpeg')}")
    add(f"LeRobot commit: {info.get('lerobot_commit')}")
    add(f"PyTorch: {info.get('torch_version')} (CUDA build {info.get('torch_cuda')})")
    add(f"CUDA available: {info.get('cuda_available')}")
    if info.get("gpu_name"):
        add(
            f"GPU: {info['gpu_name']}  "
            f"VRAM free/total MiB: {info.get('gpu_vram_free_mib')}/{info.get('gpu_vram_total_mib')}"
        )
    if info.get("torch_error"):
        add(f"PyTorch error: {info['torch_error']}")

    def import_lerobot() -> str:
        import lerobot

        return f"OK ({getattr(lerobot, '__version__', 'unknown')})"

    def import_metaworld() -> str:
        import metaworld

        return f"OK ({getattr(metaworld, '__version__', 'unknown')})"

    def import_mujoco() -> str:
        import mujoco

        return f"OK ({getattr(mujoco, '__version__', 'unknown')})"

    add(f"LeRobot import: {_check('lerobot', import_lerobot)}")
    add(f"Meta-World import: {_check('metaworld', import_metaworld)}")
    add(f"MuJoCo import: {_check('mujoco', import_mujoco)}")
    add("Installed packages:")
    for name, pkg_version in (info.get("packages") or {}).items():
        add(f"  {name}: {pkg_version}")

    if args.write_report:
        report = reports_dir() / "environment_versions.md"
        body = ["# Tested environment", "", "```text", *lines, "```", ""]
        report.write_text("\n".join(body))
        print(f"Wrote {report}")

    failed = any(
        item.startswith(("LeRobot import: FAIL", "Meta-World import: FAIL", "MuJoCo import: FAIL"))
        for item in lines
    )
    failed = failed or info.get("cuda_available") is False or bool(info.get("torch_error"))
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
