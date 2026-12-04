#!/usr/bin/env python3
"""Run the static comparison after diagnostic collection releases the GPU."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path("/home/pqe-gandalf/miniforge3/envs/robot-memory/bin/python")
EVAL = ROOT / "scripts" / "eval_autonomous_memory.py"


def _running(name: str) -> bool:
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            command = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode()
        except OSError:
            continue
        if name in command and entry.name != str(os.getpid()):
            return True
    return False


def main() -> int:
    while _running("collect_diagnostic_rollouts.py"):
        time.sleep(20)
    if _running("eval_autonomous_memory.py"):
        return 0
    os.environ["PYTHONPATH"] = str(ROOT / "src")
    os.execv(str(PYTHON), [str(PYTHON), "-u", str(EVAL)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
