#!/usr/bin/env python3
"""Train 40-task holdout EMA compressors at embedding dims other than 64.

Writes ``ema_compressor_holdout10/compressor_dim{k}/`` and does not touch the
published 64-D holdout checkpoint. Temperatures stay the 40-task medians.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.paths import apply_default_env  # noqa: E402
from run_compressor_task_holdout import choose_holdout  # noqa: E402
from run_ema_compressor_task_holdout import holdout_root, train  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dims", nargs="+", type=int, default=[2, 4])
    args = parser.parse_args()
    apply_default_env()
    selection = json.loads((holdout_root() / "selection.json").read_text())
    if list(selection["held_out"]) != choose_holdout():
        raise SystemExit("holdout selection does not match seed-42")
    for width in args.dims:
        print(f"train holdout EMA compressor dim={width}", flush=True)
        train(selection, args.device, embedding_dim=int(width))
    print("HOLDOUT_NARROW_COMPRESSORS_TRAINED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
