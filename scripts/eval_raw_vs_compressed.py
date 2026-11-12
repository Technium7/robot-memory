#!/usr/bin/env python3
"""Raw-prefix versus shared-compressor retrieval on the frozen 35-task roster.

Both arms use the same 300-episode bank rows, top-1 cosine retrieval, beta = 1,
and one fixed gamma(t) = t^power for every task (0.5 by default). The only
difference is the retrieval key: the compressor's 64-D embedding or the
L2-normalized 960-D pooled prefix output. The unsteered base episodes are not
rerun; they do not depend on the exponent and are read from
results/general_task_benchmark/online/<task>/base.jsonl.

Jobs are (task, arm) pairs. --worker i --workers n runs one balanced share, so
n processes can run side by side. Every episode is appended as it finishes, so
a stopped run resumes where it left off.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402

ARMS = {"raw": ("full_h", "banks_raw"), "compressed": ("last_h", "banks")}


def _expected_steps(root: Path, task: str) -> float:
    base = root / "online" / task / "base.jsonl"
    if not base.exists():
        return 500.0 * 100
    return float(sum(json.loads(line)["n_steps"] for line in base.read_text().splitlines() if line.strip()))


def _shard(jobs: list[tuple[str, str]], weights: dict[str, float], workers: int) -> list[list[tuple[str, str]]]:
    """Greedy longest-first assignment so each worker gets a similar number of steps."""
    loads = [0.0] * workers
    shards: list[list[tuple[str, str]]] = [[] for _ in range(workers)]
    for job in sorted(jobs, key=lambda item: -weights[item[0]]):
        index = loads.index(min(loads))
        shards[index].append(job)
        loads[index] += weights[job[0]]
    return shards


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "general_task_benchmark.yaml")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--arms", nargs="+", choices=sorted(ARMS), default=["raw", "compressed"])
    parser.add_argument("--gamma-power", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    apply_default_env()
    if not 0 <= args.worker < args.workers:
        raise SystemExit("--worker must be in [0, --workers)")
    root = results_dir() / "general_task_benchmark"
    checkpoint = root / "compressor" / "checkpoints" / "general_last_h.pt"
    tasks = list(args.tasks) if args.tasks else list(EVAL_TASKS)
    weights = {task: _expected_steps(root, task) for task in tasks}
    jobs = [(task, arm) for task in tasks for arm in args.arms]
    mine = _shard(jobs, weights, args.workers)[args.worker]
    out_root = root / "raw_vs_compressed" / f"pow{args.gamma_power:g}"
    print(f"worker {args.worker}/{args.workers}: {len(mine)} jobs, ~{sum(weights[t] for t, _ in mine):.0f} base steps", flush=True)
    for task, arm in mine:
        method, bank_dir = ARMS[arm]
        bank = root / bank_dir / task / "m300.npz"
        if not bank.exists():
            raise SystemExit(f"missing bank {bank}")
        command = [
            sys.executable,
            "scripts/eval_kv_steering.py",
            "--config", str(args.config),
            "--task", task,
            "--dataset", str(dataset_dir_for(task)),
            "--checkpoint", str(checkpoint),
            "--bank", str(bank),
            "--allowed-tasks", task,
            "--methods", method,
            "--memory-sizes", "300",
            "--gamma-power", f"{args.gamma_power:.8f}",
            "--example-videos", "0",
            "--device", args.device,
            "--result-dir", str(out_root / task),
            "--run", str(root / "compressor"),
            "--resume-episodes",
        ]
        if args.limit is not None:
            command.extend(["--limit", str(args.limit)])
        print(f"[worker {args.worker}] {task} {arm}", flush=True)
        if args.dry_run:
            print(" ".join(command), flush=True)
            continue
        subprocess.run(command, cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
