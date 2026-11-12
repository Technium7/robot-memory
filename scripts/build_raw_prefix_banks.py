#!/usr/bin/env python3
"""Build a raw-prefix bank beside each shared-compressor task bank.

Each raw bank keeps the compressor bank's rows exactly: the same 300 episodes,
timesteps, and 50-step action chunks. Only the key changes, from the 64-D
compressor embedding to the L2-normalized 960-D pooled VLM prefix output, the
tensor the compressor itself receives. Retrieval then differs only by the MLP.

When a task's manifest.json is present, the memory_pool check runs again.
Without it, the check is inherited from the reference bank, whose builder ran
it, and the bank metadata says so.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.features import load_episode_arrays  # noqa: E402
from robot_memory.manifest import file_sha256, load_manifest  # noqa: E402
from robot_memory.memory_bank import (  # noqa: E402
    assert_same_memory_contents,
    load_bank,
    raw_hidden_bank,
    save_bank,
)
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.task_roster import EVAL_TASKS  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402

REPRESENTATION = "vlm_prefix_output"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--size", type=int, default=300)
    parser.add_argument("--feature-dir", default="features_last_h")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    apply_default_env()
    import numpy as np

    tasks = list(args.tasks) if args.tasks else list(EVAL_TASKS)
    root = results_dir() / "general_task_benchmark"
    records = []
    for task in tasks:
        reference_path = root / "banks" / task / f"m{args.size}.npz"
        if not reference_path.exists():
            raise SystemExit(f"missing reference bank {reference_path}")
        output = root / "banks_raw" / task / f"m{args.size}.npz"
        if output.exists() and not args.force:
            print(f"skip {task}: {output} exists")
            continue
        dataset = dataset_dir_for(task)
        index = json.loads((dataset / args.feature_dir / "index.json").read_text())
        if index.get("representation") != REPRESENTATION:
            raise SystemExit(f"{task} features record {index.get('representation')}, not {REPRESENTATION}")
        reference = load_bank(reference_path)
        if reference["metadata"].get("source_role") != "memory_pool":
            raise SystemExit(f"{reference_path} was not built from memory_pool")
        episodes = {
            episode_id: load_episode_arrays(dataset, episode_id, args.feature_dir)
            for episode_id in sorted(set(reference["episode_id"]))
        }
        arrays = raw_hidden_bank(reference, episodes)
        assert_same_memory_contents(
            {
                "episode_id": arrays["episode_id"],
                "timestep": np.asarray(arrays["timestep"]),
                "action_chunk": arrays["action_chunk"],
            },
            reference,
        )
        manifest_path = dataset / "manifest.json"
        metadata = {
            "encoder": "full_h",
            "objective": "raw_pooled_hidden",
            "representation": REPRESENTATION,
            "task": task,
            "memory_episodes": args.size,
            "source_role": "memory_pool",
            "chunk_size": int(reference["action_chunk"].shape[1]),
            "reference_bank": str(reference_path.relative_to(ROOT)) if reference_path.is_relative_to(ROOT) else str(reference_path),
            "reference_bank_sha256": file_sha256(reference_path),
            "hidden_dim": int(arrays["z"].shape[-1]),
            "role_check": "manifest" if manifest_path.exists() else "inherited_from_reference_bank",
        }
        if manifest_path.exists():
            save_bank(output, arrays, metadata, load_manifest(manifest_path))
        else:
            _save_without_manifest(output, arrays, metadata)
        record = {
            "task": task,
            "windows": len(arrays["episode_id"]),
            "episodes": len(set(arrays["episode_id"])),
            "hidden_dim": metadata["hidden_dim"],
            "role_check": metadata["role_check"],
            "bank_sha256": file_sha256(output),
        }
        records.append(record)
        print(f"{task}: {record['episodes']} episodes, {record['windows']} windows, dim {record['hidden_dim']}")
    if records:
        summary = root / "banks_raw" / "summary.json"
        previous = json.loads(summary.read_text())["banks"] if summary.exists() else []
        merged = {row["task"]: row for row in previous}
        merged.update({row["task"]: row for row in records})
        summary.write_text(json.dumps({"banks": [merged[t] for t in sorted(merged)]}, indent=2) + "\n")
        print(f"Wrote {summary}")
    return 0


def _save_without_manifest(path: Path, arrays: dict, metadata: dict) -> None:
    """Same file layout as save_bank. The memory_pool check was run on the reference bank."""
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        z=arrays["z"].numpy().astype(np.float16),
        action_chunk=arrays["action_chunk"].numpy().astype(np.float32),
        timestep=np.asarray(arrays["timestep"], dtype=np.int32),
        episode_id=np.asarray(arrays["episode_id"]),
    )
    payload = dict(metadata)
    payload["n_entries"] = len(arrays["episode_id"])
    payload["source_episodes"] = sorted(set(arrays["episode_id"]))
    payload["embedding_bytes"] = int(arrays["z"].shape[-1]) * 2
    payload["stores_raw_kv"] = False
    path.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
