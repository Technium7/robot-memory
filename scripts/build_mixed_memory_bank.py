#!/usr/bin/env python3
"""Combine task-specific banks that were encoded by one shared compressor.

``--demonstrations`` is the number of source episodes, not stored windows.
A task filter is not applied here. The eval script applies it when requested.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--banks", type=Path, nargs="+", required=True)
    parser.add_argument("--manifests", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--demonstrations", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-sha256", default=None)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    apply_default_env()
    import torch

    from robot_memory.manifest import file_sha256, load_manifest
    from robot_memory.memory_bank import load_bank, save_bank
    from robot_memory.multitask import (
        assert_bank_sources,
        balanced_episode_sample,
        bank_for_episodes,
        concat_banks,
        count_source_demonstrations,
    )
    from robot_memory.tasks import episode_task

    if len(args.banks) != len(args.manifests):
        raise SystemExit("--banks and --manifests must be paired")
    manifests = {}
    banks = []
    checkpoint_hashes = []
    for bank_path, manifest_path in zip(args.banks, args.manifests, strict=True):
        manifest = load_manifest(manifest_path)
        task = str(manifest["task"])
        if task in manifests:
            raise SystemExit(f"repeated task {task}")
        manifests[task] = manifest
        bank = load_bank(bank_path)
        if "task_id" not in bank:
            bank["task_id"] = [episode_task(manifest, episode_id) for episode_id in bank["episode_id"]]
        foreign = sorted({task_id for task_id in bank["task_id"] if task_id != task})
        if foreign:
            raise SystemExit(f"{bank_path} contains tasks {foreign}")
        meta = bank.get("metadata") or {}
        digest = meta.get("checkpoint_sha256") or meta.get("compressor_sha256")
        if digest:
            checkpoint_hashes.append(digest)
        banks.append(bank)
    if args.checkpoint_sha256:
        checkpoint_hashes.append(args.checkpoint_sha256)
    if len(set(checkpoint_hashes)) != 1:
        raise SystemExit(f"banks were encoded by different checkpoints: {sorted(set(checkpoint_hashes))}")
    pools = {}
    for bank, task in zip(banks, manifests, strict=True):
        pools[task] = list(dict.fromkeys(bank["episode_id"]))
    chosen = balanced_episode_sample(pools, args.demonstrations, args.seed)
    chosen_ids = {episode_id for episodes in chosen.values() for episode_id in episodes}
    sliced = [bank_for_episodes(bank, chosen_ids) for bank in banks]
    arrays = concat_banks(sliced)
    assert_bank_sources(arrays, manifests)
    metadata = {
        "encoder": "last_h",
        "tag": args.tag,
        "objective": "action_dtw",
        "checkpoint_sha256": checkpoint_hashes[0],
        "role": "memory_pool",
        "tasks": sorted(manifests),
        "n_source_demonstrations": args.demonstrations,
        "source_demonstrations_per_task": {task: len(episodes) for task, episodes in sorted(chosen.items())},
        "selection_seed": args.seed,
        "task_filter": None,
        "bank_sha256_inputs": [file_sha256(path) for path in args.banks],
    }
    save_bank(args.output, arrays, metadata, manifests_by_task=manifests)
    counts = count_source_demonstrations(arrays)
    print(
        f"Wrote {args.output}: {len(arrays['episode_id'])} windows from "
        f"{sum(counts.values())} demonstrations {counts}"
    )
    # The file hash is part of the provenance written next to the bank.
    sidecar = json.loads(args.output.with_suffix(".json").read_text())
    sidecar["bank_sha256"] = file_sha256(args.output)
    args.output.with_suffix(".json").write_text(json.dumps(sidecar, indent=2) + "\n")
    del torch
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
