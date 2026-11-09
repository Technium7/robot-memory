#!/usr/bin/env python3
"""Pool the VLM prefix output.

The tensor is the prefix residual after the last layer and the final RMSNorm,
the same output the prefix forward returns as ``outputs_embeds[0]``. Tokens are
mean-pooled with the same prefix mask as the KV features. A feature directory
that already records the last-layer attention output is refused, because those
files are a different tensor.

When a KV feature file already exists, its timesteps and normalized actions
are copied so the windows stay aligned with that file. Otherwise the windows
are sampled from the demonstration with the configured horizon and stride.
Online-evaluation episodes are not read.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env  # noqa: E402


def _windows_from_kv(dataset: Path, episode_id: str, action_horizon: int):
    import numpy as np

    cached = np.load(dataset / "features" / f"{episode_id}.npz")
    return (
        [int(value) for value in cached["timestep"].tolist()],
        cached["actions_norm"],
        cached["actions_padded"],
        action_horizon,
    )


def _windows_from_episode(runtime, dataset: Path, episode_id: str, action_horizon: int, sample_stride: int):
    import numpy as np
    import torch
    from lerobot.policies.common.vla_utils import pad_vector

    from robot_memory.flow_steering import normalize_env_actions

    actions = np.load(dataset / "episodes" / episode_id / "actions.npy")
    normalized = normalize_env_actions(torch.as_tensor(actions), runtime["normalizer"]).cpu()
    padded = pad_vector(normalized, runtime["policy"].config.max_action_dim).cpu()
    times = list(range(0, int(actions.shape[0]) - action_horizon + 1, sample_stride))
    if not times:
        raise SystemExit(f"{episode_id} is shorter than the action horizon")
    return times, normalized.numpy(), padded.numpy(), action_horizon


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "kv_compressor.yaml")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--task", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--feature-dir", default="features_last_h")
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Extract only the first N episodes of each role, in manifest order.",
    )
    parser.add_argument(
        "--roles",
        nargs="+",
        default=["compressor_train", "compressor_val", "retrieval_test", "memory_pool"],
    )
    args = parser.parse_args()
    apply_default_env()
    import numpy as np
    import torch
    import yaml

    from robot_memory.features import save_episode_features
    from robot_memory.kv_cache import pool_hidden, prefill_prefix
    from robot_memory.manifest import DEMO_ROLES, load_manifest
    from robot_memory.policy_runtime import action_norm_signature, load_runtime, prefix_inputs_from_batch, prepare_policy_batch
    from robot_memory.tasks import dataset_dir_for, episode_task

    config = yaml.safe_load(args.config.read_text())
    task = args.task or config["task"]
    if isinstance(task, list):
        raise SystemExit("pass one task with --task")
    dataset = args.dataset or dataset_dir_for(str(task))
    device = args.device or config["device"]
    batch_size = args.batch_size or int(config["extract_batch_size"])
    action_horizon = int(config["action_horizon"])
    sample_stride = int(config["sample_stride"])
    manifest = load_manifest(dataset / "manifest.json")
    if str(manifest.get("task")) != str(task):
        raise SystemExit(f"manifest task is {manifest.get('task')}, requested {task}")
    for role in args.roles:
        if role not in DEMO_ROLES:
            raise SystemExit(f"{role} is not a demonstration role")
    runtime = load_runtime(str(task), config["policy"], device)
    signature = action_norm_signature(runtime["normalizer"])
    out_dir = dataset / args.feature_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "index.json"
    if index_path.exists():
        recorded = json.loads(index_path.read_text()).get("representation")
        if recorded != "vlm_prefix_output":
            raise SystemExit(
                f"{index_path} records {recorded}, not vlm_prefix_output. "
                "Delete that feature directory before extracting the prefix output."
            )
    try:
        for role in args.roles:
            episode_ids = list(manifest["roles"][role])
            if args.max_episodes is not None:
                episode_ids = episode_ids[: args.max_episodes]
            for episode_id in episode_ids:
                destination = out_dir / f"{episode_id}.npz"
                if destination.exists():
                    print(f"skip {episode_id}")
                    continue
                meta = json.loads((dataset / "episodes" / episode_id / "meta.json").read_text())
                kv_path = dataset / "features" / f"{episode_id}.npz"
                if kv_path.exists():
                    times, actions_norm, actions_padded, horizon = _windows_from_kv(dataset, episode_id, action_horizon)
                else:
                    times, actions_norm, actions_padded, horizon = _windows_from_episode(
                        runtime, dataset, episode_id, action_horizon, sample_stride
                    )
                images = np.load(dataset / "episodes" / episode_id / "images.npy", mmap_mode="r")
                agent_pos = np.load(dataset / "episodes" / episode_id / "agent_pos.npy")
                rows = []
                for start in range(0, len(times), batch_size):
                    batch_times = times[start : start + batch_size]
                    batch_images = np.stack([np.array(images[step], copy=True) for step in batch_times], axis=0)
                    batch_state = np.stack([agent_pos[step] for step in batch_times], axis=0)
                    batch = prepare_policy_batch(runtime, batch_images, batch_state, meta["task_description"])
                    model_inputs = prefix_inputs_from_batch(runtime["policy"], batch)
                    with torch.inference_mode():
                        _cache, mask, prefix_out = prefill_prefix(runtime["policy"].model, *model_inputs)
                        pooled = pool_hidden(prefix_out, mask)
                    rows.append(pooled.detach().cpu().to(torch.float16))
                stacked = torch.cat(rows, dim=0).unsqueeze(1).numpy()
                save_episode_features(
                    destination,
                    pooled=stacked,
                    timesteps=np.asarray(times, dtype=np.int32),
                    actions_norm=np.asarray(actions_norm),
                    actions_padded=np.asarray(actions_padded),
                    action_horizon=horizon,
                    task=episode_task(manifest, episode_id),
                )
                print(f"{role} {episode_id}: {stacked.shape} last-H dim {stacked.shape[-1]}")
        index_path = out_dir / "index.json"
        payload = {}
        if index_path.exists():
            payload.update(json.loads(index_path.read_text()))
        roles = list(dict.fromkeys([*(payload.get("roles") or []), *args.roles]))
        payload.update(
            {
                "representation": "vlm_prefix_output",
                "pooling": "masked mean over valid prefix tokens",
                "action_horizon": action_horizon,
                "sample_stride": sample_stride,
                "action_norm": signature,
                "task": str(task),
                "roles": roles,
            }
        )
        index_path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Wrote {out_dir / 'index.json'}")
    finally:
        from lerobot.envs import close_envs

        close_envs(runtime["envs"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
