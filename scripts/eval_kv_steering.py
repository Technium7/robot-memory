#!/usr/bin/env python3
"""Closed-loop push-wall steering with the existing flow-matching mixer.

``oracle`` is the existing uncompressed steerer: the scripted expert for that
same reset, indexed by time. It is not a memory_pool lookup. ``random``,
``last_kv``, and ``all_kv`` retrieve action chunks from the memory_pool bank.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env, results_dir  # noqa: E402


def _config(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text())


def _rollout(
    runtime,
    seed: int,
    torch_seed: int,
    video_path: Path | None,
    expected_fingerprint: str | None = None,
) -> dict:
    import numpy as np
    import torch
    from lerobot.scripts.lerobot_eval import rollout
    from lerobot.utils.io_utils import write_video

    # Seed immediately before LeRobot's rollout. Do not reset the vector env
    # here. An earlier reset that omits LeRobot's new-rollout option leaves
    # FreezeAfterEpisodeEnd frozen, and a real extra reset still changes the
    # first image SmolVLA sees. The fingerprint is read from the reset that
    # rollout itself performs.
    torch.manual_seed(torch_seed)
    np.random.seed(torch_seed)
    frames: list[np.ndarray] = []
    seen: dict[str, str] = {}

    def render(_env) -> None:
        if expected_fingerprint is not None and "fingerprint" not in seen:
            from robot_memory.manifest import config_fingerprint
            from robot_memory.scene import find_raw_env, snapshot_raw_env

            seen["fingerprint"] = config_fingerprint(snapshot_raw_env(find_raw_env(runtime["env"])))
        if video_path is not None:
            frames.append(np.asarray(runtime["env"].envs[0].render()).copy())

    runtime["policy"].eval()
    data = rollout(
        env=runtime["env"],
        policy=runtime["policy"],
        env_preprocessor=runtime["env_preprocessor"],
        env_postprocessor=runtime["env_postprocessor"],
        preprocessor=runtime["preprocessor"],
        postprocessor=runtime["postprocessor"],
        seeds=[seed],
        render_callback=render if (video_path is not None or expected_fingerprint is not None) else None,
    )
    if expected_fingerprint is not None and seen.get("fingerprint") != expected_fingerprint:
        raise SystemExit(
            f"seed {seed} reset to {seen.get('fingerprint')}, manifest has {expected_fingerprint}"
        )
    done = data["done"][0].to(dtype=torch.int)
    done_index = int(torch.argmax(done).item()) if bool(done.any()) else data["done"].shape[1] - 1
    keep = done_index + 1
    success = bool(data["success"][0, :keep].any().item())
    rewards = data["reward"][0, :keep]
    if frames and video_path is not None:
        video_path.parent.mkdir(parents=True, exist_ok=True)
        fps = int(runtime["env"].unwrapped.metadata["render_fps"])
        write_video(video_path, frames[: keep + 1], fps)
    return {
        "seed": seed,
        "success": success,
        "n_steps": int(keep),
        "sum_reward": float(rewards.sum().item()),
        "max_reward": float(rewards.max().item()),
        "video_path": None if video_path is None else str(video_path),
    }


def _oracle_prior(runtime, task: str, seed: int):
    import torch
    from lerobot.policies.common.vla_utils import pad_vector

    from robot_memory.expert_demo import record_expert_demo
    from robot_memory.flow_steering import normalize_env_actions

    demo = record_expert_demo(task, seed)
    normalized = normalize_env_actions(torch.as_tensor(demo["actions"]), runtime["normalizer"])
    return pad_vector(normalized, runtime["policy"].config.max_action_dim).cpu(), bool(demo["success"])


def _load_encoder(run: Path, encoder: str, device: str, filename: str | None = None):
    import torch

    from robot_memory.compressors import build_compressor
    from robot_memory.kv_cache import freeze_module

    checkpoint = torch.load(run / "checkpoints" / f"{filename or encoder}.pt", map_location="cpu", weights_only=False)
    module = build_compressor(
        encoder,
        n_layers=checkpoint["n_layers"],
        layer_dim=checkpoint["layer_dim"],
        embedding_dim=checkpoint["embedding_dim"],
    )
    module.load_state_dict(checkpoint["state_dict"])
    freeze_module(module)
    module.to(device)
    transform_state = checkpoint.get("transform_state_dict")
    module.transform_net = None
    if transform_state:
        from robot_memory.action_invariant import ActionTransformNet

        transform = ActionTransformNet(int(checkpoint["embedding_dim"]))
        transform.load_state_dict(transform_state)
        freeze_module(transform)
        transform.to(device)
        module.transform_net = transform
    return module


def _summarize(method: str, memory_episodes, episodes: list[dict], extra: dict) -> dict:
    from robot_memory.reporting import wilson_interval

    successes = sum(1 for episode in episodes if episode["success"])
    total = len(episodes)
    low, high = wilson_interval(successes, total)
    return {
        "method": method,
        "memory_episodes": memory_episodes,
        "n_success": successes,
        "n_episodes": total,
        "success_rate": successes / total if total else None,
        "wilson_low": low,
        "wilson_high": high,
        "episodes": episodes,
        **extra,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "kv_compressor.yaml")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--run", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--methods", nargs="+", default=["base", "oracle", "random", "last_kv", "all_kv"])
    parser.add_argument("--memory-sizes", type=int, nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--example-videos", type=int, default=1)
    parser.add_argument("--schedule", choices=["square", "early", "sqrt", "constant"], default=None)
    parser.add_argument("--variant", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    apply_default_env()
    config = _config(args.config)
    import numpy as np

    from lerobot.envs import close_envs

    from robot_memory.flow_steering import OracleActionSteerer
    from robot_memory.manifest import assert_memory_episode_ids, load_manifest
    from robot_memory.memory_bank import load_bank
    from robot_memory.paths import data_dir
    from robot_memory.policy_runtime import load_runtime
    from robot_memory.retrieved_steering import CosineRetriever, RandomRetriever, RetrievedActionSteerer

    dataset = args.dataset or (data_dir() / "kv_push_wall")
    run = args.run or (results_dir() / "kv_compression")
    device = args.device or config["device"]
    sizes = args.memory_sizes or [int(size) for size in config["memory_sizes"]]
    manifest = load_manifest(dataset / "manifest.json")
    import torch

    signature = json.loads((dataset / "features" / "index.json").read_text())["action_norm"]
    action_mean = torch.tensor(signature["mean"], dtype=torch.float32)
    action_std = torch.tensor(signature["std"], dtype=torch.float32)
    online_ids = list(manifest["roles"]["online_eval"])
    if args.limit is not None:
        online_ids = online_ids[: args.limit]
    beta = float(config["steering_beta"])
    schedule = args.schedule or str(config["steering_schedule"])
    runtime = load_runtime(config["task"], config["policy"], device)
    out_dir = run / "steering" if args.schedule is None else run / "steering" / "by_schedule" / schedule
    out_dir.mkdir(parents=True, exist_ok=True)
    modules = {}
    # Record same-scene expert priors before the eval env renders. Opening
    # another MuJoCo env after that env has started changes the images the
    # next steered rollout sees, while the object pose stays the same.
    oracle_priors: dict[int, tuple] = {}
    if "oracle" in args.methods:
        for episode_id in online_ids:
            seed = int(manifest["episodes"][episode_id]["seed"])
            oracle_priors[seed] = _oracle_prior(runtime, config["task"], seed)
    try:
        conditions = []
        if "base" in args.methods:
            conditions.append(("base", None, None))
        if "oracle" in args.methods:
            conditions.append(("oracle", None, None))
        for size in sizes:
            for method in ("random", "last_kv", "all_kv", "last_h"):
                if method in args.methods:
                    conditions.append((method, size, None))
        for method, size, _ in conditions:
            label = method if size is None else f"{method}_m{size}"
            if args.variant and method in {"last_kv", "all_kv"}:
                label = f"{label}_{args.variant}"
            path = out_dir / f"{label}.json"
            if path.exists() and not args.force:
                print(f"skip {label}")
                continue
            bank = None
            module = None
            if method in {"random", "last_kv", "all_kv", "last_h"}:
                encoder = "last_kv" if method == "random" else method
                bank_name = f"{encoder}_{args.variant}" if args.variant and method != "random" else encoder
                bank = load_bank(run / "banks" / bank_name / f"m{size}.npz")
                assert_memory_episode_ids(set(bank["episode_id"]), manifest)
                if method != "random":
                    filename = f"{method}_{args.variant}" if args.variant else method
                    modules[method] = modules.get(method) or _load_encoder(run, method, device, filename=filename)
                    module = modules[method]
            saved_success = 0
            saved_failure = 0
            episodes = []
            for episode_id in online_ids:
                record = manifest["episodes"][episode_id]
                seed = int(record["seed"])
                torch_seed = seed
                video = None
                # The path is filled after we know success, so render into a temp list only
                # when we still need an example. Rendering every episode is expensive; the
                # first episodes are always rendered up to the example budget times two.
                want_video = saved_success < args.example_videos or saved_failure < args.example_videos
                video = out_dir / "videos" / f"{label}_{episode_id}.mp4" if want_video else None
                steerer = None
                expert_success = None
                if method == "oracle":
                    prior, expert_success = oracle_priors[seed]
                    steerer = OracleActionSteerer(runtime["policy"], prior, beta=beta, schedule=schedule)
                elif method == "random":
                    steerer = RetrievedActionSteerer(
                        runtime["policy"],
                        module if module is not None else _identity_module(device),
                        "last_kv",
                        RandomRetriever(bank["action_chunk"], np.random.default_rng(torch_seed + 17)),
                        beta=beta,
                        schedule=schedule,
                    )
                elif method in {"last_kv", "all_kv", "last_h"}:
                    transform = getattr(module, "transform_net", None)
                    if args.variant == "invariant" and transform is None:
                        raise SystemExit("invariant checkpoint has no learned scale/rotation network")
                    steerer = RetrievedActionSteerer(
                        runtime["policy"],
                        module,
                        method,
                        CosineRetriever(bank["z"], bank["action_chunk"]),
                        beta=beta,
                        schedule=schedule,
                        transform=transform,
                        action_mean=action_mean,
                        action_std=action_std,
                    )
                if steerer is not None:
                    steerer.install()
                try:
                    episode = _rollout(
                        runtime,
                        seed,
                        torch_seed,
                        video,
                        expected_fingerprint=str(record["config_fingerprint"]),
                    )
                finally:
                    if steerer is not None:
                        steerer.uninstall()
                if video is not None:
                    keep = (episode["success"] and saved_success < args.example_videos) or (
                        (not episode["success"]) and saved_failure < args.example_videos
                    )
                    if episode["success"]:
                        saved_success += 1
                    else:
                        saved_failure += 1
                    if not keep and video.exists():
                        video.unlink()
                        episode["video_path"] = None
                episode["episode_id"] = episode_id
                episode["expert_success"] = expert_success
                episode["n_steered_chunks"] = None if steerer is None else steerer.n_chunks
                episodes.append(episode)
                print(f"{label} {episode_id} seed {seed}: success={episode['success']} steps={episode['n_steps']}")
            payload = _summarize(
                method,
                size,
                episodes,
                {
                    "beta": None if method == "base" else beta,
                    "schedule": None if method == "base" else schedule,
                    "n_entries": None if bank is None else len(bank["episode_id"]),
                    "bank_role": None if method in {"base", "oracle"} else "memory_pool",
                    "variant": args.variant,
                },
            )
            path.write_text(json.dumps(payload, indent=2) + "\n")
            print(f"{label}: {payload['n_success']}/{payload['n_episodes']} = {payload['success_rate']}")
    finally:
        close_envs(runtime["envs"])
    return 0


def _identity_module(device: str):
    """Random retrieval still has to pass features through a module; use a frozen Last-KV.

    The retriever ignores the embedding. A real checkpoint is unnecessary, but
    the steerer pools KV and calls the module, so it must match the SmolVLA width.
    """
    from robot_memory.compressors import LastKVCompressor
    from robot_memory.kv_cache import freeze_module

    module = LastKVCompressor()
    freeze_module(module)
    module.to(device)
    return module


if __name__ == "__main__":
    raise SystemExit(main())
