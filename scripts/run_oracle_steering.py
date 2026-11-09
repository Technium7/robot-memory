#!/usr/bin/env python3
"""Steer SmolVLA with expert actions on baseline failures.

No compressor is trained. For each failed baseline episode, the Meta-World
scripted policy records a demonstration from the same reset seed. That action
sequence is the flow-matching prior A_c. Two schedules are compared with
oracle confidence beta = 1:

- early: gamma(t) = t, the proposal's early-strong steering
- constant: gamma(t) = 1, so the sampler returns the demo chunk

An unsteered rerun of the same seeds is recorded as the control.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env, results_dir  # noqa: E402


def _failed_episodes(eval_dir: Path) -> list[dict]:
    info = json.loads((eval_dir / "eval_info.json").read_text())
    meta = json.loads((eval_dir / "run_metadata.json").read_text())
    successes = info["per_task"][0]["metrics"]["successes"]
    max_rewards = info["per_task"][0]["metrics"]["max_rewards"]
    start = int(meta["seed"])
    failed = []
    for index, success in enumerate(successes):
        if success:
            continue
        failed.append(
            {
                "episode_index": index,
                "seed": start + index,
                "baseline_success": False,
                "baseline_max_reward": max_rewards[index],
            }
        )
    return failed


def _scene_matches(demo_scene: dict, eval_dir: Path, seed: int) -> bool | None:
    probe_path = eval_dir / "scene_probe.json"
    if not probe_path.exists():
        return None
    probe = json.loads(probe_path.read_text())
    for record in probe.get("resets", []):
        if int(record.get("seed", -1)) != seed:
            continue
        return record.get("obj_init_pos") == demo_scene.get("obj_init_pos")
    return None


def _load_runtime(task: str, policy_id: str, device: str):
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs import (
        make_env,
        make_env_config,
        make_env_pre_post_processors,
    )
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.processor.normalize_processor import NormalizerProcessorStep

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested and torch.cuda.is_available() is false.")

    rename_map = {"observation.image": "observation.images.camera1"}
    env_cfg = make_env_config("metaworld", task=task)
    policy_cfg = PreTrainedConfig.from_pretrained(policy_id)
    policy_cfg.pretrained_path = policy_id
    policy_cfg.device = device
    policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg, rename_map=rename_map)
    policy.eval()
    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
    env = next(iter(next(iter(envs.values())).values()))
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=policy_id,
        preprocessor_overrides={
            "device_processor": {"device": device},
            "rename_observations_processor": {"rename_map": rename_map},
        },
    )
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(
        env_cfg=env_cfg, policy_cfg=policy.config
    )
    normalizer = next(step for step in preprocessor.steps if isinstance(step, NormalizerProcessorStep))
    return {
        "torch": torch,
        "policy": policy,
        "env": env,
        "envs": envs,
        "preprocessor": preprocessor,
        "postprocessor": postprocessor,
        "env_preprocessor": env_preprocessor,
        "env_postprocessor": env_postprocessor,
        "normalizer": normalizer,
    }


def _pad_normalized(actions, normalizer, max_action_dim):
    import torch
    from lerobot.policies.common.vla_utils import pad_vector

    from robot_memory.flow_steering import normalize_env_actions

    normalized = normalize_env_actions(torch.as_tensor(actions), normalizer)
    return pad_vector(normalized, max_action_dim).cpu()


def _rollout_seed(
    runtime, seed: int, video_path: Path | None, torch_seed: int | None = None, reseed: bool = True
) -> dict:
    import numpy as np
    import torch
    from lerobot.scripts.lerobot_eval import rollout
    from lerobot.utils.io_utils import write_video

    if reseed:
        torch.manual_seed(seed if torch_seed is None else torch_seed)
        np.random.seed(seed if torch_seed is None else torch_seed)
    frames: list[np.ndarray] = []

    def render(_env) -> None:
        image = runtime["env"].envs[0].render()
        frames.append(np.asarray(image).copy())

    runtime["policy"].eval()
    data = rollout(
        env=runtime["env"],
        policy=runtime["policy"],
        env_preprocessor=runtime["env_preprocessor"],
        env_postprocessor=runtime["env_postprocessor"],
        preprocessor=runtime["preprocessor"],
        postprocessor=runtime["postprocessor"],
        seeds=[seed],
        render_callback=render if video_path is not None else None,
    )
    done = data["done"][0].to(dtype=torch.int)
    done_index = int(torch.argmax(done).item()) if bool(done.any()) else data["done"].shape[1] - 1
    keep = done_index + 1
    success = bool(data["success"][0, :keep].any().item())
    rewards = data["reward"][0, :keep]
    actions = data["action"][0, :keep].to(dtype=torch.float32).cpu().numpy()
    if frames:
        video_path.parent.mkdir(parents=True, exist_ok=True)
        fps = int(runtime["env"].unwrapped.metadata["render_fps"])
        write_video(video_path, frames[: keep + 1], fps)
    return {
        "seed": seed,
        "success": success,
        "n_steps": int(keep),
        "sum_reward": float(rewards.sum().item()),
        "max_reward": float(rewards.max().item()),
        "actions": actions,
        "video_path": str(video_path),
    }


def _action_mae(executed, expert_actions) -> float | None:
    import numpy as np

    if executed.size == 0 or expert_actions.size == 0:
        return None
    length = min(len(executed), len(expert_actions))
    width = min(executed.shape[-1], expert_actions.shape[-1])
    return float(np.mean(np.abs(executed[:length, :width] - expert_actions[:length, :width])))


def _one_condition(runtime, demo, output: Path, name: str, schedule: str | None, beta: float, torch_seed: int) -> dict:
    from robot_memory.flow_steering import OracleActionSteerer

    episode_dir = output / name / f"episode_{demo['episode_index']}_seed_{demo['seed']}_noise_{torch_seed}"
    steerer = None
    if schedule is not None:
        steerer = OracleActionSteerer(
            runtime["policy"],
            _pad_normalized(demo["actions"], runtime["normalizer"], runtime["policy"].config.max_action_dim),
            beta=beta,
            schedule=schedule,
        )
        steerer.install()
    try:
        episode = _rollout_seed(
            runtime, demo["seed"], episode_dir / "rollout.mp4", torch_seed=torch_seed
        )
    finally:
        if steerer is not None:
            steerer.uninstall()
    episode.update(
        {
            "condition": name,
            "schedule": schedule,
            "beta": None if schedule is None else beta,
            "torch_seed": torch_seed,
            "episode_index": demo["episode_index"],
            "expert_success": demo["success"],
            "expert_steps": demo["n_steps"],
            "action_mae_vs_expert": _action_mae(episode["actions"], demo["actions"]),
            "n_steered_chunks": None if steerer is None else steerer.n_chunks,
        }
    )
    actions = episode.pop("actions")
    _write_episode(episode_dir, episode, actions)
    return episode


def _search_failing_noise(runtime, demos, output: Path, beta: float, n_tries: int) -> list[dict]:
    """Find a flow-noise seed that fails, then steer that same noise."""
    reports = []
    for demo in demos:
        print(f"Searching unsteered noise for env seed {demo['seed']}")
        attempts = []
        failing_seed = None
        for torch_seed in range(n_tries):
            episode = _rollout_seed(runtime, demo["seed"], None, torch_seed=torch_seed)
            attempts.append(
                {
                    "torch_seed": torch_seed,
                    "success": episode["success"],
                    "n_steps": episode["n_steps"],
                    "max_reward": episode["max_reward"],
                }
            )
            print(
                f"  noise {torch_seed}: success={episode['success']} "
                f"steps={episode['n_steps']} max_reward={episode['max_reward']:.3f}"
            )
            if not episode["success"]:
                failing_seed = torch_seed
                break
        report = {
            "episode_index": demo["episode_index"],
            "env_seed": demo["seed"],
            "attempts": attempts,
            "failing_torch_seed": failing_seed,
            "steered": [],
        }
        if failing_seed is None:
            print(f"  no unsteered failure in {n_tries} noise seeds")
            reports.append(report)
            continue
        for schedule, name in (
            (None, "unsteered"),
            ("early", f"early_beta_{beta:g}"),
            ("constant", f"constant_beta_{beta:g}"),
        ):
            episode = _one_condition(
                runtime,
                demo,
                output / "failure_search",
                name,
                schedule,
                beta,
                failing_seed,
            )
            report["steered"].append(episode)
            print(
                f"  {name} noise {failing_seed}: success={episode['success']} "
                f"steps={episode['n_steps']} max_reward={episode['max_reward']:.3f} "
                f"mae_vs_expert={episode['action_mae_vs_expert']}"
            )
        reports.append(report)
    return reports


def _write_episode(directory: Path, payload: dict, actions) -> None:
    import numpy as np

    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "actions.npy", actions)
    (directory / "episode.json").write_text(json.dumps(payload, indent=2))


def _run_schedule_compare(args, output: Path) -> int:
    """Replay the fixed failure noises under γ(t) = t^2, t, t^0.5, and 1."""
    from lerobot.envs import close_envs

    from robot_memory.compare_videos import write_comparison
    from robot_memory.expert_demo import load_demo_actions

    pairs = (
        {"episode_index": 2, "seed": 1002, "torch_seed": 1},
        {"episode_index": 4, "seed": 1004, "torch_seed": 3},
    )
    conditions = (
        {"schedule": None, "name": "unsteered", "label": "SmolVLA"},
        {"schedule": "square", "name": "square", "label": "γ = t^2"},
        {"schedule": "early", "name": "early", "label": "γ = t"},
        {"schedule": "sqrt", "name": "sqrt", "label": "γ = t^0.5"},
        {"schedule": "constant", "name": "constant", "label": "γ = 1"},
    )
    demos = []
    for pair in pairs:
        directory = output / "expert" / f"episode_{pair['episode_index']}_seed_{pair['seed']}"
        meta = json.loads((directory / "demo.json").read_text())
        demos.append(
            {
                **pair,
                "actions": load_demo_actions(directory),
                "success": meta["success"],
                "n_steps": meta["n_steps"],
            }
        )

    print("Loading SmolVLA for the fixed-seed schedule comparison")
    runtime = _load_runtime(args.task, args.policy, args.device)
    compare_root = output / "schedule_compare"
    reports = []
    try:
        for demo in demos:
            print(f"Episode {demo['episode_index']} env seed {demo['seed']} noise {demo['torch_seed']}")
            rollouts = []
            videos = []
            for condition in conditions:
                schedule = condition["schedule"]
                name = condition["name"] if schedule is None else f"{condition['name']}_beta_{args.beta:g}"
                episode = _one_condition(
                    runtime,
                    demo,
                    compare_root,
                    name,
                    schedule,
                    args.beta,
                    demo["torch_seed"],
                )
                episode["label"] = condition["label"]
                rollouts.append(episode)
                videos.append(Path(episode["video_path"]))
                print(
                    f"  {condition['label']}: success={episode['success']} "
                    f"steps={episode['n_steps']} max_reward={episode['max_reward']:.3f} "
                    f"mae_vs_expert={episode['action_mae_vs_expert']}"
                )
            comparison = (
                compare_root
                / f"episode_{demo['episode_index']}_seed_{demo['seed']}_noise_{demo['torch_seed']}.mp4"
            )
            # 20 fps keeps every rendered frame and slows the 80 fps sim so the panels can be watched together.
            write_comparison(videos, [condition["label"] for condition in conditions], comparison, fps=20)
            print(f"  comparison {comparison}")
            reports.append(
                {
                    "episode_index": demo["episode_index"],
                    "env_seed": demo["seed"],
                    "torch_seed": demo["torch_seed"],
                    "comparison": str(comparison),
                    "playback_fps": 20,
                    "rollouts": rollouts,
                }
            )
    finally:
        close_envs(runtime["envs"])

    summary_path = compare_root / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "beta": args.beta,
                "note": (
                    "Same environment seed and the same flow-matching noise. "
                    "SmolVLA is unsteered. The other panels use s_flow(t) = t^2, t, t^0.5, and 1."
                ),
                "episodes": reports,
            },
            indent=2,
        )
    )
    print(f"Wrote {summary_path}")
    return 0


def _load_saved_demo(output: Path, episode_index: int, seed: int) -> dict:
    from robot_memory.expert_demo import load_demo_actions

    directory = output / "expert" / f"episode_{episode_index}_seed_{seed}"
    meta = json.loads((directory / "demo.json").read_text())
    return {
        "episode_index": episode_index,
        "seed": seed,
        "actions": load_demo_actions(directory),
        "success": meta["success"],
        "n_steps": meta["n_steps"],
    }


def _run_cross_demo(args, output: Path) -> int:
    """Steer episode 2 with episode 4's expert actions, across the gamma schedules."""
    from lerobot.envs import close_envs

    from robot_memory.compare_videos import write_comparison

    env_episode = _load_saved_demo(output, episode_index=2, seed=1002)
    prior = _load_saved_demo(output, episode_index=4, seed=1004)
    torch_seed = 1
    demo = {
        "episode_index": env_episode["episode_index"],
        "seed": env_episode["seed"],
        "actions": prior["actions"],
        "success": prior["success"],
        "n_steps": prior["n_steps"],
    }
    conditions = (
        {"schedule": None, "name": "unsteered", "label": "SmolVLA"},
        {"schedule": "square", "name": "square", "label": "γ = t^2"},
        {"schedule": "early", "name": "early", "label": "γ = t"},
        {"schedule": "sqrt", "name": "sqrt", "label": "γ = t^0.5"},
        {"schedule": "constant", "name": "constant", "label": "γ = 1"},
    )
    print(
        f"Episode {demo['episode_index']} env seed {demo['seed']} noise {torch_seed}, "
        f"steered with episode {prior['episode_index']} expert actions"
    )
    runtime = _load_runtime(args.task, args.policy, args.device)
    compare_root = output / "schedule_compare" / "episode4_demo_on_episode2"
    rollouts = []
    videos = []
    try:
        for condition in conditions:
            schedule = condition["schedule"]
            name = condition["name"] if schedule is None else f"{condition['name']}_beta_{args.beta:g}"
            episode = _one_condition(
                runtime, demo, compare_root, name, schedule, args.beta, torch_seed
            )
            episode["label"] = condition["label"]
            episode["prior_episode_index"] = prior["episode_index"]
            episode["prior_seed"] = prior["seed"]
            episode["action_mae_vs_prior"] = episode["action_mae_vs_expert"]
            rollouts.append(episode)
            videos.append(Path(episode["video_path"]))
            print(
                f"  {condition['label']}: success={episode['success']} "
                f"steps={episode['n_steps']} max_reward={episode['max_reward']:.3f} "
                f"mae_vs_episode4_demo={episode['action_mae_vs_prior']}"
            )
        comparison = compare_root / f"episode_2_seed_1002_noise_{torch_seed}.mp4"
        write_comparison(videos, [condition["label"] for condition in conditions], comparison, fps=20)
        print(f"  comparison {comparison}")
    finally:
        close_envs(runtime["envs"])

    summary_path = compare_root / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "beta": args.beta,
                "env_episode_index": 2,
                "env_seed": 1002,
                "torch_seed": torch_seed,
                "prior_episode_index": 4,
                "prior_seed": 1004,
                "prior_steps": prior["n_steps"],
                "note": (
                    "Episode 2 is rolled out with episode 4's expert actions as the flow prior. "
                    "SmolVLA is unsteered. The other panels use s_flow(t) = t^2, t, t^0.5, and 1."
                ),
                "comparison": str(comparison),
                "playback_fps": 20,
                "rollouts": rollouts,
            },
            indent=2,
        )
    )
    print(f"Wrote {summary_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="push-wall-v3")
    parser.add_argument("--policy", default="lerobot/smolvla_metaworld")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument(
        "--baseline-eval",
        type=Path,
        default=None,
        help="Directory containing eval_info.json from the frozen baseline.",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--find-failing-noise",
        type=int,
        default=0,
        help="Try this many torch seeds per scene and steer the first unsteered failure.",
    )
    parser.add_argument(
        "--schedule-compare",
        action="store_true",
        help="On the fixed failure noises, compare SmolVLA with gamma(t) = t^2, t, t^0.5, and 1.",
    )
    parser.add_argument(
        "--episode4-on-episode2",
        action="store_true",
        help="Steer episode 2, noise 1, with episode 4's expert demo and compare gamma schedules.",
    )
    args = parser.parse_args()
    apply_default_env()

    from lerobot.envs import close_envs

    from robot_memory.expert_demo import record_expert_demo, save_demo
    from robot_memory.flow_steering import OracleActionSteerer

    eval_dir = args.baseline_eval or (
        results_dir() / "baseline" / "push_wall_v3" / "seed_1000" / "episodes_10"
    )
    output = args.output or (results_dir() / "oracle_steering" / "push_wall_v3" / "baseline_seed_1000")
    output.mkdir(parents=True, exist_ok=True)
    if args.schedule_compare:
        return _run_schedule_compare(args, output)
    if args.episode4_on_episode2:
        return _run_cross_demo(args, output)
    failures = _failed_episodes(eval_dir)
    if not failures:
        print(f"No failed episodes in {eval_dir}")
        return 1
    print(f"Failed baseline episodes: {failures}")

    demos = []
    for failure in failures:
        seed = failure["seed"]
        demo_dir = output / "expert" / f"episode_{failure['episode_index']}_seed_{seed}"
        print(f"Recording expert demo for seed {seed}")
        demo = record_expert_demo(task=args.task, seed=seed, video_path=demo_dir / "demo.mp4")
        demo["episode_index"] = failure["episode_index"]
        demo["baseline_max_reward"] = failure["baseline_max_reward"]
        demo["scene_matches_probe"] = _scene_matches(demo["scene"], eval_dir, seed)
        save_demo(demo, demo_dir)
        demos.append(demo)
        print(
            f"  expert success={demo['success']} steps={demo['n_steps']} "
            f"max_reward={demo['max_reward']:.3f} scene_matches_probe={demo['scene_matches_probe']}"
        )

    print("Loading SmolVLA")
    runtime = _load_runtime(args.task, args.policy, args.device)
    conditions = [
        {"name": "unsteered", "schedule": None},
        {"name": "early", "schedule": "early"},
        {"name": "constant", "schedule": "constant"},
    ]
    results = []
    try:
        for condition in conditions:
            schedule = condition["schedule"]
            name = condition["name"] if schedule is None else f"{condition['name']}_beta_{args.beta:g}"
            print(f"Condition {name}")
            steerer = None
            if schedule is not None:
                steerer = OracleActionSteerer(
                    runtime["policy"],
                    _pad_normalized(
                        demos[0]["actions"],
                        runtime["normalizer"],
                        runtime["policy"].config.max_action_dim,
                    ),
                    beta=args.beta,
                    schedule=schedule,
                )
                steerer.install()
            try:
                for demo in demos:
                    seed = demo["seed"]
                    episode_dir = output / name / f"episode_{demo['episode_index']}_seed_{seed}"
                    if steerer is not None:
                        steerer.set_episode(
                            _pad_normalized(
                                demo["actions"],
                                runtime["normalizer"],
                                runtime["policy"].config.max_action_dim,
                            )
                        )
                    episode = _rollout_seed(runtime, seed, episode_dir / "rollout.mp4", torch_seed=seed)
                    episode.update(
                        {
                            "condition": name,
                            "schedule": schedule,
                            "beta": None if schedule is None else args.beta,
                            "episode_index": demo["episode_index"],
                            "expert_success": demo["success"],
                            "expert_steps": demo["n_steps"],
                            "action_mae_vs_expert": _action_mae(episode["actions"], demo["actions"]),
                            "n_steered_chunks": None if steerer is None else steerer.n_chunks,
                        }
                    )
                    actions = episode.pop("actions")
                    _write_episode(episode_dir, episode, actions)
                    results.append(episode)
                    print(
                        f"  seed {seed}: success={episode['success']} steps={episode['n_steps']} "
                        f"max_reward={episode['max_reward']:.3f} "
                        f"mae_vs_expert={episode['action_mae_vs_expert']}"
                    )
            finally:
                if steerer is not None:
                    steerer.uninstall()
        failure_search = []
        if args.find_failing_noise > 0:
            failure_search = _search_failing_noise(
                runtime, demos, output, args.beta, args.find_failing_noise
            )
    finally:
        close_envs(runtime["envs"])

    summary = {
        "task": args.task,
        "policy": args.policy,
        "beta": args.beta,
        "baseline_eval": str(eval_dir),
        "note": (
            "Expert actions are the flow prior. early uses gamma(t)=beta*t. "
            "constant uses gamma(t)=beta. There is no retrieval compressor."
        ),
        "expert": [
            {key: value for key, value in demo.items() if key != "actions"}
            for demo in demos
        ],
        "rollouts": results,
        "failure_search": failure_search,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote {output / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
