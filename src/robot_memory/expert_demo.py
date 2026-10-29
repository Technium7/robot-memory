"""Roll out Meta-World's scripted policy on the same reset used by LeRobot eval."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from robot_memory.scene import snapshot_raw_env


def record_expert_demo(
    task: str,
    seed: int,
    *,
    video_path: Path | None = None,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Run the scripted expert from ``reset(seed)`` and return its actions.

    The environment is LeRobot's Meta-World wrapper, so the task slot, camera,
    and seed handling match the baseline evaluation. Actions are the 4-D
    commands passed to ``env.step``.
    """
    from lerobot.envs.metaworld import TASK_POLICY_MAPPING, MetaworldEnv
    from lerobot.utils.io_utils import write_video

    env = MetaworldEnv(task=task, obs_type="pixels_agent_pos", render_mode="rgb_array")
    expert = TASK_POLICY_MAPPING[task]()
    frames: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    rewards: list[float] = []
    try:
        observation, _info = env.reset(seed=int(seed))
        scene = snapshot_raw_env(env._env)
        frames.append(_as_uint8(observation["pixels"]))
        limit = int(env._max_episode_steps if max_steps is None else max_steps)
        success = False
        for _step in range(limit):
            raw_obs = np.asarray(env._env._get_obs())
            action = np.asarray(expert.get_action(raw_obs), dtype=np.float32)
            observation, reward, terminated, truncated, info = env.step(action)
            actions.append(action)
            rewards.append(float(reward))
            frames.append(_as_uint8(observation["pixels"]))
            success = bool(info.get("is_success", False))
            if terminated or truncated:
                break
        action_array = np.stack(actions, axis=0) if actions else np.zeros((0, 4), dtype=np.float32)
        if video_path is not None and frames:
            video_path.parent.mkdir(parents=True, exist_ok=True)
            write_video(video_path, frames, int(env.metadata["render_fps"]))
        return {
            "task": task,
            "seed": int(seed),
            "success": success,
            "n_steps": int(action_array.shape[0]),
            "sum_reward": float(np.sum(rewards)) if rewards else 0.0,
            "max_reward": float(np.max(rewards)) if rewards else 0.0,
            "actions": action_array,
            "scene": scene,
            "video_path": str(video_path) if video_path is not None else None,
        }
    finally:
        env.close()


def save_demo(demo: dict[str, Any], directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    actions_path = directory / "actions.npy"
    np.save(actions_path, demo["actions"])
    payload = {key: value for key, value in demo.items() if key != "actions"}
    payload["actions_path"] = str(actions_path)
    (directory / "demo.json").write_text(json.dumps(payload, indent=2))
    return directory


def load_demo_actions(directory: Path) -> np.ndarray:
    return np.load(directory / "actions.npy")


def _as_uint8(frame: np.ndarray) -> np.ndarray:
    array = np.asarray(frame)
    if array.dtype == np.uint8:
        return array.copy()
    return np.clip(array, 0, 255).astype(np.uint8)
