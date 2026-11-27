"""Save and load scripted demonstrations with observation-action alignment.

``images[t]`` and ``agent_pos[t]`` are the observation before ``actions[t]``.
Online-evaluation entries store the reset configuration and no trajectory.
The task name is stored with the episode. Fingerprint version 1 keeps the
historical object/target string.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from robot_memory.action_clip import action_representation_metadata, clip_environment_commands
from robot_memory.manifest import config_fingerprint
from robot_memory.scene import snapshot_raw_env


def save_demo_episode(directory: Path, episode: dict[str, Any], *, keep_images: bool = True) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "actions.npy", np.asarray(episode["actions"], dtype=np.float32))
    np.save(directory / "agent_pos.npy", np.asarray(episode["agent_pos"], dtype=np.float32))
    images = np.asarray(episode["images"])
    if images.dtype != np.uint8:
        raise ValueError(f"images must be uint8, got {images.dtype}")
    if images.shape[0] != episode["actions"].shape[0]:
        raise ValueError(
            f"image count {images.shape[0]} != action count {episode['actions'].shape[0]}"
        )
    if images.shape[0] != episode["agent_pos"].shape[0]:
        raise ValueError("agent_pos is not aligned with actions")
    if keep_images:
        np.save(directory / "images.npy", images)
    elif (directory / "images.npy").exists():
        (directory / "images.npy").unlink()
    if "raw_actions" in episode:
        np.save(directory / "raw_actions.npy", np.asarray(episode["raw_actions"], dtype=np.float32))
    meta = {
        key: value
        for key, value in episode.items()
        if key not in {"actions", "raw_actions", "agent_pos", "images"} and not isinstance(value, np.ndarray)
    }
    meta["alignment"] = "observation[t] is the camera and agent_pos before actions[t]"
    meta["has_demo"] = True
    meta["images_stored"] = bool(keep_images)
    (directory / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def save_online_episode(directory: Path, episode: dict[str, Any]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "actions.npy").exists() or (directory / "images.npy").exists():
        raise ValueError(f"{directory} already contains a demonstration")
    payload = dict(episode)
    payload["has_demo"] = False
    payload["success"] = None
    (directory / "meta.json").write_text(json.dumps(payload, indent=2) + "\n")


def load_meta(directory: Path) -> dict[str, Any]:
    return json.loads((directory / "meta.json").read_text())


def record_successful_demo(
    env,
    expert,
    *,
    seed: int,
    max_steps: int | None = None,
    task: str | None = None,
    fingerprint_version: int = 1,
) -> dict[str, Any] | None:
    """Roll the scripted expert out from ``reset(seed)``.

    Returns None when the episode does not succeed. The reset that produced
    the scene is the reset the expert acts from, so the stored configuration
    matches the stored pixels.
    """
    observation, _info = env.reset(seed=int(seed))
    scene = snapshot_raw_env(env._env)
    images = [_as_uint8(observation["pixels"])]
    agent_pos = [np.asarray(observation["agent_pos"], dtype=np.float32)]
    actions: list[np.ndarray] = []
    raw_actions: list[np.ndarray] = []
    rewards: list[float] = []
    limit = int(env._max_episode_steps if max_steps is None else max_steps)
    success = False
    for _step in range(limit):
        raw_obs = np.asarray(env._env._get_obs())
        action_raw = np.asarray(expert.get_action(raw_obs), dtype=np.float32)
        action_exec = clip_environment_commands(action_raw)
        observation, reward, terminated, truncated, info = env.step(action_exec.copy())
        actions.append(action_exec.copy())
        raw_actions.append(action_raw.copy())
        rewards.append(float(reward))
        success = bool(info.get("is_success", False))
        if terminated or truncated:
            break
        images.append(_as_uint8(observation["pixels"]))
        agent_pos.append(np.asarray(observation["agent_pos"], dtype=np.float32))
    if not success or not actions:
        return None
    image_array = np.stack(images, axis=0)
    action_array = np.stack(actions, axis=0)
    raw_array = np.stack(raw_actions, axis=0)
    state_array = np.stack(agent_pos, axis=0)
    if image_array.shape[0] != action_array.shape[0]:
        raise RuntimeError("observation/action alignment broke while recording")
    return {
        "seed": int(seed),
        "success": True,
        "n_steps": int(action_array.shape[0]),
        "sum_reward": float(np.sum(rewards)),
        "max_reward": float(np.max(rewards)),
        "actions": action_array,
        "raw_actions": raw_array,
        "action_metadata": action_representation_metadata(source="episodes"),
        "agent_pos": state_array,
        "images": image_array,
        "scene": scene,
        "config_fingerprint": config_fingerprint(scene, version=fingerprint_version, task=task),
        "task_description": str(env.task_description),
        "task": task,
        "fingerprint_version": int(fingerprint_version),
    }


def record_online_config(
    env,
    *,
    seed: int,
    task: str | None = None,
    fingerprint_version: int = 1,
) -> dict[str, Any]:
    env.reset(seed=int(seed))
    scene = snapshot_raw_env(env._env)
    return {
        "seed": int(seed),
        "scene": scene,
        "config_fingerprint": config_fingerprint(scene, version=fingerprint_version, task=task),
        "task_description": str(env.task_description),
        "task": task,
        "fingerprint_version": int(fingerprint_version),
        "has_demo": False,
        "success": None,
        "n_steps": 0,
    }


def _as_uint8(frame: np.ndarray) -> np.ndarray:
    array = np.asarray(frame)
    if array.dtype != np.uint8:
        raise ValueError(f"camera frame dtype is {array.dtype}, expected uint8")
    return array.copy()
