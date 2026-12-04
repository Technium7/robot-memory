"""Save and restore a Meta-World simulator without touching the live rollout.

The expert chunk used for oracle retrieval is rolled out on this snapshot and
the snapshot is put back before the live environment steps. The scripted
policies read only the current observation, so the expert object itself has
no state to restore.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from robot_memory.scene import find_raw_env


def _state_spec():
    import mujoco

    spec = int(mujoco.mjtState.mjSTATE_PHYSICS)
    for name in (
        "mjSTATE_WARMSTART",
        "mjSTATE_CTRL",
        "mjSTATE_MOCAP_POS",
        "mjSTATE_MOCAP_QUAT",
        "mjSTATE_PLUGIN",
    ):
        flag = getattr(mujoco.mjtState, name, None)
        if flag is not None:
            spec |= int(flag)
    return spec


def capture_env_state(raw_env: Any) -> dict[str, Any]:
    """Copy physics, mocap, task counters, and the numpy random state."""
    import mujoco

    model = raw_env.model
    data = raw_env.data
    spec = _state_spec()
    size = int(mujoco.mj_stateSize(model, spec))
    physics = np.empty(size, dtype=np.float64)
    mujoco.mj_getState(model, data, physics, spec)
    last_obs = getattr(raw_env, "_last_stable_obs", None)
    prev_obs = getattr(raw_env, "_prev_obs", None)
    eq_data = None if model.eq_data is None else np.array(model.eq_data, copy=True)
    return {
        "spec": spec,
        "physics": physics.copy(),
        "time": float(data.time),
        "curr_path_length": int(getattr(raw_env, "curr_path_length", 0)),
        "did_see_sim_exception": bool(getattr(raw_env, "_did_see_sim_exception", False)),
        "last_stable_obs": None if last_obs is None else np.array(last_obs, copy=True),
        "prev_obs": None if prev_obs is None else np.array(prev_obs, copy=True),
        "eq_data": eq_data,
        "np_random_state": raw_env.np_random.bit_generator.state,
    }


def restore_env_state(raw_env: Any, token: dict[str, Any]) -> None:
    """Put ``raw_env`` back to a token from ``capture_env_state``."""
    import mujoco

    spec = int(token["spec"])
    physics = np.asarray(token["physics"], dtype=np.float64)
    mujoco.mj_setState(raw_env.model, raw_env.data, physics, spec)
    raw_env.data.time = float(token["time"])
    if token["eq_data"] is not None and raw_env.model.eq_data is not None:
        raw_env.model.eq_data[:] = token["eq_data"]
    raw_env.curr_path_length = int(token["curr_path_length"])
    raw_env._did_see_sim_exception = bool(token["did_see_sim_exception"])
    raw_env._last_stable_obs = None if token["last_stable_obs"] is None else np.array(token["last_stable_obs"], copy=True)
    if token["prev_obs"] is not None:
        raw_env._prev_obs = np.array(token["prev_obs"], copy=True)
    raw_env.np_random.bit_generator.state = token["np_random_state"]
    mujoco.mj_forward(raw_env.model, raw_env.data)


def expert_action_chunk(
    raw_env: Any,
    expert: Any,
    n_steps: int,
    *,
    representation: str = "raw",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Roll ``expert`` for ``n_steps`` and restore ``raw_env``.

    The returned array is ``(n_steps, 4)`` environment commands. ``raw`` keeps
    the scripted command that older banks stored. ``clipped`` steps and returns
    the action-space-bounded command. The environment is restored either way.
    """
    if n_steps < 1:
        raise ValueError(f"n_steps must be positive, got {n_steps}")
    if representation not in {"raw", "clipped"}:
        raise ValueError(f"representation must be raw or clipped, got {representation!r}")
    from robot_memory.action_clip import clip_environment_commands

    token = capture_env_state(raw_env)
    actions: list[np.ndarray] = []
    info: dict[str, Any] = {
        "complete": True,
        "n_steps": n_steps,
        "error": None,
        "representation": representation,
    }
    try:
        for _step in range(int(n_steps)):
            observation = np.asarray(raw_env._get_obs(), dtype=np.float64)
            action = np.asarray(expert.get_action(observation), dtype=np.float32).reshape(-1)
            if action.shape[0] < 4:
                raise RuntimeError(f"expert action has shape {action.shape}")
            raw_command = action[:4].copy()
            executed = raw_command if representation == "raw" else clip_environment_commands(raw_command)
            actions.append(np.array(executed, dtype=np.float32, copy=True))
            raw_env.step(np.array(executed, dtype=np.float32, copy=True))
    except Exception as exc:  # noqa: BLE001 - the caller needs the failure mode, then a restored env
        info["complete"] = False
        info["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        restore_env_state(raw_env, token)
    info["n_steps"] = len(actions)
    if not actions:
        return np.zeros((0, 4), dtype=np.float32), info
    return np.stack(actions, axis=0), info


def live_raw_env(env: Any) -> Any:
    """Resolve the Sawyer env held by a LeRobot or Meta-World wrapper."""
    if hasattr(env, "_get_obs") and hasattr(env, "data") and hasattr(env, "model"):
        return env
    return find_raw_env(env)
