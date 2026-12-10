"""Controlled visual edits and small object moves for Meta-World.

Visual edits change only renderer state: object color, the table material
color, or the lights. They do not change joint positions, mass, friction,
collision size, or camera pose. Object translation is a separate physical
control. It shifts the manipulated object's rendered body and geom positions
by the requested distance and, when the object has a free joint, that joint's
position as well. The arm joints stay where they are. A full forward pass is
not used, because it teleports some slide joints.
"""

from __future__ import annotations

from typing import Any

import numpy as np

UNSEEN_OBJECT_COLORS = (
    ("cyan", (0.0, 1.0, 1.0, 1.0)),
    ("magenta", (1.0, 0.0, 1.0, 1.0)),
    ("orange", (1.0, 0.5, 0.0, 1.0)),
)
RESERVE_OBJECT_COLORS = (
    ("yellow", (1.0, 1.0, 0.0, 1.0)),
    ("blue", (0.0, 0.0, 1.0, 1.0)),
    ("green", (0.0, 1.0, 0.0, 1.0)),
)
BACKGROUND_RGBA = (0.15, 0.35, 0.75, 1.0)
LIGHT_DIFFUSE_SCALE = 2.5
LIGHT_DIRECTION = (0.0, 0.2, -1.0)
PHYSICAL_MM = (5, 10, 20, 40)
ARM_JOINTS = 7

_ROBOT_JOINTS = {"r_close", "l_close"}


def image_change(before: np.ndarray, after: np.ndarray) -> dict[str, float]:
    delta = np.asarray(before, dtype=np.int16) - np.asarray(after, dtype=np.int16)
    return {
        "mean_abs": float(np.mean(np.abs(delta))),
        "fraction_changed": float(np.mean(np.any(delta != 0, axis=-1))),
    }


def policy_frame(env: Any) -> np.ndarray:
    """RGB image from the camera SmolVLA reads."""
    renderer = env.envs[0] if hasattr(env, "envs") else env
    return np.asarray(renderer.render()).copy()


def physics_signature(raw: Any) -> dict[str, np.ndarray]:
    model = raw.model
    data = raw.data
    return {
        "qpos": np.asarray(data.qpos, dtype=np.float64).copy(),
        "qvel": np.asarray(data.qvel, dtype=np.float64).copy(),
        "mass": np.asarray(model.body_mass, dtype=np.float64).copy(),
        "friction": np.asarray(model.geom_friction, dtype=np.float64).copy(),
        "geom_size": np.asarray(model.geom_size, dtype=np.float64).copy(),
        "cam_pos": np.asarray(model.cam_pos, dtype=np.float64).copy(),
    }


def max_abs_diff(left: dict[str, np.ndarray], right: dict[str, np.ndarray]) -> dict[str, float]:
    return {key: float(np.max(np.abs(left[key] - right[key]))) for key in left}


def _task_joints(model) -> list[int]:
    joints = []
    for index in range(int(model.njnt)):
        name = str(model.joint(index).name)
        if name.startswith("right_") or name in _ROBOT_JOINTS:
            continue
        joints.append(index)
    if not joints:
        raise RuntimeError("no manipulated-object joint")
    return joints


def object_body_ids(model) -> list[int]:
    """Bodies of the manipulated object, preferring a free joint over a slide or hinge."""
    joints = _task_joints(model)
    free = [index for index in joints if int(model.jnt_type[index]) == 0]
    roots = [int(model.jnt_bodyid[index]) for index in (free or joints[:1])]
    selected = set(roots)
    changed = True
    while changed:
        changed = False
        for body_id in range(int(model.nbody)):
            parent = int(model.body_parentid[body_id])
            if parent in selected and body_id not in selected:
                selected.add(body_id)
                changed = True
    return sorted(selected)


def object_geom_ids(model) -> list[int]:
    bodies = set(object_body_ids(model))
    return [index for index in range(int(model.ngeom)) if int(model.geom_bodyid[index]) in bodies]


def current_object_rgb(model) -> np.ndarray:
    geom_id = object_geom_ids(model)[0]
    return np.asarray(model.geom_rgba[geom_id, :3], dtype=np.float64).copy()


def unseen_object_colors(model) -> list[tuple[str, tuple[float, float, float, float]]]:
    """Three predefined colors that are not the object's current color."""
    current = current_object_rgb(model)
    chosen = []
    for name, rgba in (*UNSEEN_OBJECT_COLORS, *RESERVE_OBJECT_COLORS):
        if float(np.linalg.norm(current - np.asarray(rgba[:3]))) < 0.2:
            continue
        chosen.append((name, rgba))
        if len(chosen) == 3:
            return chosen
    raise RuntimeError(f"could not find three colors distinct from {current.tolist()}")


class SceneEditor:
    """Apply one visual or physical edit and put the simulator back."""

    def __init__(self, raw: Any) -> None:
        self.raw = raw
        self.model = raw.model
        self.data = raw.data
        self._saved: dict[str, np.ndarray] | None = None

    def _bind(self) -> None:
        """Follow a reset that replaced the MuJoCo model or data."""
        self.model = self.raw.model
        self.data = self.raw.data

    def _capture(self) -> None:
        if self._saved is not None:
            return
        model = self.model
        data = self.data
        self._saved = {
            "geom_rgba": np.asarray(model.geom_rgba).copy(),
            "geom_matid": np.asarray(model.geom_matid).copy(),
            "mat_rgba": np.asarray(model.mat_rgba).copy(),
            "light_diffuse": np.asarray(model.light_diffuse).copy(),
            "light_dir": np.asarray(model.light_dir).copy(),
            "qpos": np.asarray(data.qpos).copy(),
            "qvel": np.asarray(data.qvel).copy(),
            "xpos": np.asarray(data.xpos).copy(),
            "geom_xpos": np.asarray(data.geom_xpos).copy(),
        }

    def restore(self) -> None:
        self._bind()
        if self._saved is None:
            return
        saved = self._saved
        self.model.geom_rgba[:] = saved["geom_rgba"]
        self.model.geom_matid[:] = saved["geom_matid"]
        self.model.mat_rgba[:] = saved["mat_rgba"]
        self.model.light_diffuse[:] = saved["light_diffuse"]
        self.model.light_dir[:] = saved["light_dir"]
        self.data.qpos[:] = saved["qpos"]
        self.data.qvel[:] = saved["qvel"]
        self.data.xpos[:] = saved["xpos"]
        self.data.geom_xpos[:] = saved["geom_xpos"]
        self._saved = None

    def paint_object(self, rgba: tuple[float, float, float, float]) -> list[int]:
        """Recolor the manipulated object without using a shared material."""
        self._bind()
        self.restore()
        self._capture()
        geom_ids = object_geom_ids(self.model)
        if not geom_ids:
            raise RuntimeError("manipulated object has no geoms")
        color = np.asarray(rgba, dtype=np.float32)
        for geom_id in geom_ids:
            self.model.geom_matid[geom_id] = -1
            self.model.geom_rgba[geom_id] = color
        return geom_ids

    def paint_table(self, rgba: tuple[float, float, float, float] = BACKGROUND_RGBA) -> list[str]:
        """Tint table materials. Collision size and friction stay as they are."""
        self._bind()
        self.restore()
        self._capture()
        names = []
        color = np.asarray(rgba, dtype=np.float32)
        for index in range(int(self.model.nmat)):
            name = str(self.model.mat(index).name)
            if "table" not in name:
                continue
            self.model.mat_rgba[index] = color
            names.append(name)
        if not names:
            raise RuntimeError("no table material")
        return names

    def relight(self) -> dict[str, list[float]]:
        """Brighter lights, with the first light aimed more from above."""
        self._bind()
        self.restore()
        self._capture()
        scaled = np.clip(np.asarray(self.model.light_diffuse) * LIGHT_DIFFUSE_SCALE, 0.0, 1.0)
        self.model.light_diffuse[:] = scaled
        direction = np.asarray(LIGHT_DIRECTION, dtype=np.float64)
        direction = direction / np.linalg.norm(direction)
        self.model.light_dir[0] = direction
        return {
            "diffuse_scale": LIGHT_DIFFUSE_SCALE,
            "direction": [float(value) for value in direction],
        }

    def move_object(self, distance_m: float) -> dict[str, Any]:
        """Translate the manipulated object by ``distance_m`` on the world x axis.

        Free-joint positions are updated too. Slide and hinge joints are left
        on their axes; a full forward pass would also teleport some of those
        bodies, so the rendered body and geom positions are translated instead.
        """
        self._bind()
        self.restore()
        self._capture()
        bodies = object_body_ids(self.model)
        geoms = object_geom_ids(self.model)
        if not bodies or not geoms:
            self.restore()
            return {"feasible": False, "kind": "missing", "achieved_m": 0.0}
        offset = np.array([float(distance_m), 0.0, 0.0], dtype=np.float64)
        joints = _task_joints(self.model)
        free = [index for index in joints if int(self.model.jnt_type[index]) == 0]
        kind = "free" if free else "rendered"
        for body_id in bodies:
            self.data.xpos[body_id] = self._saved["xpos"][body_id] + offset
        for geom_id in geoms:
            self.data.geom_xpos[geom_id] = self._saved["geom_xpos"][geom_id] + offset
        if free:
            address = int(self.model.jnt_qposadr[free[0]])
            self.data.qpos[address : address + 3] = self._saved["qpos"][address : address + 3] + offset
        arm = np.asarray(self._saved["qpos"][:ARM_JOINTS])
        arm_delta = float(np.max(np.abs(np.asarray(self.data.qpos[:ARM_JOINTS]) - arm)))
        moved = float(np.linalg.norm(np.asarray(self.data.xpos[bodies[0]]) - self._saved["xpos"][bodies[0]]))
        return {
            "feasible": True,
            "kind": kind,
            "achieved_m": moved,
            "arm_qpos_max_abs": arm_delta,
            "body": str(self.model.body(bodies[0]).name),
            "n_geoms": len(geoms),
        }


def appearance_snapshot(model) -> dict[str, np.ndarray]:
    """Renderer fields only. Joint positions are not included."""
    return {
        "geom_rgba": np.asarray(model.geom_rgba).copy(),
        "geom_matid": np.asarray(model.geom_matid).copy(),
        "mat_rgba": np.asarray(model.mat_rgba).copy(),
        "light_diffuse": np.asarray(model.light_diffuse).copy(),
        "light_dir": np.asarray(model.light_dir).copy(),
    }


def write_appearance(model, saved: dict[str, np.ndarray]) -> None:
    model.geom_rgba[:] = saved["geom_rgba"]
    model.geom_matid[:] = saved["geom_matid"]
    model.mat_rgba[:] = saved["mat_rgba"]
    model.light_diffuse[:] = saved["light_diffuse"]
    model.light_dir[:] = saved["light_dir"]


def refresh_renderer(env: Any) -> None:
    """Drop the offscreen GL context so the next frame allocates a new one.

    A long Meta-World run can keep returning the previous image. Closing the
    viewer at each episode reset avoids that without touching the physics.
    """
    from robot_memory.scene import find_raw_env

    raw = find_raw_env(env)
    renderer = getattr(raw, "mujoco_renderer", None)
    if renderer is None:
        return
    renderer.close()
    viewers = getattr(renderer, "_viewers", None)
    if isinstance(viewers, dict):
        viewers.clear()


def visual_conditions(model) -> list[str]:
    """Three unseen object colors, then table color and lighting."""
    return [f"object_{name}" for name, _rgba in unseen_object_colors(model)] + ["background", "lighting"]


class PersistentAppearance:
    """Keep one visual condition on for a whole episode.

    ``SceneEditor`` restores joint positions, so it cannot be reapplied after
    the robot has moved. This writes only materials and lights, from the
    appearance captured on the first call. Later calls put that appearance
    back and write the edit again, so a second call does not compound the
    light and a reset that keeps the painted model does not leak into the
    next episode.
    """

    def __init__(self, condition: str) -> None:
        self.condition = condition
        self._original: dict[str, np.ndarray] | None = None

    def apply(self, env: Any) -> np.ndarray:
        from robot_memory.scene import find_raw_env

        raw = find_raw_env(env)
        if self._original is None:
            self._original = appearance_snapshot(raw.model)
        else:
            write_appearance(raw.model, self._original)
        if self.condition != "original":
            self._edit(raw.model)
        return policy_frame(env)

    def _edit(self, model) -> None:
        if self.condition.startswith("object_"):
            name = self.condition.split("_", 1)[1]
            colors = dict(unseen_object_colors(model))
            if name not in colors:
                raise RuntimeError(f"{name} is not an unseen color of the current object")
            color = np.asarray(colors[name], dtype=np.float32)
            for geom_id in object_geom_ids(model):
                model.geom_matid[geom_id] = -1
                model.geom_rgba[geom_id] = color
            return
        if self.condition == "background":
            # Material colors can stop reaching the camera after a long run.
            # The visible table geoms get the color directly, which is the
            # path that keeps working for object recoloring.
            found = False
            color = np.asarray(BACKGROUND_RGBA, dtype=np.float32)
            for index in range(int(model.nmat)):
                if "table" not in str(model.mat(index).name):
                    continue
                model.mat_rgba[index] = color
                found = True
            for geom_id in range(int(model.ngeom)):
                if int(model.geom_group[geom_id]) > 2:
                    continue
                material = int(model.geom_matid[geom_id])
                if material < 0 or "table" not in str(model.mat(material).name):
                    continue
                model.geom_matid[geom_id] = -1
                model.geom_rgba[geom_id] = color
                found = True
            if not found:
                raise RuntimeError("no table material")
            return
        if self.condition == "lighting":
            if self._original is None:
                raise RuntimeError("lighting edit has no original appearance")
            model.light_diffuse[:] = np.clip(self._original["light_diffuse"] * LIGHT_DIFFUSE_SCALE, 0.0, 1.0)
            direction = np.asarray(LIGHT_DIRECTION, dtype=np.float64)
            model.light_dir[0] = direction / np.linalg.norm(direction)
            return
        raise RuntimeError(f"unknown visual condition {self.condition}")


def replace_pixels(observation: dict, frame: np.ndarray) -> dict:
    """Return a copy of ``observation`` whose first camera frame is ``frame``."""
    updated = dict(observation)
    pixels = np.array(observation["pixels"], copy=True)
    pixels[0] = frame
    updated["pixels"] = pixels
    return updated
