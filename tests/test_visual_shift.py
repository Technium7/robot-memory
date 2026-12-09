"""Visual edits change the rendered image and leave the physics state alone."""

from __future__ import annotations

import numpy as np
from lerobot.envs.metaworld import MetaworldEnv

from robot_memory.visual_shift import (
    BACKGROUND_RGBA,
    PHYSICAL_MM,
    PersistentAppearance,
    SceneEditor,
    image_change,
    refresh_renderer,
    max_abs_diff,
    physics_signature,
    policy_frame,
    unseen_object_colors,
    visual_conditions,
)


def _open(task: str, seed: int):
    env = MetaworldEnv(task=task, obs_type="pixels_agent_pos", render_mode="rgb_array")
    env.reset(seed=seed)
    return env


def test_object_color_table_and_light_keep_physics_on_push_wall():
    env = _open("push-wall-v3", 50330)
    try:
        raw = env._env
        editor = SceneEditor(raw)
        before = physics_signature(raw)
        base = policy_frame(env)
        colors = unseen_object_colors(raw.model)
        assert [name for name, _rgba in colors] == ["cyan", "magenta", "orange"]
        for _name, rgba in colors:
            editor.paint_object(rgba)
            changed = policy_frame(env)
            stats = image_change(base, changed)
            assert stats["fraction_changed"] > 0.0
            assert stats["mean_abs"] > 0.0
            assert max_abs_diff(before, physics_signature(raw))["qpos"] == 0.0
            editor.restore()
            assert image_change(base, policy_frame(env))["mean_abs"] < 1e-4
        editor.paint_table(BACKGROUND_RGBA)
        table = image_change(base, policy_frame(env))
        assert table["fraction_changed"] > 0.05
        assert max_abs_diff(before, physics_signature(raw))["mass"] == 0.0
        assert max_abs_diff(before, physics_signature(raw))["friction"] == 0.0
        assert max_abs_diff(before, physics_signature(raw))["geom_size"] == 0.0
        assert max_abs_diff(before, physics_signature(raw))["cam_pos"] == 0.0
        editor.restore()
        editor.relight()
        light = image_change(base, policy_frame(env))
        assert light["fraction_changed"] > 0.05
        assert max_abs_diff(before, physics_signature(raw))["qpos"] == 0.0
        editor.restore()
        assert image_change(base, policy_frame(env))["mean_abs"] < 1e-4
    finally:
        env.close()


def test_dial_object_color_changes_pixels_without_moving_joints():
    env = _open("dial-turn-v3", 1)
    try:
        raw = env._env
        editor = SceneEditor(raw)
        before = physics_signature(raw)
        base = policy_frame(env)
        _name, rgba = unseen_object_colors(raw.model)[0]
        editor.paint_object(rgba)
        assert image_change(base, policy_frame(env))["fraction_changed"] > 0.0
        assert max_abs_diff(before, physics_signature(raw))["qpos"] == 0.0
        shift = editor.move_object(0.02)
        assert shift["feasible"] is True
        assert abs(shift["achieved_m"] - 0.02) < 1e-6
        assert shift["arm_qpos_max_abs"] == 0.0
        assert image_change(base, policy_frame(env))["fraction_changed"] > 0.0
        editor.restore()
        assert max_abs_diff(before, physics_signature(raw))["qpos"] == 0.0
    finally:
        env.close()


def test_physical_move_shifts_the_push_wall_puck_and_not_the_arm():
    env = _open("push-wall-v3", 50330)
    try:
        raw = env._env
        editor = SceneEditor(raw)
        before = physics_signature(raw)
        base = policy_frame(env)
        for millimeters in PHYSICAL_MM:
            shift = editor.move_object(millimeters / 1000.0)
            assert shift["feasible"] is True
            assert shift["kind"] == "free"
            assert abs(shift["achieved_m"] - millimeters / 1000.0) < 1e-4
            assert shift["arm_qpos_max_abs"] == 0.0
            assert image_change(base, policy_frame(env))["fraction_changed"] > 0.0
            assert max_abs_diff(before, physics_signature(raw))["mass"] == 0.0
            editor.restore()
            assert max_abs_diff(before, physics_signature(raw))["qpos"] == 0.0
    finally:
        env.close()


def test_drawer_slide_can_move_about_twenty_millimeters():
    env = _open("drawer-open-v3", 1)
    try:
        editor = SceneEditor(env._env)
        shift = editor.move_object(0.02)
        assert shift["feasible"] is True
        assert abs(shift["achieved_m"] - 0.02) < 1e-6
        assert shift["arm_qpos_max_abs"] == 0.0
    finally:
        env.close()


def test_persistent_appearance_survives_motion_and_does_not_compound():
    env = _open("push-wall-v3", 50330)
    try:
        raw = env._env
        assert visual_conditions(raw.model) == [
            "object_cyan",
            "object_magenta",
            "object_orange",
            "background",
            "lighting",
        ]
        base = policy_frame(env)
        qpos = np.asarray(raw.data.qpos).copy()
        edit = PersistentAppearance("lighting")
        changed = edit.apply(env)
        assert image_change(base, changed)["mean_abs"] > 0.02
        assert np.array_equal(qpos, np.asarray(raw.data.qpos))
        lights = np.asarray(raw.model.light_diffuse).copy()
        raw.data.qpos[0] = qpos[0] + 0.01
        again = edit.apply(env)
        assert np.allclose(lights, np.asarray(raw.model.light_diffuse))
        assert abs(float(raw.data.qpos[0]) - (float(qpos[0]) + 0.01)) < 1e-12
        assert image_change(changed, again)["mean_abs"] < 1e-4
        edit.condition = "object_cyan"
        painted = edit.apply(env)
        assert image_change(base, painted)["mean_abs"] > 0.02
        assert abs(float(raw.data.qpos[0]) - (float(qpos[0]) + 0.01)) < 1e-12
        assert np.allclose(raw.model.light_diffuse, edit._original["light_diffuse"])
        edit.condition = "background"
        table = edit.apply(env)
        assert image_change(base, table)["mean_abs"] > 0.02
        assert abs(float(raw.data.qpos[0]) - (float(qpos[0]) + 0.01)) < 1e-12
        visible = [
            geom_id
            for geom_id in range(int(raw.model.ngeom))
            if int(raw.model.geom_group[geom_id]) <= 2 and np.allclose(raw.model.geom_rgba[geom_id], BACKGROUND_RGBA)
        ]
        assert visible
        again = edit.apply(env)
        assert image_change(table, again)["mean_abs"] < 1e-4
        refresh_renderer(env)
        assert abs(float(raw.data.qpos[0]) - (float(qpos[0]) + 0.01)) < 1e-12
        restored = edit.apply(env)
        assert image_change(base, restored)["mean_abs"] > 0.02
    finally:
        env.close()
