#!/usr/bin/env python3
"""Render one MuJoCo frame headlessly, then one Meta-World frame."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env, results_dir  # noqa: E402

_XML = """
<mujoco>
  <worldbody>
    <light pos="0 0 2"/>
    <geom name="floor" type="plane" size="1 1 0.1" rgba="0.8 0.8 0.8 1"/>
    <body pos="0 0 0.5">
      <joint type="free"/>
      <geom type="box" size="0.1 0.1 0.1" rgba="0.2 0.4 0.8 1"/>
    </body>
  </worldbody>
</mujoco>
"""


def _save_png(frame, path: Path) -> None:
    import numpy as np
    from PIL import Image

    array = np.asarray(frame)
    if array.dtype != np.uint8:
        raise TypeError(f"expected uint8 image, got {array.dtype}")
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"expected HxWx3 image, got {array.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)
    print(f"saved {path} shape={array.shape} dtype={array.dtype}")


def render_mujoco(path: Path) -> None:
    import mujoco

    model = mujoco.MjModel.from_xml_string(_XML)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=240, width=320)
    try:
        mujoco.mj_forward(model, data)
        renderer.update_scene(data)
        frame = renderer.render()
        _save_png(frame, path)
    finally:
        renderer.close()
        del data
        del model


def render_metaworld(path: Path) -> None:
    from lerobot.envs.metaworld import MetaworldEnv

    env = MetaworldEnv(task="push-wall-v3", obs_type="pixels", render_mode="rgb_array")
    try:
        observation, _info = env.reset(seed=1000)
        frame = observation["pixels"]
        _save_png(frame, path)
    finally:
        env.close()


def main() -> int:
    apply_default_env()
    print(f"MUJOCO_GL={os.environ.get('MUJOCO_GL')} PYOPENGL_PLATFORM={os.environ.get('PYOPENGL_PLATFORM')}")
    out = results_dir()
    render_mujoco(out / "render_test.png")
    render_metaworld(out / "metaworld_render_test.png")
    return 0


def _is_gl_failure(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(token in text for token in ("egl", "opengl", "glgeterror", "osmesa", "glew"))


if __name__ == "__main__":
    backend = os.environ.get("MUJOCO_GL", "egl")
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Rendering failed with MUJOCO_GL={backend}: {type(exc).__name__}: {exc}")
        if (
            backend == "egl"
            and _is_gl_failure(exc)
            and os.environ.get("ROBOT_MEMORY_RENDER_FALLBACK") != "1"
        ):
            print("Retrying with the osmesa backend. The NVIDIA driver is unchanged.")
            os.environ["MUJOCO_GL"] = "osmesa"
            os.environ["PYOPENGL_PLATFORM"] = "osmesa"
            os.environ["ROBOT_MEMORY_RENDER_FALLBACK"] = "1"
            os.execv(sys.executable, [sys.executable, *sys.argv])
        raise SystemExit(1) from exc
