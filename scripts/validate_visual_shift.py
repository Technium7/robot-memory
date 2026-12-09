#!/usr/bin/env python3
"""Save paired screenshots and state checks for the visual-shift edits.

Push-wall and dial-turn, one reset each. Object color, table color, and
lighting must change the camera SmolVLA reads and leave joints, mass,
friction, collision size, and camera pose alone. A 20 mm object translation
is checked the same way. One push-wall frame is also encoded with the frozen
SmolVLA prefix so the changed pixels are the ones the policy consumes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.visual_shift import (  # noqa: E402
    BACKGROUND_RGBA,
    SceneEditor,
    image_change,
    max_abs_diff,
    physics_signature,
    policy_frame,
    unseen_object_colors,
)

TASKS = ("push-wall-v3", "dial-turn-v3")
POLICY = "lerobot/smolvla_metaworld"


def _output() -> Path:
    return results_dir() / "general_task_benchmark" / "visual_shift" / "validation"


def _check(editor: SceneEditor, before: dict, base, frame, name: str) -> dict:
    change = image_change(base, frame)
    physics = max_abs_diff(before, physics_signature(editor.raw))
    if change["mean_abs"] < 0.02:
        raise SystemExit(f"{name} did not change the policy camera: {change}")
    for key in ("mass", "friction", "geom_size", "cam_pos"):
        if physics[key] != 0.0:
            raise SystemExit(f"{name} changed {key} by {physics[key]}")
    return {"image": change, "physics_max_abs": physics}


def main() -> int:
    import numpy as np
    import torch
    from PIL import Image

    from robot_memory.kv_cache import pooled_prefix_output
    from robot_memory.linear_projections import apply_pca, load_pca
    from robot_memory.policy_runtime import load_runtime, prepare_policy_batch, prefix_inputs_from_batch
    from robot_memory.scene import find_raw_env

    apply_default_env()
    out = _output()
    out.mkdir(parents=True, exist_ok=True)
    checks = []
    push_runtime = None
    encoded_frames: dict[str, np.ndarray] = {}
    encoded_agent = None
    encoded_description = None
    for task in TASKS:
        runtime = load_runtime(task, POLICY, "cuda" if torch.cuda.is_available() else "cpu")
        if task == "push-wall-v3":
            push_runtime = runtime
        runtime["policy"].eval()
        from lerobot.envs.utils import NEW_ROLLOUT_OPTION

        observation, _info = runtime["env"].reset(seed=[50330], options={NEW_ROLLOUT_OPTION: True})
        raw = find_raw_env(runtime["env"])
        editor = SceneEditor(raw)
        before = physics_signature(raw)
        base = np.asarray(observation["pixels"][0]).copy()
        rendered = policy_frame(runtime["env"])
        if image_change(base, rendered)["mean_abs"] > 1.0:
            raise SystemExit(f"{task} reset render does not match the policy observation")
        Image.fromarray(base).save(out / f"{task}_original.png")
        if task == "push-wall-v3":
            encoded_frames["base"] = base
            encoded_agent = np.asarray(observation["agent_pos"][0], dtype=np.float32)
            encoded_description = runtime["env"].call("task_description")[0]
        task_checks = {"task": task, "conditions": {}}
        for name, rgba in unseen_object_colors(raw.model):
            editor.paint_object(rgba)
            frame = policy_frame(runtime["env"])
            if task == "push-wall-v3" and name == "cyan":
                encoded_frames["cyan"] = frame.copy()
            task_checks["conditions"][f"object_{name}"] = _check(editor, before, base, frame, f"{task} {name}")
            task_checks["conditions"][f"object_{name}"]["qpos_max_abs"] = task_checks["conditions"][f"object_{name}"][
                "physics_max_abs"
            ]["qpos"]
            Image.fromarray(frame).save(out / f"{task}_object_{name}.png")
            editor.restore()
        editor.paint_table()
        frame = policy_frame(runtime["env"])
        task_checks["conditions"]["background"] = _check(editor, before, base, frame, f"{task} background")
        Image.fromarray(frame).save(out / f"{task}_background.png")
        editor.restore()
        editor.relight()
        frame = policy_frame(runtime["env"])
        task_checks["conditions"]["lighting"] = _check(editor, before, base, frame, f"{task} lighting")
        Image.fromarray(frame).save(out / f"{task}_lighting.png")
        editor.restore()
        shift = editor.move_object(0.02)
        frame = policy_frame(runtime["env"])
        if not shift["feasible"] or abs(shift["achieved_m"] - 0.02) > 1e-4:
            raise SystemExit(f"{task} 20 mm move failed: {shift}")
        if shift["arm_qpos_max_abs"] != 0.0:
            raise SystemExit(f"{task} object move changed the arm")
        task_checks["conditions"]["physical_20mm"] = _check(editor, before, base, frame, f"{task} 20mm")
        task_checks["conditions"]["physical_20mm"]["move"] = {
            key: shift[key] for key in ("kind", "achieved_m", "arm_qpos_max_abs", "body")
        }
        if task == "push-wall-v3":
            encoded_frames["physical_20mm"] = frame.copy()
        Image.fromarray(frame).save(out / f"{task}_physical_20mm.png")
        editor.restore()
        if image_change(base, policy_frame(runtime["env"]))["mean_abs"] > 1e-3:
            raise SystemExit(f"{task} did not restore the policy camera")
        checks.append(task_checks)
        runtime["env"].close()

    if encoded_agent is None or encoded_description is None or set(encoded_frames) != {"base", "cyan", "physical_20mm"}:
        raise SystemExit("push-wall frames were not captured for the policy encode")
    runtime = push_runtime
    agent = encoded_agent
    description = encoded_description
    pca = load_pca(
        results_dir() / "general_task_benchmark" / "holdout10_representation_ablation" / "projections" / "pca8.npz"
    )

    def encode(pixels: np.ndarray):
        batch = prepare_policy_batch(runtime, pixels[None], agent[None], description)
        images, img_masks, lang_tokens, lang_masks, state = prefix_inputs_from_batch(runtime["policy"], batch)
        with torch.inference_mode():
            _cache, _mask, pooled = pooled_prefix_output(
                runtime["policy"].model, images, img_masks, lang_tokens, lang_masks, state
            )
        hidden = pooled[0].detach().float().cpu()
        key = apply_pca(hidden, pca)[0].detach().float().cpu().numpy()
        hidden_np = hidden.numpy()
        return hidden_np, key

    hidden_a, key_a = encode(encoded_frames["base"])
    hidden_a2, key_a2 = encode(encoded_frames["base"])
    hidden_c, key_c = encode(encoded_frames["cyan"])
    hidden_m, key_m = encode(encoded_frames["physical_20mm"])

    def cosine(left, right) -> float:
        a = np.asarray(left, dtype=np.float64).reshape(-1)
        b = np.asarray(right, dtype=np.float64).reshape(-1)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    payload = {
        "tasks": checks,
        "background_rgba": list(BACKGROUND_RGBA),
        "policy_pixels": {
            "task": "push-wall-v3",
            "repeat_last_h_cosine": cosine(hidden_a, hidden_a2),
            "repeat_pca8_cosine": cosine(key_a, key_a2),
            "cyan_last_h_cosine": cosine(hidden_a, hidden_c),
            "cyan_pca8_cosine": cosine(key_a, key_c),
            "physical_20mm_last_h_cosine": cosine(hidden_a, hidden_m),
            "physical_20mm_pca8_cosine": cosine(key_a, key_m),
            "cyan_image": image_change(encoded_frames["base"], encoded_frames["cyan"]),
            "physical_20mm_image": image_change(encoded_frames["base"], encoded_frames["physical_20mm"]),
        },
    }
    path = out / "checks.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")
    pixels = payload["policy_pixels"]
    print(json.dumps(pixels, indent=2), flush=True)
    if pixels["repeat_pca8_cosine"] < 0.999:
        raise SystemExit("repeated encoding of the same frame is not stable")
    if pixels["cyan_image"]["mean_abs"] < 0.02 or pixels["physical_20mm_image"]["mean_abs"] < 0.02:
        raise SystemExit("the encoded frames are not the perturbed policy images")
    if pixels["cyan_pca8_cosine"] > 0.9999 and pixels["cyan_last_h_cosine"] > 0.9999:
        raise SystemExit("object recolor did not change the prefix or the PCA-8 key")
    print("VISUAL_SHIFT_VALIDATION_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
