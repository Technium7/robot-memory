#!/usr/bin/env python3
"""One replan: does changing only the object color change PCA-8 retrieval?

Resets one held-out episode, renders it, then sets ``objGeom`` to a distant
RGB color and renders again. Pose, task, and seed stay put. Both frames go
through the frozen SmolVLA prefix, the existing PCA-8 fit, and cosine top-3
against the published E50 bank. Nothing is written under the published
result trees.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env, results_dir  # noqa: E402

TASK = "push-wall-v3"
POLICY = "lerobot/smolvla_metaworld"
PALETTE = (
    (1.0, 0.0, 0.0, 1.0),
    (0.0, 1.0, 0.0, 1.0),
    (0.0, 0.0, 1.0, 1.0),
    (1.0, 1.0, 0.0, 1.0),
    (1.0, 0.0, 1.0, 1.0),
    (0.0, 1.0, 1.0, 1.0),
)


def _output() -> Path:
    return results_dir() / "color_probe" / "pca8_object_color"


def _episode(task: str) -> tuple[str, int]:
    from robot_memory.manifest import load_manifest
    from robot_memory.tasks import dataset_dir_for

    manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
    episode_id = str(manifest["roles"]["online_eval"][0])
    seed = int(manifest["episodes"][episode_id]["seed"])
    return episode_id, seed


def _distant_rgba(current) -> list[float]:
    import numpy as np

    rgb = np.asarray(current[:3], dtype=np.float64)
    best = max(PALETTE, key=lambda color: float(np.linalg.norm(rgb - np.asarray(color[:3]))))
    return [float(value) for value in best]


def _recolor(raw, rgba: list[float]) -> dict:
    import numpy as np

    model = raw.model
    geom_id = int(model.geom("objGeom").id)
    before = np.asarray(model.geom_rgba[geom_id], dtype=np.float64).copy()
    model.geom_rgba[geom_id] = np.asarray(rgba, dtype=np.float32)
    material = int(model.geom_matid[geom_id])
    material_before = None
    if material >= 0:
        material_before = np.asarray(model.mat_rgba[material], dtype=np.float64).copy()
        model.mat_rgba[material] = np.asarray(rgba, dtype=np.float32)
    return {
        "geom": "objGeom",
        "geom_id": geom_id,
        "rgba_before": [float(value) for value in before],
        "rgba_after": list(rgba),
        "material_id": material,
        "material_rgba_before": None if material_before is None else [float(value) for value in material_before],
    }


def _scene(raw) -> dict:
    import numpy as np

    from robot_memory.scene import snapshot_raw_env

    geom = raw.data.geom("objGeom")
    return {
        "qpos": np.asarray(raw.data.qpos, dtype=np.float64).copy(),
        "qvel": np.asarray(raw.data.qvel, dtype=np.float64).copy(),
        "obj_xpos": np.asarray(geom.xpos, dtype=np.float64).copy(),
        "fields": snapshot_raw_env(raw),
    }


def _max_abs(left, right) -> float:
    import numpy as np

    return float(np.max(np.abs(np.asarray(left) - np.asarray(right))))


def _encode(runtime, observation, seed: int):
    import numpy as np
    import torch
    from lerobot.envs.utils import preprocess_observation
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    from robot_memory.kv_cache import pooled_prefix_output
    from robot_memory.linear_projections import apply_pca

    batch = preprocess_observation(observation)
    batch["task"] = list(runtime["env"].call("task_description"))
    batch = runtime["env_preprocessor"](batch)
    batch = runtime["preprocessor"](batch)
    policy = runtime["policy"]
    images, img_masks = policy.prepare_images(batch)
    state = policy.prepare_state(batch)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    with torch.inference_mode():
        _cache, _mask, pooled = pooled_prefix_output(
            policy.model,
            images,
            img_masks,
            batch[OBS_LANGUAGE_TOKENS],
            batch[OBS_LANGUAGE_ATTENTION_MASK],
            state,
        )
    hidden = pooled[0].detach().float().cpu()
    key = apply_pca(hidden, runtime["pca"])[0].detach().float().cpu()
    return hidden.numpy(), key.numpy()


def _top3(runtime, key) -> list[dict]:
    import torch

    from robot_memory.retrieved_steering import CosineRetriever

    bank = runtime["bank"]
    retriever = CosineRetriever(
        bank["z"],
        bank["action_chunk"],
        episode_ids=[str(value) for value in bank["episode_id"]],
        task_ids=[str(value) for value in bank["task_id"]],
        timesteps=[int(value) for value in bank["timestep"].tolist()],
        allowed_tasks=None,
        center_mean=None,
        top_k=1,
        mode="top1",
    )
    indices, scores = retriever.rank(torch.as_tensor(key), 3)
    rows = []
    for rank, (index, score) in enumerate(zip(indices.tolist(), scores.tolist(), strict=True), start=1):
        rows.append(
            {
                "rank": rank,
                "row": int(index),
                "episode_id": str(bank["episode_id"][index]),
                "timestep": int(bank["timestep"][index]),
                "task_id": str(bank["task_id"][index]),
                "cosine": float(score),
            }
        )
    return rows


def _cosine(left, right) -> float:
    import numpy as np

    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def _neighbors(rows: list[dict]) -> list[list]:
    return [[row["episode_id"], row["timestep"]] for row in rows]


def main() -> None:
    import numpy as np
    import torch
    from PIL import Image

    from robot_memory.linear_projections import load_pca
    from robot_memory.memory_bank import load_bank
    from robot_memory.policy_runtime import load_runtime
    from robot_memory.scene import find_raw_env

    apply_default_env()
    torch.backends.cudnn.benchmark = False
    episode_id, seed = _episode(TASK)
    root = results_dir() / "general_task_benchmark" / "holdout10_representation_ablation"
    pca_path = root / "projections" / "pca8.npz"
    bank_path = root / "banks" / "pca8" / f"{TASK}_e50.npz"
    if not pca_path.is_file() or not bank_path.is_file():
        raise SystemExit(f"missing published PCA or bank: {pca_path} {bank_path}")

    runtime = load_runtime(TASK, POLICY, "cuda" if torch.cuda.is_available() else "cpu")
    runtime["policy"].eval()
    runtime["pca"] = load_pca(pca_path)
    runtime["bank"] = load_bank(bank_path)
    if int(runtime["pca"]["n_components"]) != 8:
        raise SystemExit(f"expected the 8-D fit, got {runtime['pca']['n_components']}")

    from lerobot.envs.utils import NEW_ROLLOUT_OPTION

    runtime["policy"].reset()
    runtime["preprocessor"].reset()
    observation, _info = runtime["env"].reset(seed=[seed], options={NEW_ROLLOUT_OPTION: True})
    raw = find_raw_env(runtime["env"])
    before = _scene(raw)
    color = _recolor(raw, _distant_rgba(raw.model.geom_rgba[int(raw.model.geom("objGeom").id)]))
    after = _scene(raw)
    image = np.asarray(runtime["env"].envs[0].render()).copy()
    rendered = _scene(raw)
    if image.shape != observation["pixels"].shape[1:]:
        raise SystemExit(f"render {image.shape} does not match the reset frame {observation['pixels'].shape}")

    original_pixels = np.asarray(observation["pixels"][0]).copy()
    recolored = {key: np.array(value, copy=True) for key, value in observation.items()}
    recolored["pixels"] = observation["pixels"].copy()
    recolored["pixels"][0] = image

    hidden_a, key_a = _encode(runtime, observation, seed)
    hidden_a2, key_a2 = _encode(runtime, observation, seed)
    hidden_b, key_b = _encode(runtime, recolored, seed)
    top_a = _top3(runtime, key_a)
    top_b = _top3(runtime, key_b)
    set_a = {tuple(pair) for pair in _neighbors(top_a)}
    set_b = {tuple(pair) for pair in _neighbors(top_b)}
    changed = original_pixels.astype(np.int16) - image.astype(np.int16)

    out = _output()
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(original_pixels).save(out / f"{TASK}_original.png")
    Image.fromarray(image).save(out / f"{TASK}_recolored.png")
    payload = {
        "task": TASK,
        "episode_id": episode_id,
        "seed": seed,
        "policy": POLICY,
        "pca": str(pca_path),
        "bank": str(bank_path),
        "n_bank_windows": int(runtime["bank"]["z"].shape[0]),
        "replan": "first frame after reset; cosine top-3, no flow step",
        "color": color,
        "pose_unchanged": {
            "qpos_max_abs": _max_abs(before["qpos"], rendered["qpos"]),
            "qvel_max_abs": _max_abs(before["qvel"], rendered["qvel"]),
            "obj_xpos_max_abs": _max_abs(before["obj_xpos"], rendered["obj_xpos"]),
            "fields_before": before["fields"],
            "fields_after": rendered["fields"],
        },
        "image": {
            "shape": list(image.shape),
            "mean_abs_diff": float(np.mean(np.abs(changed))),
            "fraction_pixels_changed": float(np.mean(np.any(changed != 0, axis=-1))),
            "original_mean_rgb": [float(value) for value in original_pixels.mean(axis=(0, 1))],
            "recolored_mean_rgb": [float(value) for value in image.mean(axis=(0, 1))],
        },
        "last_h_cosine": _cosine(hidden_a, hidden_b),
        "last_h_repeat_cosine": _cosine(hidden_a, hidden_a2),
        "pca8_key_cosine": _cosine(key_a, key_b),
        "pca8_key_repeat_cosine": _cosine(key_a, key_a2),
        "pca8_key_original": [float(value) for value in key_a],
        "pca8_key_recolored": [float(value) for value in key_b],
        "top3_original": top_a,
        "top3_recolored": top_b,
        "neighbor_set_changed": set_a != set_b,
        "neighbor_order_changed": _neighbors(top_a) != _neighbors(top_b),
        "qpos_drift_during_recolor": _max_abs(before["qpos"], after["qpos"]),
    }
    path = out / f"{TASK}.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        json.dumps(
            {
                "log": str(path),
                "color": color["rgba_before"][:3],
                "recolored": color["rgba_after"][:3],
                "last_h_cosine": payload["last_h_cosine"],
                "pca8_key_cosine": payload["pca8_key_cosine"],
                "neighbor_set_changed": payload["neighbor_set_changed"],
                "qpos_max_abs": payload["pose_unchanged"]["qpos_max_abs"],
                "mean_abs_diff": payload["image"]["mean_abs_diff"],
            },
            indent=2,
        ),
        flush=True,
    )
    runtime["env"].close()


if __name__ == "__main__":
    main()
