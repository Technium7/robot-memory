#!/usr/bin/env python3
"""Representation sensitivity on the ten held-out tasks.

About 200 frames from successful trajectories, spread across each episode.
Each frame is paired with the same robot pose and a changed appearance, or
with the manipulated object translated by 5, 10, 20, or 40 mm. PCA-8, PCA-64,
and the 960-D prefix are compared. The PCA fits are the published ones.
"""

from __future__ import annotations

import argparse
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.features import load_episode_arrays  # noqa: E402
from robot_memory.general_benchmark import append_unique_jsonl, read_jsonl  # noqa: E402
from robot_memory.linear_projections import load_pca  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.memory_bank import load_bank, pooled_last_h_matrix  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.policy_runtime import (  # noqa: E402
    action_norm_signature,
    load_runtime,
    prepare_policy_batch,
    prefix_inputs_from_batch,
)
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from robot_memory.visual_shift import (  # noqa: E402
    PHYSICAL_MM,
    SceneEditor,
    image_change,
    policy_frame,
    unseen_object_colors,
)
from eval_ema_holdout10_one_memory import _held_out  # noqa: E402

POLICY = "lerobot/smolvla_metaworld"
N_OBSERVATIONS = 200
N_STAGES = 10
ACTION_STEPS = 20
REPRESENTATIONS = ("pca8", "pca64", "full960")


def _output() -> Path:
    return results_dir() / "general_task_benchmark" / "visual_shift" / "sensitivity"


def _projection_dir() -> Path:
    return results_dir() / "general_task_benchmark" / "holdout10_representation_ablation" / "projections"


def _sample_plan(manifest: dict, limit: int) -> list[tuple[str, int]]:
    plan = []
    for role in ("retrieval_test", "compressor_val"):
        for episode_id in manifest["roles"][role]:
            record = manifest["episodes"][episode_id]
            if not record.get("success", False):
                continue
            n_steps = int(record["n_steps"])
            if n_steps < 2:
                continue
            import numpy as np

            stages = np.linspace(0, n_steps - 1, N_STAGES, dtype=int)
            for timestep in dict.fromkeys(int(value) for value in stages.tolist()):
                plan.append((episode_id, timestep))
                if len(plan) >= limit:
                    return plan
    if len(plan) < limit:
        raise SystemExit(f"only {len(plan)} successful frames, need about {limit}")
    return plan


def _centered_pca(hidden, projection):
    import numpy as np

    rows = np.asarray(hidden, dtype=np.float32).reshape(-1, int(projection["hidden_dim"]))
    mean = np.asarray(projection["mean"], dtype=np.float32)
    components = np.asarray(projection["components"], dtype=np.float32)
    return (rows - mean) @ components.T


def _normalize(rows):
    import numpy as np

    values = np.asarray(rows, dtype=np.float32)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    norm = np.linalg.norm(values, axis=-1, keepdims=True)
    return values / np.clip(norm, 1e-8, None)


def _rank_metrics(original_key, perturbed_key, bank_keys) -> dict:
    import numpy as np

    original = _normalize(original_key)[0]
    perturbed = _normalize(perturbed_key)[0]
    original_scores = bank_keys @ original
    perturbed_scores = bank_keys @ perturbed
    original_order = np.argsort(-original_scores)
    perturbed_order = np.argsort(-perturbed_scores)
    neighbor = int(original_order[0])
    rank = int(np.where(perturbed_order == neighbor)[0][0]) + 1

    def overlap(k: int) -> float:
        return len(set(original_order[:k].tolist()) & set(perturbed_order[:k].tolist())) / k

    def margin(scores, order) -> float:
        return float(scores[order[0]] - scores[order[1]])

    return {
        "top1_agree": int(neighbor == int(perturbed_order[0])),
        "top3_overlap": overlap(3),
        "top10_overlap": overlap(10),
        "original_neighbor_rank": rank,
        "margin_original": margin(original_scores, original_order),
        "margin_perturbed": margin(perturbed_scores, perturbed_order),
        "original_index": neighbor,
        "perturbed_index": int(perturbed_order[0]),
    }


def _action_delta(left, right) -> dict[str, float]:
    import numpy as np

    delta = np.abs(np.asarray(left)[:ACTION_STEPS, :4] - np.asarray(right)[:ACTION_STEPS, :4])
    return {
        "translation_mean_abs": float(delta[:, :3].mean()),
        "gripper_mean_abs": float(delta[:, 3].mean()),
    }


def _env_action(chunk, mean, std):
    import numpy as np

    values = np.asarray(chunk, dtype=np.float32)
    return values[..., :4] * std + mean


def _memory(task: str, projections: dict) -> dict:
    import numpy as np

    bank_path = (
        results_dir()
        / "general_task_benchmark"
        / "holdout10_representation_ablation"
        / "banks"
        / "pca8"
        / f"{task}_e50.npz"
    )
    bank = load_bank(bank_path)
    dataset = dataset_dir_for(task)
    episode_ids = list(dict.fromkeys(str(value) for value in bank["episode_id"]))
    episodes = {episode_id: load_episode_arrays(dataset, episode_id, "features_last_h") for episode_id in episode_ids}
    reference = {"episode_id": [str(value) for value in bank["episode_id"]], "timestep": np.asarray(bank["timestep"])}
    hidden = pooled_last_h_matrix(reference, episodes).numpy()
    pca8 = _centered_pca(hidden, projections["pca8"])
    stored = np.asarray(bank["z"].detach().cpu().numpy() if hasattr(bank["z"], "detach") else bank["z"])
    if pca8.shape != stored.shape or float(np.max(np.abs(_normalize(pca8) - stored))) > 1e-3:
        raise SystemExit(f"{task} PCA-8 bank does not match the frozen projection")
    actions = np.asarray(bank["action_chunk"].detach().cpu().numpy() if hasattr(bank["action_chunk"], "detach") else bank["action_chunk"])
    return {
        "raw": hidden,
        "pca8": pca8,
        "pca64": _centered_pca(hidden, projections["pca64"]),
        "full960": hidden,
        "actions": actions,
        "n": int(hidden.shape[0]),
    }


def _keys(memory: dict, name: str):
    rows = memory["pca8"] if name == "pca8" else memory["pca64"] if name == "pca64" else memory["full960"]
    return _normalize(rows)


def _for_each_frame(runtime, manifest, episode_id: str, timesteps: list[int], visit) -> None:
    """Replay expert actions and edit the live frame.

    Restoring an earlier qpos and then rendering calls a forward pass, which
    teleports some slide and hinge objects. Edits are applied to the current
    frame and undone before the next expert step.
    """
    import numpy as np
    from lerobot.envs.utils import NEW_ROLLOUT_OPTION

    from robot_memory.scene import find_raw_env

    record = manifest["episodes"][episode_id]
    actions = np.load(dataset_dir_for(runtime["task"]) / "episodes" / episode_id / "actions.npy")
    observation, _info = runtime["env"].reset(seed=[int(record["seed"])], options={NEW_ROLLOUT_OPTION: True})
    raw = find_raw_env(runtime["env"])
    editor = SceneEditor(raw)
    wanted = set(timesteps)
    seen = set()
    for timestep in range(int(record["n_steps"])):
        if timestep in wanted:
            pixels = np.asarray(observation["pixels"][0]).copy()
            agent_pos = np.asarray(observation["agent_pos"][0], dtype=np.float32).copy()
            visit(timestep, pixels, agent_pos, raw, editor)
            editor.restore()
            restored = image_change(pixels, policy_frame(runtime["env"]))["mean_abs"]
            if restored > 0.05:
                raise SystemExit(f"{episode_id} t={timestep} edit did not return to the expert image ({restored})")
            seen.add(timestep)
            if seen == wanted:
                return
        action = np.asarray(actions[timestep], dtype=np.float32).reshape(1, -1)
        observation, _reward, _terminated, _truncated, _info = runtime["env"].step(action)
    missing = sorted(wanted - seen)
    if missing:
        raise SystemExit(f"{episode_id} replay missed {missing}")


def _encode_and_act(runtime, pixels, agent_pos, description: str, noise):
    import torch

    from robot_memory.kv_cache import pooled_prefix_output

    batch = prepare_policy_batch(runtime, pixels[None], agent_pos[None], description)
    images, img_masks, lang_tokens, lang_masks, state = prefix_inputs_from_batch(runtime["policy"], batch)
    with torch.inference_mode():
        _cache, _mask, pooled = pooled_prefix_output(
            runtime["policy"].model, images, img_masks, lang_tokens, lang_masks, state
        )
        actions = runtime["policy"].predict_action_chunk(batch, noise=noise.clone())
    hidden = pooled[0].detach().float().cpu().numpy()
    if hidden.shape != (960,):
        raise RuntimeError(f"pooled prefix shape {hidden.shape} is not 960")
    return hidden, actions[0].detach().float().cpu().numpy()


def _conditions(editor: SceneEditor, raw) -> list[tuple[str, str]]:
    rows = [(f"object_{name}", "visual") for name, _rgba in unseen_object_colors(raw.model)]
    rows.append(("background", "visual"))
    rows.append(("lighting", "visual"))
    for millimeters in PHYSICAL_MM:
        rows.append((f"physical_{millimeters}mm", "physical"))
    return rows


def _apply(editor: SceneEditor, raw, condition: str) -> dict:
    if condition.startswith("object_"):
        name = condition.split("_", 1)[1]
        colors = dict(unseen_object_colors(raw.model))
        editor.paint_object(colors[name])
        return {}
    if condition == "background":
        editor.paint_table()
        return {}
    if condition == "lighting":
        return editor.relight()
    millimeters = int(condition.split("_")[1].replace("mm", ""))
    return editor.move_object(millimeters / 1000.0)


def _read_rows(path: Path) -> list[dict]:
    import json

    try:
        return read_jsonl(path)
    except json.JSONDecodeError:
        lines = [line for line in path.read_text().splitlines() if line.strip()]
        path.write_text("\n".join(lines[:-1]) + ("\n" if len(lines) > 1 else ""))
        return read_jsonl(path)


def _acquire_lock() -> None:
    import os

    lock = _output() / "run.lock"
    _output().mkdir(parents=True, exist_ok=True)
    if lock.exists():
        text = lock.read_text().strip()
        pid = int(text) if text.isdigit() else None
        if pid is not None:
            try:
                os.kill(pid, 0)
            except OSError:
                pid = None
            else:
                raise SystemExit(f"visual sensitivity is already running as pid {pid}")
    lock.write_text(str(os.getpid()))


def _release_lock() -> None:
    import os

    lock = _output() / "run.lock"
    if lock.exists() and lock.read_text().strip() == str(os.getpid()):
        lock.unlink()


def evaluate(tasks: list[str], device: str, limit: int) -> None:
    import numpy as np
    import torch

    projections = {
        "pca8": load_pca(_projection_dir() / "pca8.npz"),
        "pca64": load_pca(_projection_dir() / "pca64.npz"),
    }
    if int(projections["pca8"]["n_components"]) != 8 or int(projections["pca64"]["n_components"]) != 64:
        raise SystemExit("PCA widths are not the published 8 and 64")
    for task in tasks:
        manifest = load_manifest(dataset_dir_for(task) / "manifest.json")
        plan = _sample_plan(manifest, limit)
        by_episode: dict[str, list[int]] = {}
        for episode_id, timestep in plan:
            by_episode.setdefault(episode_id, []).append(timestep)
        log_path = _output() / f"{task}.jsonl"
        done = set()
        if log_path.exists():
            for row in _read_rows(log_path):
                done.add((row["episode_id"], int(row["timestep"]), row["representation"], row["condition"]))
        needed = len(plan) * len(REPRESENTATIONS) * (3 + 2 + len(PHYSICAL_MM))
        if len(done) >= needed:
            print(f"skip {task}", flush=True)
            continue
        memory = _memory(task, projections)
        runtime = load_runtime(task, POLICY, device)
        runtime["task"] = task
        runtime["policy"].eval()
        signature = action_norm_signature(runtime["normalizer"])
        mean = np.asarray(signature["mean"][:4], dtype=np.float32)
        std = np.asarray(signature["std"][:4], dtype=np.float32)
        description = None
        try:
            shared_actions = _env_action(memory["actions"], mean, std)
            for episode_id, timesteps in by_episode.items():
                episode_done = sum(1 for key in done if key[0] == episode_id)
                if episode_done >= len(timesteps) * len(REPRESENTATIONS) * (3 + 2 + len(PHYSICAL_MM)):
                    continue

                def visit(timestep, pixels, agent_pos, raw, editor, episode_id=episode_id):
                    nonlocal description
                    conditions = _conditions(editor, raw)
                    if all(
                        (episode_id, timestep, representation, condition) in done
                        for representation in REPRESENTATIONS
                        for condition, _kind in conditions
                    ):
                        return
                    if description is None:
                        description = runtime["env"].call("task_description")[0]
                    generator = torch.Generator(device="cpu")
                    generator.manual_seed(zlib.adler32(f"{episode_id}:{timestep}".encode()) & 0xFFFFFFFF)
                    noise = torch.randn(
                        1,
                        int(runtime["policy"].config.chunk_size),
                        int(runtime["policy"].config.max_action_dim),
                        generator=generator,
                    ).to(device)
                    hidden, actions = _encode_and_act(runtime, pixels, agent_pos, description, noise)
                    original_actions = _env_action(actions, mean, std)
                    views = {
                        "pca8": _centered_pca(hidden, projections["pca8"])[0],
                        "pca64": _centered_pca(hidden, projections["pca64"])[0],
                        "full960": hidden,
                    }
                    for condition, kind in conditions:
                        info = _apply(editor, raw, condition)
                        if kind == "physical" and not info.get("feasible", True):
                            editor.restore()
                            continue
                        perturbed = policy_frame(runtime["env"])
                        change = image_change(pixels, perturbed)
                        if kind == "visual" and change["mean_abs"] < 0.001:
                            editor.restore()
                            if condition.startswith("object_"):
                                print(
                                    f"skip {episode_id} t={timestep} {condition} not visible {change}",
                                    flush=True,
                                )
                                continue
                            raise SystemExit(
                                f"{episode_id} t={timestep} {condition} missed the policy camera: {change}"
                            )
                        if kind == "physical":
                            expected = int(condition.split("_")[1].replace("mm", "")) / 1000.0
                            if abs(float(info.get("achieved_m", -1.0)) - expected) > 1e-4:
                                raise SystemExit(f"{episode_id} t={timestep} {condition} move failed: {info}")
                            if float(info.get("arm_qpos_max_abs", 1.0)) > 1e-8:
                                raise SystemExit(f"{episode_id} t={timestep} {condition} moved the arm: {info}")
                        editor.restore()
                        other_hidden, other_actions = _encode_and_act(
                            runtime, perturbed, agent_pos, description, noise.to(runtime["policy"].config.device)
                        )
                        other_views = {
                            "pca8": _centered_pca(other_hidden, projections["pca8"])[0],
                            "pca64": _centered_pca(other_hidden, projections["pca64"])[0],
                            "full960": other_hidden,
                        }
                        other_env_actions = _env_action(other_actions, mean, std)
                        for representation in REPRESENTATIONS:
                            key = (episode_id, timestep, representation, condition)
                            if key in done:
                                continue
                            left = views[representation]
                            right = other_views[representation]
                            ranked = _rank_metrics(left, right, _keys(memory, representation))
                            retrieved = _action_delta(
                                shared_actions[ranked["original_index"]],
                                shared_actions[ranked["perturbed_index"]],
                            )
                            generated = _action_delta(original_actions, other_env_actions)
                            row = {
                                "task": task,
                                "episode_id": episode_id,
                                "timestep": timestep,
                                "representation": representation,
                                "condition": condition,
                                "kind": kind,
                                "cosine": float(np.dot(_normalize(left)[0], _normalize(right)[0])),
                                "euclidean": float(np.linalg.norm(np.asarray(left) - np.asarray(right))),
                                "top1_agree": ranked["top1_agree"],
                                "top3_overlap": ranked["top3_overlap"],
                                "top10_overlap": ranked["top10_overlap"],
                                "original_neighbor_rank": ranked["original_neighbor_rank"],
                                "margin_original": ranked["margin_original"],
                                "margin_perturbed": ranked["margin_perturbed"],
                                "retrieved_translation": retrieved["translation_mean_abs"],
                                "retrieved_gripper": retrieved["gripper_mean_abs"],
                                "generated_translation": generated["translation_mean_abs"],
                                "generated_gripper": generated["gripper_mean_abs"],
                                "n_memory_windows": memory["n"],
                            }
                            if kind == "physical":
                                row["achieved_m"] = info.get("achieved_m")
                                row["move_kind"] = info.get("kind")
                            row["row_id"] = f"{episode_id}:{timestep}:{representation}:{condition}"
                            append_unique_jsonl(log_path, row, "row_id")
                            done.add(key)
                        print(f"{task} {episode_id} t={timestep} {condition}", flush=True)

                _for_each_frame(runtime, manifest, episode_id, timesteps, visit)
        finally:
            runtime["env"].close()
        write_report(_held_out())


def write_report(tasks: list[str]) -> None:
    import numpy as np

    rows = []
    for task in tasks:
        path = _output() / f"{task}.jsonl"
        if path.exists():
            rows.extend(_read_rows(path))
    if not rows:
        return
    lines = [
        "# Visual and physical sensitivity",
        "",
        "Ten held-out tasks, about 200 frames from successful `retrieval_test` trajectories. "
        "PCA-8 and PCA-64 are the published fits. 960-D is the unnormalized pooled prefix. "
        "Cosine uses the L2-normalized vector. Euclidean distance is before that normalization. "
        "Memory is the nested expert-50 bank. Action differences are the mean absolute difference "
        "over the first 20 steps, split into xyz and gripper, after undoing action normalization. "
        "A free-joint object is moved in the joint and in the render. A slide or hinge object is "
        "translated in the render only, because a forward pass teleports some of those bodies.",
        "",
        "| Representation | Condition | Cosine | Euclidean | Top-1 | Top-3 | Top-10 | Rank | Retrieved xyz | Retrieved gripper | Generated xyz | Generated gripper |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    color_rows = [
        row for row in rows if str(row["condition"]).startswith("object_") and row["representation"] == "pca8"
    ]
    ratios = []
    for representation in REPRESENTATIONS:
        subset = [row for row in rows if row["representation"] == representation]
        conditions = []
        for row in subset:
            if row["condition"] not in conditions:
                conditions.append(row["condition"])
        for condition in conditions:
            chosen = [row for row in subset if row["condition"] == condition]
            if not chosen:
                continue
            lines.append(
                "| "
                + " | ".join(
                    [
                        representation,
                        condition,
                        f"{np.median([row['cosine'] for row in chosen]):.4f}",
                        f"{np.median([row['euclidean'] for row in chosen]):.4f}",
                        f"{np.mean([row['top1_agree'] for row in chosen]):.3f}",
                        f"{np.mean([row['top3_overlap'] for row in chosen]):.3f}",
                        f"{np.mean([row['top10_overlap'] for row in chosen]):.3f}",
                        f"{np.median([row['original_neighbor_rank'] for row in chosen]):.1f}",
                        f"{np.median([row['retrieved_translation'] for row in chosen]):.4f}",
                        f"{np.median([row['retrieved_gripper'] for row in chosen]):.4f}",
                        f"{np.median([row['generated_translation'] for row in chosen]):.4f}",
                        f"{np.median([row['generated_gripper'] for row in chosen]):.4f}",
                    ]
                )
                + " |"
            )
        visual = [
            row["euclidean"]
            for row in subset
            if row["kind"] == "visual"
        ]
        # ratio per frame: median visual distance / physical distance
        frames: dict[tuple, dict[str, list]] = {}
        for row in subset:
            key = (row["task"], row["episode_id"], row["timestep"])
            frames.setdefault(key, {"visual": [], "physical": {}})
            if row["kind"] == "visual":
                frames[key]["visual"].append(row["euclidean"])
            else:
                frames[key]["physical"][row["condition"]] = row["euclidean"]
        for millimeters in PHYSICAL_MM:
            condition = f"physical_{millimeters}mm"
            values = []
            for frame in frames.values():
                physical = frame["physical"].get(condition)
                if not frame["visual"] or physical is None or physical <= 1e-8:
                    continue
                values.append(float(np.median(frame["visual"])) / physical)
            if values:
                ratios.append((representation, millimeters, float(np.median(values)), len(values)))
    expected_colors = len({row["task"] for row in rows}) * N_OBSERVATIONS * 3
    if len(color_rows) < expected_colors:
        lines.extend(
            [
                "",
                f"Object-color rows: {len(color_rows)} of {expected_colors}. "
                "A missing row is a frame where that color did not change the policy camera, "
                "so it was not scored. Physical moves were still scored on those frames.",
            ]
        )
    lines.extend(["", "## Visual-to-physical Euclidean ratio", "", "| Representation | Displacement | Median ratio | Frames |", "|---|---:|---:|---:|"])
    for representation, millimeters, ratio, count in ratios:
        lines.append(f"| {representation} | {millimeters} mm | {ratio:.3f} | {count} |")
    lines.append("")
    text = "\n".join(lines) + "\n"
    (_output() / "report.md").write_text(text)
    (ROOT / "experiments" / "VISUAL_SENSITIVITY.md").write_text(text)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tasks", nargs="*")
    parser.add_argument("--observations", type=int, default=N_OBSERVATIONS)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    apply_default_env()
    held = _held_out()
    if args.report_only:
        write_report(held)
        return 0
    tasks = list(args.tasks) if args.tasks else list(held)
    for task in tasks:
        if task not in held:
            raise SystemExit(f"{task} is not a held-out task")
    _output().mkdir(parents=True, exist_ok=True)
    _acquire_lock()
    try:
        evaluate(tasks, args.device, args.observations)
        write_report(held)
    finally:
        _release_lock()
    print("VISUAL_SENSITIVITY_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
