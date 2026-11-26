#!/usr/bin/env python3
"""Cache first-step residuals for the shared memory bank.

Images were not kept with the demonstrations. Each stored episode is replayed
from its recorded actions, and the frozen SmolVLA's first-step action is
subtracted from the stored expert chunk. The evaluated task is not involved:
this builds the bank that later retrieval will read.

Rows are written per task and can be resumed. A final ``--merge`` writes one
array aligned with the shared bank.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.memory_bank import load_bank  # noqa: E402
from robot_memory.paths import apply_default_env, results_dir  # noqa: E402
from robot_memory.policy_runtime import load_runtime, prefix_inputs_from_batch, prepare_policy_batch  # noqa: E402
from robot_memory.residual_memory import first_step_clean_action  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402


def _episode_rows(bank: dict) -> dict[tuple[str, str], list[tuple[int, int]]]:
    grouped: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for index, (task, episode, timestep) in enumerate(
        zip(bank["task_id"], bank["episode_id"], bank["timestep"].tolist(), strict=True)
    ):
        grouped.setdefault((str(task), str(episode)), []).append((int(index), int(timestep)))
    return grouped


def _replay_frames(env, actions: np.ndarray, agent_pos: np.ndarray, timesteps: list[int], seed: int):
    observation, _info = env.reset(seed=int(seed))
    needed = set(timesteps)
    frames: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    for step, action in enumerate(actions):
        if step in needed:
            current = np.asarray(observation["agent_pos"], dtype=np.float32)
            stored = np.asarray(agent_pos[step], dtype=np.float32)
            error = float(np.max(np.abs(current - stored)))
            frames[step] = (
                np.asarray(observation["pixels"]).copy(),
                current.copy(),
                error,
            )
        observation, _reward, terminated, truncated, _info = env.step(np.asarray(action, dtype=np.float32))
        if terminated or truncated:
            break
    missing = [step for step in timesteps if step not in frames]
    return frames, missing


def _predict(runtime: dict, images: np.ndarray, states: np.ndarray, description: str, noise_seed: int):
    import torch

    policy = runtime["policy"]
    model = policy.model
    batch = prepare_policy_batch(runtime, images, states, description)
    images_t, img_masks, lang_tokens, lang_masks, state = prefix_inputs_from_batch(policy, batch)
    device = state.device
    torch.manual_seed(int(noise_seed))
    if device.type == "cuda":
        torch.cuda.manual_seed(int(noise_seed))
    noise = model.sample_noise(
        (state.shape[0], model.config.chunk_size, model.config.max_action_dim),
        device,
    )
    from lerobot.policies.common.vla_utils import make_att_2d_masks

    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
        images_t, img_masks, lang_tokens, lang_masks, state=state
    )
    prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    with torch.inference_mode():
        _, past_key_values = model.vlm_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=model.config.use_cache,
        )
        time = torch.ones(state.shape[0], dtype=torch.float32, device=device)
        velocity = model.denoise_step(
            prefix_pad_masks=prefix_pad_masks,
            past_key_values=past_key_values,
            x_t=noise,
            timestep=time,
        )
    return first_step_clean_action(noise, velocity).detach().cpu()


def _merge(bank_path: Path, part_dir: Path, output: Path) -> None:
    bank = load_bank(bank_path)
    n = len(bank["episode_id"])
    width = 4
    steps = int(bank["action_chunk"].shape[1])
    delta = np.full((n, steps, width), np.nan, dtype=np.float32)
    filled = np.zeros(n, dtype=bool)
    errors = []
    for path in sorted(part_dir.glob("*.npz")):
        data = np.load(path)
        indices = data["index"].astype(np.int64)
        delta[indices] = data["delta"]
        filled[indices] = True
        errors.extend(float(value) for value in data["agent_pos_error"].tolist())
    if not bool(filled.all()):
        raise SystemExit(f"{int((~filled).sum())} bank rows have no residual")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, delta=delta, noise_seed=np.int32(0))
    summary = {
        "rows": int(n),
        "mean_abs_delta": float(np.mean(np.abs(delta))),
        "mean_delta_l2": float(np.mean(np.linalg.norm(delta, axis=-1))),
        "max_agent_pos_error": None if not errors else float(max(errors)),
        "median_agent_pos_error": None if not errors else float(np.median(errors)),
    }
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "general_task_benchmark.yaml")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--noise-seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--check-replay", action="store_true")
    parser.add_argument("--limit-episodes", type=int, default=None)
    args = parser.parse_args()
    apply_default_env()
    import yaml

    config = yaml.safe_load(args.config.read_text())
    bank_path = results_dir() / "general_task_benchmark" / "banks" / "shared_m50.npz"
    bank = load_bank(bank_path)
    part_dir = results_dir() / "cross_task_residual" / "residual_bank" / "parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    merged = results_dir() / "cross_task_residual" / "residual_bank" / "first_step_n1.npz"
    if args.merge:
        _merge(bank_path, part_dir, merged)
        return 0
    grouped = _episode_rows(bank)
    tasks = sorted({task for task, _episode in grouped})
    if args.tasks:
        tasks = [task for task in tasks if task in set(args.tasks)]
    for task in tasks:
        episodes = sorted({episode for key_task, episode in grouped if key_task == task})
        if args.limit_episodes is not None:
            episodes = episodes[: int(args.limit_episodes)]
        pending = [episode for episode in episodes if not (part_dir / f"{episode}.npz").exists()]
        if not pending and not args.check_replay:
            print(f"{task} cached", flush=True)
            continue
        runtime = None if args.check_replay else load_runtime(task, config["policy"], args.device)
        if runtime is not None:
            runtime["env"].close()
        from lerobot.envs.metaworld import MetaworldEnv

        env = MetaworldEnv(task=task, obs_type="pixels_agent_pos", render_mode="rgb_array")
        dataset = dataset_dir_for(task)
        try:
            for episode_id in pending if not args.check_replay else episodes:
                rows = grouped[(task, episode_id)]
                directory = dataset / "episodes" / episode_id
                actions = np.load(directory / "actions.npy")
                agent_pos = np.load(directory / "agent_pos.npy")
                meta = json.loads((directory / "meta.json").read_text())
                timesteps = [timestep for _index, timestep in rows]
                frames, missing = _replay_frames(env, actions, agent_pos, timesteps, int(meta["seed"]))
                errors = [frames[step][2] for step in timesteps if step in frames]
                print(
                    f"{episode_id} windows={len(rows)} missing={len(missing)} "
                    f"max_agent_pos_error={0 if not errors else max(errors):.3e}",
                    flush=True,
                )
                if args.check_replay:
                    continue
                if missing:
                    raise RuntimeError(f"{episode_id} did not reach timesteps {missing}")
                indices = []
                deltas = []
                pos_errors = []
                batch_images = []
                batch_states = []
                batch_rows = []
                expert = bank["action_chunk"]
                description = str(meta["task_description"])

                def flush_rows() -> None:
                    if not batch_rows:
                        return
                    predicted = _predict(
                        runtime,
                        np.stack(batch_images),
                        np.stack(batch_states),
                        description,
                        args.noise_seed,
                    )
                    for (row_index, timestep), prediction in zip(batch_rows, predicted, strict=True):
                        expert_chunk = expert[row_index, :, :4].float()
                        deltas.append((expert_chunk - prediction[:, :4]).numpy().astype(np.float32))
                        indices.append(row_index)
                        pos_errors.append(frames[timestep][2])
                    batch_images.clear()
                    batch_states.clear()
                    batch_rows.clear()

                for row_index, timestep in rows:
                    image, state, _error = frames[timestep]
                    batch_images.append(image)
                    batch_states.append(state)
                    batch_rows.append((row_index, timestep))
                    if len(batch_rows) >= int(args.batch_size):
                        flush_rows()
                flush_rows()
                np.savez_compressed(
                    part_dir / f"{episode_id}.npz",
                    index=np.asarray(indices, dtype=np.int64),
                    delta=np.stack(deltas),
                    agent_pos_error=np.asarray(pos_errors, dtype=np.float32),
                    noise_seed=np.int32(args.noise_seed),
                )
        finally:
            env.close()
            if runtime is not None:
                runtime["policy"].cpu()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
