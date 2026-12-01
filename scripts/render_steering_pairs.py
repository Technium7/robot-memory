#!/usr/bin/env python3
"""Render paired Meta-World episodes, unsteered vs memory-steered, as side-by-side videos.

Each episode reuses its manifest seed and noise seed, so the left (base) and right (steered) panels start from the
same scene and the same flow noise. The arms match the published runs:
  base             unsteered SmolVLA
  default          EMA compressor, shared 50-per-task bank, top-1, p = clip(r / cosine, 0.05, 2) (default_m50)
  only:<task>      same, but memory restricted to <task> (e.g. the opposite twin)

The steered panel shows, for the chunk being executed, which memory it is following (source task, demo episode,
timestep), the retrieval cosine and the exponent. Each clip ends on a SUCCESS/FAIL banner. The re-rendered outcome
is checked against the logged one and printed, so a clip whose outcome differs from the run is flagged.

Usage:
  render_steering_pairs.py --pair stick-push-v3 stick-push-v3-000580 default rescue \
                           --pair plate-slide-back-v3 plate-slide-back-v3-000580 only:plate-slide-v3 wrong_twin
Output: results/videos/<label>__<episode>__<arm>.mp4 plus index.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.paths import apply_default_env, results_dir  # noqa: E402


def _font(size: int):
    from PIL import ImageFont

    for name in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _annotate(frame: np.ndarray, title: str, lines: list[str], banner: str | None, good: bool | None) -> np.ndarray:
    from PIL import Image, ImageDraw

    img = Image.fromarray(frame).convert("RGB")
    if img.width < 400:
        img = img.resize((img.width * 2, img.height * 2))
    draw = ImageDraw.Draw(img, "RGBA")
    big, small = _font(max(14, img.width // 22)), _font(max(10, img.width // 40))
    draw.rectangle((0, 0, img.width, 8 + big.size + 6 + len(lines) * (small.size + 4)), fill=(0, 0, 0, 150))
    draw.text((8, 6), title, font=big, fill=(255, 255, 255))
    for k, line in enumerate(lines):
        draw.text((8, 8 + big.size + 6 + k * (small.size + 4)), line, font=small, fill=(230, 230, 230))
    if banner:
        color = (30, 160, 70, 210) if good else (190, 40, 40, 210)
        h = big.size + 16
        draw.rectangle((0, img.height - h, img.width, img.height), fill=color)
        draw.text((8, img.height - h + 8), banner, font=big, fill=(255, 255, 255))
    return np.asarray(img)


def _run_arm(runtime, task, episode_id, arm, module, bank, rates):
    import torch  # noqa: F401

    from eval_ema_conditions import _online_ids, _schedule_for
    from eval_kv_steering import _bank_retriever, _rollout
    from eval_low_success_memory import _action_stats
    from robot_memory.retrieved_steering import RetrievedActionSteerer
    from robot_memory.tasks import dataset_dir_for

    manifest, _ids, version = _online_ids(task)
    record = manifest["episodes"][episode_id]
    seed = int(record["seed"])
    steerer = None
    if arm != "base":
        allowed = None if arm == "default" else [arm.split(":", 1)[1]]
        rate = float(rates[task]["base_success_rate"])
        schedule, _nominal, from_cos = _schedule_for(rate, "default")
        mean, std = _action_stats(dataset_dir_for(task))
        retriever = _bank_retriever(bank, retrieval_k=1, retrieval_mode="top1", retrieval_temperature=1.0,
                                    allowed_tasks=allowed, center=False, center_mean=getattr(module, "center_mean", None))
        steerer = RetrievedActionSteerer(runtime["policy"], module, "last_h", retriever, beta=1.0, schedule=schedule,
                                         transform=getattr(module, "transform_net", None), action_mean=mean, action_std=std,
                                         representation=getattr(module, "feature_representation", "vlm_prefix_output"),
                                         schedule_from_cosine=from_cos)
        steerer.install()
    tmp = results_dir() / "videos" / "_raw" / f"{episode_id}__{arm.replace(':', '-')}.mp4"
    try:
        episode = _rollout(runtime, seed, seed, tmp, expected_fingerprint=str(record["config_fingerprint"]),
                           fingerprint_version=version, task=task)
    finally:
        if steerer is not None:
            steerer.uninstall()
    import imageio.v2 as imageio

    frames = [np.asarray(f) for f in imageio.mimread(tmp, memtest=False)]
    log = [] if steerer is None else list(steerer.retrieval_log)
    return episode, frames, log


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", nargs=4, action="append", required=True, metavar=("TASK", "EPISODE", "ARM", "LABEL"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--policy", default="lerobot/smolvla_metaworld")
    parser.add_argument("--hold", type=int, default=20, help="frames to hold the final banner")
    args = parser.parse_args()
    apply_default_env()
    import imageio.v2 as imageio

    from eval_ema_conditions import _load_shared, _published_rates
    from eval_kv_steering import _load_encoder
    from robot_memory.general_benchmark import read_jsonl
    from robot_memory.policy_runtime import load_runtime

    benchmark = results_dir() / "general_task_benchmark"
    rates = _published_rates(benchmark)
    bank = _load_shared(benchmark / "compressor_ema" / "banks" / "shared_m50.npz", 50)
    module = _load_encoder(benchmark / "compressor_ema", "last_h", args.device,
                           checkpoint_path=benchmark / "compressor_ema" / "checkpoints" / "general_last_h_ema.pt")
    out = results_dir() / "videos"
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else []
    for task, episode_id, arm, label in args.pair:
        logged = {}
        base_log = benchmark / "online" / task / "base.jsonl"
        steer_log = benchmark / "ema_conditions" / "default_m50" / f"{task}.jsonl"
        for name, path in (("base", base_log), ("default", steer_log)):
            if path.exists():
                for row in read_jsonl(path):
                    if row["episode_id"] == episode_id:
                        logged[name] = bool(row["success"])
        runtime = load_runtime(task, args.policy, args.device)
        try:
            replan = int(runtime["policy"].config.n_action_steps)
            results = {}
            for which in ("base", arm):
                results[which] = _run_arm(runtime, task, episode_id, which, module, bank, rates)
        finally:
            from lerobot.envs import close_envs

            close_envs(runtime["envs"])
        panels = []
        for which, title in (("base", "No memory (frozen SmolVLA)"), (arm, "With memory steering" if arm == "default" else f"Memory = {arm.split(':', 1)[-1]} only")):
            episode, frames, log = results[which]
            n = len(frames)
            banner = ("SUCCESS" if episode["success"] else "FAIL") + f"  ({episode['n_steps']} steps)"
            annotated = []
            for k in range(n + args.hold):
                f = frames[min(k, n - 1)]
                lines = [f"{task}   step {min(k, n - 1)}"]
                if log:
                    row = log[min(min(k, n - 1) // replan, len(log) - 1)]
                    src = (row.get("source_tasks") or ["?"])[0]
                    ep = (row.get("episode_ids") or ["?"])[0]
                    ts = (row.get("timesteps") or ["?"])[0]
                    cos = row.get("retrieval_cosine", (row.get("scores") or [float("nan")])[0])
                    lines.append(f"memory: {str(src).removesuffix('-v3')} demo {str(ep)[-6:]} t={ts}")
                    lines.append(f"cosine {float(cos):.2f}  exponent {float(row.get('gamma_exponent', float('nan'))):.2f}")
                annotated.append(_annotate(f, title, lines, banner if k >= n - 1 else None, episode["success"]))
            panels.append(annotated)
        length = max(len(p) for p in panels)
        frames = [np.concatenate([p[min(k, len(p) - 1)] for p in panels], axis=1) for k in range(length)]
        path = out / f"{label}__{episode_id}__{arm.replace(':', '-')}.mp4"
        imageio.mimwrite(path, frames, fps=20, codec="libx264")
        rerun = {"base": results["base"][0]["success"], arm: results[arm][0]["success"]}
        match = all(logged.get(k if k == "base" else "default") in (None, v) for k, v in rerun.items()) if arm == "default" \
            else logged.get("base") in (None, rerun["base"])
        entry = {"label": label, "task": task, "episode_id": episode_id, "arm": arm, "video": str(path),
                 "rerender_success": rerun, "logged_success": logged, "matches_log": bool(match)}
        index = [e for e in index if not (e["episode_id"] == episode_id and e["arm"] == arm)] + [entry]
        index_path.write_text(json.dumps(index, indent=1) + "\n")
        print(f"{label} {episode_id} {arm}: rerender {rerun} logged {logged} match={match} -> {path}", flush=True)
    print("RENDER_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
