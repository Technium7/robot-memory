"""Read LeRobot eval_info.json files and build a measured summary."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from robot_memory.paths import project_root


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def iter_eval_dirs(results_root: Path) -> list[Path]:
    if not results_root.exists():
        return []
    return sorted(path.parent for path in results_root.rglob("eval_info.json"))


def summarize_eval_dir(eval_dir: Path) -> dict[str, Any] | None:
    info = _load_json(eval_dir / "eval_info.json")
    if info is None or "overall" not in info:
        return None
    overall = info["overall"]
    meta = _load_json(eval_dir / "run_metadata.json") or {}
    versions = meta.get("versions") or _load_json(eval_dir / "versions.json") or {}
    scene = _load_json(eval_dir / "scene_probe.json") or {}
    n_episodes = overall.get("n_episodes")
    n_success = overall.get("n_success")
    success_rate = None
    if isinstance(n_episodes, int) and n_episodes > 0 and isinstance(n_success, int):
        success_rate = n_success / n_episodes
    elif isinstance(overall.get("pc_success"), (int, float)):
        success_rate = float(overall["pc_success"]) / 100.0
    eval_path = eval_dir.resolve()
    try:
        shown = str(eval_path.relative_to(project_root()))
    except ValueError:
        shown = str(eval_path)
    return {
        "task": meta.get("task") or eval_dir.parent.name,
        "n_episodes": n_episodes,
        "n_success": n_success,
        "success_rate": success_rate,
        "seed": meta.get("seed"),
        "seed_end": meta.get("seed_end"),
        "avg_episode_s": overall.get("eval_ep_s"),
        "total_eval_s": overall.get("eval_s"),
        "policy": meta.get("policy"),
        "policy_revision": meta.get("policy_revision"),
        "lerobot_commit": versions.get("lerobot_commit") or meta.get("lerobot_commit"),
        "metaworld_version": (versions.get("packages") or {}).get("metaworld"),
        "torch_version": versions.get("torch_version"),
        "scene_positions_vary_with_seed": scene.get("positions_vary_with_seed"),
        "eval_dir": shown,
    }


def write_summary_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "task",
        "n_episodes",
        "n_success",
        "success_rate",
        "seed",
        "seed_end",
        "avg_episode_s",
        "total_eval_s",
        "policy",
        "policy_revision",
        "lerobot_commit",
        "metaworld_version",
        "torch_version",
        "scene_positions_vary_with_seed",
        "eval_dir",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def plot_success_rates(rows: list[dict[str, Any]], path: Path) -> None:
    import matplotlib.pyplot as plt

    labeled = [row for row in rows if isinstance(row.get("success_rate"), float)]
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 4.5))
    if not labeled:
        axis.text(0.5, 0.5, "No measured evaluations yet", ha="center", va="center")
        axis.set_axis_off()
    else:
        names = [str(row["task"]) for row in labeled]
        rates = [100.0 * float(row["success_rate"]) for row in labeled]
        axis.bar(names, rates, color="#3d5a80")
        axis.set_ylim(0, 100)
        axis.set_ylabel("Success rate (%)")
        axis.set_title("Measured SmolVLA Meta-World baseline")
        for index, rate in enumerate(rates):
            axis.text(index, rate + 1.5, f"{rate:.1f}", ha="center", va="bottom")
        figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)
