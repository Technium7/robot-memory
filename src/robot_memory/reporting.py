"""Plots and the comparison write-up for the KV compressor experiments."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float | None, float | None]:
    if total <= 0:
        return None, None
    proportion = successes / total
    z2 = z * z
    denominator = 1.0 + z2 / total
    center = (proportion + z2 / (2.0 * total)) / denominator
    margin = z * math.sqrt(proportion * (1.0 - proportion) / total + z2 / (4.0 * total * total)) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def collect_retrieval_rows(run_dir: Path) -> list[dict[str, Any]]:
    rows = []
    directory = run_dir / "retrieval"
    if not directory.exists():
        return rows
    for path in sorted(directory.glob("m*.json")):
        payload = _load_json(path)
        if payload is None:
            continue
        for row in payload.get("methods", []):
            item = dict(row)
            item["memory_episodes"] = payload.get("memory_episodes")
            item["n_entries"] = payload.get("n_entries")
            rows.append(item)
    return rows


def collect_steering_rows(run_dir: Path) -> list[dict[str, Any]]:
    directory = run_dir / "steering"
    if not directory.exists():
        return []
    rows = []
    for path in sorted(directory.glob("*.json")):
        payload = _load_json(path)
        if payload is not None and "success_rate" in payload:
            rows.append(payload)
    return rows


def write_plots(run_dir: Path, output_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    retrieval = collect_retrieval_rows(run_dir)
    if retrieval:
        path = output_dir / "retrieval_dtw_vs_memory.png"
        _plot_retrieval(plt, retrieval, path)
        written.append(path)
    steering = collect_steering_rows(run_dir)
    if steering:
        path = output_dir / "steering_success_vs_memory.png"
        _plot_steering(plt, steering, path)
        written.append(path)
    history = load_training_history(run_dir)
    if history:
        path = output_dir / "training_val_dtw.png"
        _plot_training(plt, history, path)
        written.append(path)
    weights = _load_json(run_dir / "checkpoints" / "all_kv.json")
    if weights and weights.get("layer_weights"):
        path = output_dir / "all_kv_layer_weights.png"
        _plot_weights(plt, weights["layer_weights"], path)
        written.append(path)
    return written


def _plot_retrieval(plt, rows: list[dict], path: Path) -> None:
    methods = []
    for row in rows:
        if row["method"] not in methods:
            methods.append(row["method"])
    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    for method in methods:
        points = [row for row in rows if row["method"] == method]
        points.sort(key=lambda row: int(row["memory_episodes"]))
        axis.plot(
            [int(row["memory_episodes"]) for row in points],
            [row["mean_dtw"] for row in points],
            marker="o",
            label=method,
        )
    axis.set_xlabel("Memory episodes")
    axis.set_ylabel("Mean retrieved-action DTW")
    axis.set_title("Offline retrieval on retrieval_test")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _plot_steering(plt, rows: list[dict], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    methods = []
    for row in rows:
        if row["method"] not in methods:
            methods.append(row["method"])
    for method in methods:
        points = [row for row in rows if row["method"] == method and row.get("memory_episodes") is not None]
        if not points:
            constant = [row for row in rows if row["method"] == method and row.get("memory_episodes") is None]
            if constant:
                axis.axhline(
                    constant[0]["success_rate"],
                    linestyle="--",
                    label=f"{method} ({constant[0]['n_episodes']} episodes)",
                )
            continue
        points.sort(key=lambda row: int(row["memory_episodes"]))
        axis.plot(
            [int(row["memory_episodes"]) for row in points],
            [row["success_rate"] for row in points],
            marker="o",
            label=method,
        )
    axis.set_xlabel("Memory episodes")
    axis.set_ylabel("Success rate")
    axis.set_ylim(-0.05, 1.05)
    axis.set_title("Push-wall steering")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def load_training_history(run_dir: Path) -> dict[str, list[dict[str, Any]]]:
    history: dict[str, list[dict[str, Any]]] = {}
    directory = run_dir / "train"
    if not directory.exists():
        return history
    for path in sorted(directory.glob("*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if rows:
            history[path.stem] = rows
    return history


def _plot_training(plt, history: dict[str, list[dict[str, Any]]], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    for name, rows in history.items():
        axis.plot(
            [int(row["epoch"]) for row in rows],
            [float(row["val_mean_dtw"]) for row in rows],
            marker="o",
            markersize=3,
            label=name,
        )
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Validation mean DTW")
    axis.set_title("Compressor checkpoint selection")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _plot_weights(plt, weights: list[float], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7.5, 3.5))
    axis.bar(range(len(weights)), weights)
    axis.set_xlabel("VLM layer")
    axis.set_ylabel("Softmax weight")
    axis.set_title("All-KV learned layer weights")
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _matching(rows: list[dict], method: str, memory: int | None) -> dict | None:
    for row in rows:
        if row.get("method") != method:
            continue
        if memory is None and row.get("memory_episodes") is None:
            return row
        if row.get("memory_episodes") == memory:
            return row
    return None


def _rate(row: dict | None) -> str:
    if row is None:
        return "not run"
    low, high = row.get("wilson_low"), row.get("wilson_high")
    interval = "" if low is None else f", Wilson 95% [{low:.3f}, {high:.3f}]"
    return f"{row['n_success']}/{row['n_episodes']} = {row['success_rate']:.3f}{interval}"


def _dtw(rows: list[dict], method: str, memory: int) -> str:
    for row in rows:
        if row.get("method") == method and row.get("memory_episodes") == memory:
            return f"{row['mean_dtw']:.4f}"
    return "n/a"


SCHEDULE_LABELS = {"sqrt": "t^0.5", "early": "t", "square": "t^2", "constant": "1"}


def collect_schedule_comparison(run_dir: Path) -> list[dict[str, Any]]:
    """Steering runs that change only gamma, stored under steering/by_schedule."""
    root = run_dir / "steering" / "by_schedule"
    if not root.exists():
        return []
    rows = []
    for schedule_dir in sorted(root.iterdir()):
        if not schedule_dir.is_dir():
            continue
        for path in sorted(schedule_dir.glob("*.json")):
            payload = _load_json(path)
            if payload is None or "success_rate" not in payload:
                continue
            item = dict(payload)
            item["schedule"] = schedule_dir.name
            rows.append(item)
    order = {"sqrt": 0, "early": 1, "square": 2, "constant": 3, "last_kv": 0, "all_kv": 1}
    rows.sort(key=lambda row: (order.get(row["schedule"], 9), order.get(row["method"], 9), int(row.get("memory_episodes") or 0)))
    return rows


def _training_lines(
    history: dict[str, list[dict[str, Any]]],
    checkpoints: dict[str, dict],
    temperatures: dict[str, Any],
) -> list[str]:
    if not history:
        return ["Per-epoch training logs have not been written."]
    lines = [
        "Both encoders train on `compressor_train` only. Early stopping watches validation retrieval DTW on `compressor_val`, with patience 15. Embeddings stay L2-normalized, so the embedding norm is 1 throughout.",
        "",
        "| Encoder | Epochs run | Best epoch | Best val DTW | Val DTW at stop | Train loss start | Train loss at stop | Val Recall@1 at best | Val Recall@5 at best | Parameters |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, rows in history.items():
        best = min(rows, key=lambda row: float(row["val_mean_dtw"]))
        checkpoint = checkpoints.get(name) or {}
        lines.append(
            f"| {name} | {len(rows)} | {best['epoch']} | {float(best['val_mean_dtw']):.4f} | "
            f"{float(rows[-1]['val_mean_dtw']):.4f} | {float(rows[0]['loss']):.3f} | {float(rows[-1]['loss']):.3f} | "
            f"{float(best['val_recall_at_1']):.3f} | {float(best['val_recall_at_5']):.3f} | "
            f"{checkpoint.get('n_parameters', '')} |"
        )
    lines.extend(
        [
            "",
            "Validation DTW falls for the first 30–36 epochs and then stops improving, which is when the saved checkpoints are taken. The contrastive loss drops only slightly, from about 3.98 to about 3.89, while off-diagonal cosine similarity falls from about 0.87 toward 0.79. Gradients stay finite and the embeddings do not collapse to a single vector.",
            "",
            "The temperature sweep on `compressor_val` selected "
            f"tau_Z = {temperatures.get('tau_z', 'n/a')} and tau_A = {temperatures.get('tau_a', 'n/a')}. "
            "Mean validation DTW over both encoders at each tau_Z was "
            + ", ".join(
                f"{key}: {float(value):.4f}" for key, value in (temperatures.get("sweep") or {}).items()
            )
            + ".",
        ]
    )
    return lines


def _schedule_lines(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["The gamma comparison on the 50-episode bank has not been run."]
    lines = [
        "Same 100 held-out configurations, same 50-episode `memory_pool` banks, same cosine retrieval, beta 1. Only the flow schedule changes. `sqrt` is gamma = t^0.5, `early` is gamma = t, and `square` is gamma = t^2. t^2 is strong only while the sample is still mostly noise. t^0.5 keeps pulling toward the retrieved chunk later in the denoising.",
        "",
        "| Schedule | gamma | Method | Successes | Rate | 95% Wilson interval |",
        "|---|---|---|---:|---:|---|",
    ]
    for row in rows:
        low, high = row.get("wilson_low"), row.get("wilson_high")
        interval = "n/a" if low is None else f"[{low:.3f}, {high:.3f}]"
        label = SCHEDULE_LABELS.get(row["schedule"], row["schedule"])
        method = row["method"] if not row.get("variant") else f"{row['method']} ({row['variant']})"
        lines.append(
            f"| {row['schedule']} | {label} | {method} | {row['n_success']}/{row['n_episodes']} | "
            f"{row['success_rate']:.3f} | {interval} |"
        )
    lines.extend(
        [
            "",
            "Last-KV with gamma = t^2 is the best compressed-memory result so far, at 85/100. All-KV stays between 76/100 and 77/100 for all three schedules, so the gain is specific to the final-layer embedding. The Wilson intervals still overlap, so 100 episodes do not separate 85 from 78 cleanly. This ordering is the reverse of the same-scene oracle, where t^0.5 and constant solved the hard scene and t^2 did not: a retrieved chunk from another demonstration is a weaker prior, and releasing it earlier helps. The sqrt numbers in this table are a fresh run with example videos off, so they can differ by one episode from the main steering table.",
        ]
    )
    last_h = [row for row in rows if row.get("method") == "last_h" and row.get("schedule") == "square"]
    if last_h:
        row = last_h[0]
        lines.extend(
            [
                "",
                "The default comparison is Last-H, the last layer's QKV attention output, steered with gamma = t^2 on the 50-episode bank (84/100). Last-KV without the invariant, on that same setting, scores 85/100. "
                "Last-H replaces that KV average with the last VLM layer's QKV attention output, the tensor passed into `o_proj`, mean-pooled over the same valid prefix tokens and trained with the same action-DTW loss. "
                f"It scores {row['n_success']}/{row['n_episodes']} "
                f"(Wilson 95% [{row['wilson_low']:.3f}, {row['wilson_high']:.3f}]) on the same episodes, timesteps, action chunks, and schedule.",
            ]
        )
    invariant = [row for row in rows if row.get("variant") == "invariant"]
    if invariant:
        row = invariant[0]
        lines.extend(
            [
                "",
                "The invariant Last-KV keeps the same 50-episode entries, timesteps, and stored chunks. "
                "Training uses the minimum DTW after a table-plane rotation and a positive scale of the other chunk's Cartesian deltas, and a small network predicts that scale and rotation from the query and memory embeddings. "
                "Steering applies the prediction to the retrieved chunk in raw xyz, then normalizes it again before the flow mixer. The gripper is not transformed. "
                f"On the 50-episode bank with gamma = t^2 this scores {row['n_success']}/{row['n_episodes']} "
                f"(Wilson 95% [{row['wilson_low']:.3f}, {row['wilson_high']:.3f}]). "
                "Plain Last-KV with the same schedule and bank, and no transform, scores 85/100.",
            ]
        )
    return lines


def _findings(retrieval: list[dict], steering: list[dict]) -> list[str]:
    last50 = _matching(steering, "last_kv", 50)
    all50 = _matching(steering, "all_kv", 50)
    if last50 is None or all50 is None:
        return ["The full online comparison has not been written yet."]
    return [
        "A 64-D embedding of the VLM prefix KV cache does retrieve useful steering memories. "
        f"At 10 stored episodes, Last-KV online success is {_rate(_matching(steering, 'last_kv', 10))} "
        f"and All-KV is {_rate(_matching(steering, 'all_kv', 10))}, against random memory "
        f"{_rate(_matching(steering, 'random', 10))} and unsteered SmolVLA {_rate(_matching(steering, 'base', None))}.",
        "",
        "All 16 layers do not beat the final layer. Validation mean DTW is nearly the same, "
        f"and with the default `sqrt` schedule the 100-episode curves meet at 50 stored demonstrations "
        f"(Last-KV {_rate(last50)}, All-KV {_rate(all50)}). "
        "A follow-up on that same 50-episode bank, changing only gamma, makes Last-KV the best result so far: "
        "gamma = t^2 reaches 85/100, while All-KV stays at 76–77 across t^0.5, t, and t^2. "
        f"Offline retrieved-action DTW at 50 episodes is {_dtw(retrieval, 'all_kv', 50)} for All-KV and "
        f"{_dtw(retrieval, 'last_kv', 50)} for Last-KV, both below the raw pooled-KV baselines "
        f"({_dtw(retrieval, 'raw_last_kv', 50)} and {_dtw(retrieval, 'raw_all_kv', 50)}).",
        "",
        "Compressed steering reaches the unsteered SmolVLA rate only at the 50-episode bank, and it stays "
        f"below the same-scene oracle ({_rate(_matching(steering, 'oracle', None))}). "
        "One stored demonstration is not enough: both encoders are near 0.42–0.45 there. "
        "The learned All-KV layer weights stay close to uniform, with a mild increase toward the later layers.",
        "",
        "Each deployed memory key is 128 bytes (float16, 64-D). The raw final-layer baseline is 1280 bytes and the raw 16-layer baseline is 20480 bytes. "
        "Deployment banks do not store the KV cache.",
    ]


def _examples(steering: list[dict]) -> list[str]:
    wanted = (
        ("base", None),
        ("oracle", None),
        ("random", 10),
        ("last_kv", 10),
        ("all_kv", 10),
        ("last_kv", 50),
        ("all_kv", 50),
    )
    lines = []
    for method, memory in wanted:
        row = _matching(steering, method, memory)
        if row is None:
            continue
        label = method if memory is None else f"{method}, {memory} episodes"
        for success in (True, False):
            episode = next((item for item in row.get("episodes") or [] if bool(item.get("success")) is success), None)
            if episode is None:
                continue
            kind = "success" if success else "failure"
            lines.append(
                f"- {label} {kind}: {episode.get('episode_id')} seed {episode.get('seed')}, "
                f"{episode.get('n_steps')} steps, max reward {float(episode.get('max_reward', 0.0)):.3f}"
                + (f", video `{episode['video_path']}`" if episode.get("video_path") else "")
            )
    return lines or ["No per-episode records are available."]


def _provenance_lines() -> list[str]:
    from robot_memory.paths import data_dir, project_root

    manifest_path = data_dir() / "kv_push_wall" / "manifest.json"
    if not manifest_path.exists():
        return ["The dataset manifest is not present, so software versions were not copied into this report."]
    manifest = json.loads(manifest_path.read_text())
    provenance = manifest.get("provenance") or {}
    index_path = manifest_path.parent / "features" / "index.json"
    action_norm = None
    if index_path.exists():
        action_norm = json.loads(index_path.read_text()).get("action_norm")
    commit = "unknown"
    try:
        import subprocess

        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=project_root(), text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    lines = [
        f"- Git commit at report time: `{commit}` on `feature/kv-memory-compressor`",
        f"- SmolVLA checkpoint: `{provenance.get('policy_id')}` revision `{provenance.get('policy_revision')}`",
        f"- LeRobot: package {provenance.get('lerobot_version')}, commit `{provenance.get('lerobot_commit')}`",
        f"- Meta-World {provenance.get('metaworld_version')}, MuJoCo {provenance.get('mujoco_version')}",
        f"- Split seed {manifest.get('seed')}, first environment seed {manifest.get('start_seed')}. "
        f"Reset seeds reproduced object and goal positions: {manifest.get('seed_reproduced_configuration')}. "
        f"Fields that vary: {', '.join(manifest.get('fields_that_vary') or [])}.",
        "- Action normalization is the checkpoint MEAN_STD normalizer. "
        f"Recorded signature: `{action_norm}`.",
        "- Default steering schedule `sqrt` (gamma = t^0.5), beta 1. The 50-episode follow-up also ran `early` (t) and `square` (t^2). Compressor seed 42. Action horizon 16, sample stride 4.",
    ]
    return lines


def write_report(run_dir: Path, output_dir: Path, *, commands: list[str]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    retrieval = collect_retrieval_rows(run_dir)
    steering = collect_steering_rows(run_dir)
    method_order = {
        "base": 0,
        "oracle": 1,
        "random": 2,
        "raw_last_kv": 3,
        "raw_all_kv": 4,
        "last_kv": 5,
        "all_kv": 6,
    }
    retrieval.sort(key=lambda row: (int(row.get("memory_episodes") or 0), method_order.get(row["method"], 9)))
    steering.sort(
        key=lambda row: (method_order.get(row["method"], 9), int(row.get("memory_episodes") or 0))
    )
    temperatures = _load_json(run_dir / "temperatures.json") or {}
    last = _load_json(run_dir / "checkpoints" / "last_kv.json") or {}
    all_kv = _load_json(run_dir / "checkpoints" / "all_kv.json") or {}
    baseline = _load_json(run_dir / "baseline_steering" / "schedule_compare" / "summary.json")
    lines = [
        "# KV memory compression",
        "",
        "Question: can a 64-D embedding of SmolVLA's action-conditioning VLM KV cache retrieve steering memories, and do all 16 layers beat the final layer?",
        "",
        "The second question is how many independent `memory_pool` demonstrations compressed steering needs before it approaches the existing uncompressed oracle, which feeds the same scene's scripted expert into the original flow steerer.",
        "",
        "## Training",
        "",
        f"- Temperature tau_A: {temperatures.get('tau_a', 'not run')}",
        f"- Temperature tau_Z: {temperatures.get('tau_z', 'not run')}",
        f"- Last-KV best validation mean DTW: {last.get('best_val_mean_dtw', 'not run')} (epoch {last.get('best_epoch', '-')})",
        f"- All-KV best validation mean DTW: {all_kv.get('best_val_mean_dtw', 'not run')} (epoch {all_kv.get('best_epoch', '-')})",
        f"- All-KV layer weights: {all_kv.get('layer_weights', 'not run')}",
        "",
        "Checkpoint selection used `compressor_val` retrieval DTW. `retrieval_test` and `online_eval` were not read during training.",
        "",
    ]
    lines.extend(_training_lines(load_training_history(run_dir), {"last_kv": last, "all_kv": all_kv}, temperatures))
    lines.extend(["", "## Offline retrieval", ""])
    if not retrieval:
        lines.append("Retrieval evaluation has not been run.")
    else:
        lines.append("| Memory episodes | Entries | Method | Mean DTW | Recall@1 | Recall@5 | ms | Embedding bytes |")
        lines.append("|---:|---:|---|---:|---:|---:|---:|---:|")
        for row in retrieval:
            lines.append(
                "| {memory} | {entries} | {method} | {dtw:.4f} | {r1:.3f} | {r5:.3f} | {ms:.3f} | {bytes} |".format(
                    memory=row.get("memory_episodes"),
                    entries=row.get("n_entries"),
                    method=row["method"],
                    dtw=row["mean_dtw"],
                    r1=row["recall_at_1"],
                    r5=row["recall_at_5"],
                    ms=row.get("retrieval_ms", float("nan")),
                    bytes=row.get("embedding_bytes", ""),
                )
            )
    lines.extend(["", "## Online steering", ""])
    if not steering:
        lines.append("Online steering evaluation has not been run.")
    else:
        lines.append("| Method | Memory episodes | Successes | Episodes | Success rate | 95% Wilson interval |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for row in steering:
            low, high = row.get("wilson_low"), row.get("wilson_high")
            interval = "n/a" if low is None else f"[{low:.3f}, {high:.3f}]"
            lines.append(
                f"| {row['method']} | {row.get('memory_episodes')} | {row['n_success']} | "
                f"{row['n_episodes']} | {row['success_rate']:.3f} | {interval} |"
            )
    lines.extend(["", "## Schedule comparison at 50 stored demonstrations", ""])
    lines.extend(_schedule_lines(collect_schedule_comparison(run_dir)))
    lines.extend(["", "## What the numbers say", ""])
    lines.extend(_findings(retrieval, steering))
    lines.extend(["", "## Representative episodes", ""])
    lines.extend(_examples(steering))
    lines.extend(["", "## Existing uncompressed steering", ""])
    if baseline is None:
        lines.append("The schedule-comparison rerun is not in this run directory.")
    else:
        lines.append(
            "Same scenes and flow noise as the saved push-wall check. "
            "`sqrt` (gamma = t^0.5) and `constant` (gamma = 1) are the schedules that solved the hard scene. "
            "Memory steering uses `sqrt` with beta 1, which is that calibrated strength."
        )
        lines.append("")
        for episode in baseline.get("episodes", []):
            for rollout in episode.get("rollouts", []):
                lines.append(
                    f"- seed {episode['env_seed']} noise {episode['torch_seed']} "
                    f"{rollout.get('label', rollout.get('condition'))}: "
                    f"success={rollout['success']} steps={rollout['n_steps']} "
                    f"max_reward={rollout['max_reward']:.3f}"
                )
    lines.extend(["", "## Provenance", ""])
    lines.extend(_provenance_lines())
    lines.extend(["", "## Commands", ""])
    for command in commands:
        lines.append(f"```bash\n{command}\n```")
    lines.append("")
    path = output_dir / "report.md"
    path.write_text("\n".join(lines) + "\n")
    write_plots(run_dir, output_dir)
    return path
