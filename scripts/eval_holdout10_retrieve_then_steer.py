#!/usr/bin/env python3
"""RtS-adapted vs intention PCA-8 on nested E50 target-task memory.

Fixed expert banks. PCA-8 keys. DTW filtering on. t0 = 0.6. This is not a
reproduction of the published online VLAC Retrieve-then-Steer system.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.continual import (  # noqa: E402
    REPLAN_INTERVAL,
    assert_episode_roles_disjoint,
    nested_memory_episodes,
)
from robot_memory.general_benchmark import append_unique_jsonl, read_jsonl  # noqa: E402
from robot_memory.linear_projections import DEFAULT_PROJECTION_WIDTH, load_pca  # noqa: E402
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.memory_bank import load_bank  # noqa: E402
from robot_memory.motion_metrics import action_variation  # noqa: E402
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.policy_runtime import load_runtime  # noqa: E402
from robot_memory.retrieve_then_steer import (  # noqa: E402
    HOLDOUT_RTS,
    UPSTREAM_COMMIT,
    UPSTREAM_DEFAULTS,
    expected_euler_steps,
    integrate_from_start_time,
    mix_start_state,
    plan_elite_action,
)
from robot_memory.rts_steering import RetrieveThenSteerAdapter  # noqa: E402
from robot_memory.task_roster import tier_of  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from eval_cross_task_smoothness import _silence_rollout_progress  # noqa: E402
from eval_ema_holdout10_e50_full_h import _base_a20  # noqa: E402
from eval_ema_holdout10_one_memory import ACQUISITION_SEED, EPISODES, _held_out, _mean, _rate  # noqa: E402
from eval_ema_intention_m50 import CHUNK  # noqa: E402
from eval_holdout10_representation_ablation import (  # noqa: E402
    SIZES,
    _eval_path as _ours_eval_path,
    _hidden_pool,
    _key_transform,
    _pca_path,
    _projected_bank,
    paired_counts,
)
from eval_kv_steering import _rollout  # noqa: E402
from eval_schedule_grid import _complete  # noqa: E402
from run_ema_compressor_task_holdout import holdout_root  # noqa: E402

PROTOCOL = "holdout10-retrieve-then-steer"
LABEL = "RtS-adapted (PCA-8, fixed guidance)"
OURS_ENCODER = f"pca{DEFAULT_PROJECTION_WIDTH}"
SMOKE_TASKS = ("push-wall-v3", "handle-pull-v3")


def _output() -> Path:
    return results_dir() / "general_task_benchmark" / "holdout10_retrieve_then_steer"


def _eval_path(task: str) -> Path:
    return _output() / "eval" / "E50" / f"{task}.jsonl"


def _ours_path(task: str) -> Path:
    return _ours_eval_path(OURS_ENCODER, 50, task, exponent="adaptive")


def write_provenance() -> None:
    output = _output()
    output.mkdir(parents=True, exist_ok=True)
    (output / "upstream_provenance.json").write_text(
        json.dumps(
            {
                "repository": "https://github.com/ZJC25127/Retrieve-then-Steer",
                "commit": UPSTREAM_COMMIT,
                "paper": "https://arxiv.org/abs/2605.10094",
                "label": LABEL,
                "upstream_defaults": UPSTREAM_DEFAULTS,
                "holdout_rts": HOLDOUT_RTS,
                "held_out": _held_out(),
                "default_encoder": OURS_ENCODER,
                "memory": "nested same-task E50 prefixes, not shared 35-task bank",
                "limitation": (
                    "SmolVLA not π0.5; PCA-8 not original keys; no similarity threshold "
                    "or phase filter; fixed t0=0.6 not confidence-adaptive; fixed expert "
                    "memory, no online VLAC writer. Not a reproduction of the published system."
                ),
            },
            indent=2,
        )
        + "\n"
    )


def pca8_bank(task: str, manifest: dict) -> dict:
    transform = _key_transform(OURS_ENCODER, 0)
    pool = load_bank(holdout_root() / "banks" / task / "m300.npz")
    unique = list(dict.fromkeys(pool["episode_id"]))
    nested = nested_memory_episodes(unique, SIZES, ACQUISITION_SEED)
    hidden = _hidden_pool(task, pool, nested[max(SIZES)], manifest)
    bank = _projected_bank(task, OURS_ENCODER, hidden, nested[50], transform, manifest)
    if int(bank["z"].shape[-1]) != 8:
        raise SystemExit(f"{task} PCA bank is {tuple(bank['z'].shape)}")
    if set(bank["episode_id"]) != set(nested[50]):
        raise SystemExit(f"{task} PCA-8 bank episode ids do not match nested E50")
    return bank


def validate() -> None:
    import numpy as np
    import torch

    projection = load_pca(_pca_path(8))
    if int(projection["n_components"]) != 8 or bool(projection.get("whiten")):
        raise SystemExit("PCA-8 checkpoint is not an unwhitened 8-D slice")
    if expected_euler_steps(0.6, 10) != 6 or expected_euler_steps(1.0, 10) != 10:
        raise SystemExit("Euler step counts for t0=0.6/1.0 are wrong")
    noise = torch.randn(1, 50, 32)
    prior = torch.ones_like(noise)
    mixed = mix_start_state(prior, noise, 1.0)
    if not torch.equal(mixed, noise):
        raise SystemExit("t0=1.0 did not keep the noise")
    mixed06 = mix_start_state(prior, noise, 0.6)
    if not torch.allclose(mixed06, 0.4 * prior + 0.6 * noise):
        raise SystemExit("t0=0.6 mix is not 0.4 prior + 0.6 noise")

    def denoise(state, time):
        del time
        return torch.zeros_like(state)

    out, steps = integrate_from_start_time(denoise, mixed, 1.0, num_steps=10)
    if steps != 10 or not torch.equal(out, noise):
        raise SystemExit("t0=1.0 did not reproduce a zero-velocity unsteered sampler")
    keys = np.eye(8, dtype=np.float32)
    actions = np.zeros((8, 50, 32), dtype=np.float32)
    actions[:, :, :4] = np.linspace(0, 1, 50)[None, :, None]
    prior_np, info = plan_elite_action(keys[0], keys, actions, config=HOLDOUT_RTS)
    if abs(float(info["weights"].sum()) - 1.0) > 1e-6:
        raise SystemExit("elite weights do not sum to one")
    if prior_np.shape != (50, 32):
        raise SystemExit(f"elite prior shape {prior_np.shape}")
    print("HOLDOUT10_RTS_VALIDATE_OK", flush=True)


def _episode_metrics(adapter: RetrieveThenSteerAdapter, actions) -> dict:
    import numpy as np

    plans = adapter.plan_log
    executed = np.asarray(actions, dtype=np.float32)
    if executed.ndim == 3:
        executed = executed[0]
    variation = action_variation(executed[:, :4] if executed.shape[-1] >= 4 else executed)
    gripper = action_variation(executed[:, 3:4]) if executed.shape[-1] >= 4 else {}
    return {
        "n_replans": adapter.n_chunks,
        "n_flow_evals": adapter.n_flow_evals,
        "mean_retrieval_s": _mean([float(row["retrieval_s"]) for row in plans]),
        "mean_dtw_s": _mean([float(row["dtw_s"]) for row in plans]),
        "mean_planning_s": _mean([float(row["planning_s"]) for row in plans]),
        "xyz_rms_delta": variation.get("rms_delta"),
        "xyz_rms_delta2": variation.get("rms_delta2"),
        "gripper_rms_delta": gripper.get("rms_delta"),
        "plans": plans,
    }


def write_figure(held_out: list[str], summary: dict) -> Path:
    import matplotlib.pyplot as plt
    import numpy as np

    tasks = held_out
    ours = [summary["tasks"][task]["ours"]["success_rate"] for task in tasks]
    rts = [summary["tasks"][task]["rts"]["success_rate"] for task in tasks]
    base = [summary["tasks"][task]["base"]["success_rate"] for task in tasks]
    x = np.arange(len(tasks))
    width = 0.25
    figure, axis = plt.subplots(figsize=(12, 4.5))
    axis.bar(x - width, base, width, label="Base A20")
    axis.bar(x, ours, width, label="Ours PCA-8")
    axis.bar(x + width, rts, width, label="RtS PCA-8")
    axis.set_xticks(x, [task.replace("-v3", "") for task in tasks], rotation=30, ha="right")
    axis.set_ylabel("Success")
    axis.set_ylim(0, 1)
    axis.legend()
    axis.set_title("Holdout E50 PCA-8: ours vs RtS-adapted")
    figure.tight_layout()
    path = _output() / "diagnostics" / "per_task_success.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120)
    plt.close(figure)
    return path


def write_report(held_out: list[str]) -> Path:
    tasks = {}
    ours_rows = []
    rts_rows = []
    lines = [
        "# Holdout Retrieve-then-Steer (PCA-8, fixed guidance)",
        "",
        f"**{LABEL}.** Nested seed-0 target-task E50, PCA-8 keys, frozen SmolVLA, replan 20. "
        "Ours is the existing intention_k3 velocity-steering PCA-8 run. RtS uses cosine top-10, "
        "DTW drop 0.5, elite softmax τ=0.05, and intermediate initialization at t0=0.6. "
        "This is not a reproduction of the published online VLAC system.",
        "",
        "Adaptations: SmolVLA instead of π0.5; PCA-8 instead of the original retrieval features; "
        "no similarity threshold or phase filter; paper's best reported fixed t0 instead of "
        "confidence-adaptive initialization; fixed expert memory instead of online success memory.",
        "",
        "| Task | Base A20 | Ours PCA-8 | RtS PCA-8 | Ours − RtS |",
        "|---|---:|---:|---:|---:|",
    ]
    for task in held_out:
        base = _base_a20(task)
        ours = _rate(read_jsonl(_ours_path(task)) if _ours_path(task).exists() else [])
        rts = _rate(read_jsonl(_eval_path(task)) if _eval_path(task).exists() else [])
        delta = None
        if ours["n_episodes"] == EPISODES and rts["n_episodes"] == EPISODES:
            delta = ours["success_rate"] - rts["success_rate"]
        tasks[task] = {"tier": tier_of(task), "base": base, "ours": ours, "rts": rts}
        ours_rows.extend(read_jsonl(_ours_path(task)) if _ours_path(task).exists() else [])
        rts_rows.extend(read_jsonl(_eval_path(task)) if _eval_path(task).exists() else [])
        def cell(item: dict) -> str:
            if not item["n_episodes"]:
                return "—"
            return f"{item['n_success']}/{item['n_episodes']}"

        delta_cell = "—" if delta is None else f"{delta:+.3f}"
        lines.append(
            f"| `{task}` | {cell(base)} | {cell(ours)} | {cell(rts)} | {delta_cell} |"
        )
    complete = all(tasks[task]["rts"]["n_episodes"] == EPISODES for task in held_out)
    # left is the baseline (RtS); rescued is an ours-only success.
    paired = paired_counts(rts_rows, ours_rows) if complete else {"n_paired": 0, "rescued": 0, "lost": 0}
    macros = None
    if complete:
        macros = {
            "base": sum(tasks[task]["base"]["success_rate"] for task in held_out) / len(held_out),
            "ours": sum(tasks[task]["ours"]["success_rate"] for task in held_out) / len(held_out),
            "rts": sum(tasks[task]["rts"]["success_rate"] for task in held_out) / len(held_out),
        }
        lines += [
            "",
            f"Macro: base {macros['base']:.3f}, ours PCA-8 {macros['ours']:.3f}, "
            f"RtS PCA-8 {macros['rts']:.3f}, ours − RtS {macros['ours'] - macros['rts']:+.3f}.",
            f"Paired n={paired['n_paired']}: ours rescues {paired['rescued']}, loses {paired['lost']}.",
        ]
    ours_lat = _mean([float(row["mean_planning_s"]) for row in ours_rows if row.get("mean_planning_s") is not None])
    rts_lat = _mean([float(row["mean_planning_s"]) for row in rts_rows if row.get("mean_planning_s") is not None])
    ours_ret = _mean([float(row["mean_retrieval_s"]) for row in ours_rows if row.get("mean_retrieval_s") is not None])
    rts_ret = _mean([float(row["mean_retrieval_s"]) for row in rts_rows if row.get("mean_retrieval_s") is not None])
    rts_flow = _mean([float(row["n_flow_evals"]) / max(int(row.get("n_replans") or 0), 1) for row in rts_rows if row.get("n_flow_evals") is not None])
    lines += [
        "",
        "| Method | Success | Retrieval latency | Planning latency | Flow evaluations / replan |",
        "|---|---:|---:|---:|---:|",
    ]
    if macros:
        lines.append(
            f"| Ours PCA-8 | {macros['ours']:.3f} | "
            f"{'—' if ours_ret is None else f'{ours_ret:.4f}s'} | "
            f"{'—' if ours_lat is None else f'{ours_lat:.4f}s'} | 10 plus intention first-step |"
        )
        lines.append(
            f"| RtS PCA-8 | {macros['rts']:.3f} | "
            f"{'—' if rts_ret is None else f'{rts_ret:.4f}s'} | "
            f"{'—' if rts_lat is None else f'{rts_lat:.4f}s'} | "
            f"{'—' if rts_flow is None else f'{rts_flow:.2f}'} |"
        )
    lines += [
        "",
        "Do not read this as a comparison against the complete published RtS framework.",
        "",
    ]
    summary = {
        "protocol": PROTOCOL,
        "label": LABEL,
        "complete": complete,
        "macros": macros,
        "paired": paired,
        "tasks": tasks,
    }
    if complete:
        write_figure(held_out, {"tasks": tasks})
        summary["figure"] = str(_output() / "diagnostics" / "per_task_success.png")
    report = reports_dir() / "general_task_benchmark" / "holdout10_retrieve_then_steer.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n")
    (_output() / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(report.read_text(), flush=True)
    return report


def evaluate(args) -> None:
    import yaml

    held_out = _held_out()
    tasks = list(args.tasks) if args.tasks else list(held_out)
    for task in tasks:
        if task not in held_out:
            raise SystemExit(f"{task} is not a seed-42 holdout task")
    config = yaml.safe_load((ROOT / "configs" / "general_task_benchmark.yaml").read_text())
    transform = _key_transform(OURS_ENCODER, 0)
    (_output() / "config.json").write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "label": LABEL,
                "held_out": held_out,
                "encoder": OURS_ENCODER,
                "memory": "nested target-task E50 seed 0",
                "replan": REPLAN_INTERVAL,
                "rts": HOLDOUT_RTS,
                "ours": "intention_k3 pca8 E50 reused",
                "path_invariant_scale": False,
            },
            indent=2,
        )
        + "\n"
    )
    for task in tasks:
        dataset = dataset_dir_for(task)
        manifest = load_manifest(dataset / "manifest.json")
        online_ids = list(manifest["roles"]["online_eval"])[:EPISODES]
        log_path = _eval_path(task)
        if _complete(log_path, online_ids) is not None:
            print(f"skip {task}", flush=True)
            write_report(held_out)
            continue
        if not _ours_path(task).exists() or _complete(_ours_path(task), online_ids) is None:
            raise SystemExit(f"missing complete PCA-8 ours run {_ours_path(task)}")
        bank = pca8_bank(task, manifest)
        assert_episode_roles_disjoint(list(dict.fromkeys(bank["episode_id"])), online_ids)
        runtime = load_runtime(task, config["policy"], args.device)
        policy = runtime["policy"]
        if int(policy.config.chunk_size) != CHUNK:
            raise SystemExit(f"{task} chunk size is {policy.config.chunk_size}")
        policy.config.n_action_steps = REPLAN_INTERVAL
        policy.reset()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        done = {row["episode_id"] for row in (read_jsonl(log_path) if log_path.exists() else [])}
        try:
            for episode_id in online_ids:
                if episode_id in done:
                    continue
                record = manifest["episodes"][episode_id]
                adapter = RetrieveThenSteerAdapter(
                    policy,
                    bank["z"].detach().cpu().numpy(),
                    bank["action_chunk"].detach().cpu().numpy(),
                    key_transform=transform,
                    episode_ids=list(bank["episode_id"]),
                    timesteps=[int(value) for value in bank["timestep"].tolist()],
                )
                adapter.install()
                try:
                    episode = _rollout(
                        runtime,
                        int(record["seed"]),
                        int(record["seed"]),
                        None,
                        expected_fingerprint=str(record["config_fingerprint"]),
                        fingerprint_version=int(
                            record.get("fingerprint_version") or manifest.get("fingerprint_version") or 1
                        ),
                        task=task,
                        return_actions=True,
                    )
                    extras = _episode_metrics(adapter, episode["action"])
                finally:
                    adapter.uninstall()
                stored = {
                    "protocol": PROTOCOL,
                    "method": LABEL,
                    "encoder": OURS_ENCODER,
                    "task": task,
                    "memory_size": 50,
                    "episode_id": episode_id,
                    "seed": int(record["seed"]),
                    "success": bool(episode["success"]),
                    "n_steps": int(episode["n_steps"]),
                    "n_memory_episodes": len(set(bank["episode_id"])),
                    "n_memory_windows": len(bank["episode_id"]),
                    "embedding_dim": 8,
                    **{key: extras[key] for key in extras if key != "plans"},
                }
                append_unique_jsonl(log_path, stored, "episode_id")
                ( _output() / "diagnostics" / task ).mkdir(parents=True, exist_ok=True)
                plan_path = _output() / "diagnostics" / task / f"{episode_id}.json"
                plan_path.write_text(json.dumps(extras["plans"], indent=2) + "\n")
                print(
                    f"rts E50 {task} {episode_id}: success={stored['success']} steps={stored['n_steps']} "
                    f"flow={stored['n_flow_evals']}",
                    flush=True,
                )
            if _complete(log_path, online_ids) is None:
                raise SystemExit(f"{log_path} is still incomplete")
        finally:
            runtime["env"].close()
        write_report(held_out)
    write_report(held_out)


def main() -> int:
    _silence_rollout_progress()
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mode", choices=("report", "validate", "smoke", "eval"), default="eval")
    parser.add_argument("--tasks", nargs="*", default=None)
    args = parser.parse_args()
    apply_default_env()
    _output().mkdir(parents=True, exist_ok=True)
    write_provenance()
    held_out = _held_out()
    if args.mode == "report":
        write_report(held_out)
        return 0
    if args.mode == "validate":
        validate()
        return 0
    if args.mode == "smoke":
        args.tasks = list(args.tasks or SMOKE_TASKS)
    evaluate(args)
    print("HOLDOUT10_RTS_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
