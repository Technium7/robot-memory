#!/usr/bin/env python3
"""Holdout10 representation ablation: Last-H vs random-64 vs PCA-64 vs EMA compressor.

PCA is fit on compressor_train of the 40 training tasks only. Random projection
uses seed 0. Nested target-task memories and intention_k3 match the Last-H
size sweep. Frozen SmolVLA. Do not pass --path-invariant-scale.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robot_memory.adaptive_steering import EXPONENT_CAP, EXPONENT_FLOOR, gamma_schedule, steering_exponent  # noqa: E402
from robot_memory.continual import (  # noqa: E402
    REPLAN_INTERVAL,
    assert_episode_roles_disjoint,
    materialize_condition,
    nested_memory_episodes,
)
from robot_memory.features import load_episode_arrays, load_windows  # noqa: E402
from robot_memory.general_benchmark import append_unique_jsonl, read_jsonl  # noqa: E402
from robot_memory.linear_projections import (  # noqa: E402
    DEFAULT_PROJECTION_WIDTH,
    apply_pca,
    apply_random,
    fit_pca,
    last_h_rows,
    load_pca,
    load_random,
    random_projection_matrix,
    save_pca,
    save_random,
    slice_pca,
)
from robot_memory.manifest import load_manifest  # noqa: E402
from robot_memory.memory_bank import (  # noqa: E402
    assert_same_memory_contents,
    embed_rows,
    load_bank,
    pooled_last_h_matrix,
    projected_hidden_bank,
    save_bank,
)
from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402
from robot_memory.policy_runtime import action_norm_signature, load_runtime  # noqa: E402
from robot_memory.retrieved_steering import CosineRetriever, RetrievedActionSteerer  # noqa: E402
from robot_memory.task_roster import tier_of  # noqa: E402
from robot_memory.tasks import dataset_dir_for  # noqa: E402
from eval_cross_task_smoothness import _silence_rollout_progress  # noqa: E402
from eval_ema_holdout10_e50_full_h import _base_a20  # noqa: E402
from eval_ema_holdout10_one_memory import ACQUISITION_SEED, EPISODES, _held_out, _mean, _rate  # noqa: E402
from eval_ema_intention_m50 import CANDIDATES, CHUNK, HORIZON, MEMORY_SCALE, STEER_STEPS, _make_steerer, _plans  # noqa: E402
from eval_kv_steering import _load_encoder, _rollout  # noqa: E402
from eval_schedule_grid import _complete  # noqa: E402
from run_ema_compressor_task_holdout import (  # noqa: E402
    compressor_checkpoint_name,
    compressor_output,
    holdout_root,
)

PROTOCOL = "holdout10-representation-ablation"
SIZES = (1, 5, 10, 50)
PROJECTION_WIDTHS = (2, 4, 8, 16, 32, 64)
COMPRESSOR_WIDTHS = (2, 4)
NEW_METHODS = tuple(f"{kind}{width}" for width in PROJECTION_WIDTHS for kind in ("pca", "random"))
RANDOM_SEED = 0


def _output() -> Path:
    return results_dir() / "general_task_benchmark" / "holdout10_representation_ablation"


def _method_kind(method: str) -> tuple[str, int]:
    for kind in ("pca", "random", "compressor"):
        if method.startswith(kind):
            return kind, int(method.removeprefix(kind))
    raise ValueError(method)


def _method_width(method: str) -> int:
    return _method_kind(method)[1]


def _pca_path(width: int = 64) -> Path:
    return _output() / "projections" / f"pca{int(width)}.npz"


def _random_path(width: int = 64, seed: int = RANDOM_SEED) -> Path:
    return _output() / "projections" / f"random{int(width)}_seed{seed}.npz"


def _compressor_path(task: str, size: int) -> Path:
    return holdout_root() / "memory_sizes" / "intention_k3" / f"n{size}" / f"{task}.jsonl"


def _last_h_path(task: str, size: int) -> Path:
    if size == 50:
        return holdout_root() / "e50_full_h" / f"{task}.jsonl"
    return holdout_root() / "e_full_h" / f"n{size}" / f"{task}.jsonl"


def _eval_path(method: str, size: int, task: str, *, exponent: str) -> Path:
    folder = "fixed_exponent" if exponent == "fixed" else method
    return _output() / "eval" / folder / f"n{size}" / f"{task}.jsonl"


def _train_tasks() -> list[str]:
    selection = json.loads((holdout_root() / "selection.json").read_text())
    held = set(_held_out())
    train = list(selection["train_tasks"])
    if set(train) & held:
        raise SystemExit("PCA train roster overlaps held-out tasks")
    if len(train) != 40:
        raise SystemExit(f"expected 40 train tasks, got {len(train)}")
    return train


def _train_last_h_batches():
    from robot_memory.manifest import load_manifest as load_task_manifest

    for task in _train_tasks():
        dataset = dataset_dir_for(task)
        manifest = load_task_manifest(dataset / "manifest.json")
        split = load_windows(
            dataset,
            manifest,
            "compressor_train",
            allowed=("compressor_train",),
            feature_dirname="features_last_h",
        )
        yield last_h_rows(split.features).numpy(), task


def fit_projections(random_seed: int = RANDOM_SEED) -> None:
    output = _output() / "projections"
    output.mkdir(parents=True, exist_ok=True)
    train_tasks = _train_tasks()
    if not _pca_path(64).exists():
        per_task = {}

        def batches():
            for hidden, task in _train_last_h_batches():
                per_task[task] = int(hidden.shape[0])
                print(f"pca train {task}: {hidden.shape[0]} windows", flush=True)
                yield hidden

        projection = fit_pca(batches, n_components=64, random_state=0)
        if set(per_task) != set(train_tasks):
            raise SystemExit(f"PCA saw {sorted(per_task)} not the 40 train tasks")
        digest = save_pca(
            _pca_path(64),
            projection,
            extra={"train_tasks": train_tasks, "per_task_rows": per_task},
        )
        print(
            f"wrote {_pca_path(64)} explained={projection['total_explained_variance_ratio']:.4f} sha={digest}",
            flush=True,
        )
    else:
        print(f"reuse {_pca_path(64)}", flush=True)
    full = load_pca(_pca_path(64))
    for width in PROJECTION_WIDTHS:
        path = _pca_path(width)
        if path.exists() and width != 64:
            print(f"reuse {path}", flush=True)
            continue
        if width == 64:
            continue
        sliced = slice_pca(full, width)
        digest = save_pca(
            path,
            sliced,
            extra={"train_tasks": full.get("train_tasks"), "per_task_rows": full.get("per_task_rows")},
        )
        print(f"wrote {path} explained={sliced['total_explained_variance_ratio']:.4f} sha={digest}", flush=True)
    for width in PROJECTION_WIDTHS:
        path = _random_path(width, random_seed)
        if path.exists():
            print(f"reuse {path}", flush=True)
            continue
        weight = random_projection_matrix(random_seed, n_components=width)
        digest = save_random(path, weight, seed=random_seed)
        print(f"wrote {path} sha={digest}", flush=True)


def _compressor_checkpoint(width: int) -> Path:
    return compressor_output(width) / "checkpoints" / f"{compressor_checkpoint_name(width)}.pt"


def _load_narrow_compressor(width: int, device: str):
    path = _compressor_checkpoint(width)
    if not path.exists():
        raise SystemExit(f"missing holdout compressor {path}")
    module = _load_encoder(path.parent.parent, "last_h", device, checkpoint_path=path)
    if int(getattr(module, "embedding_dim", -1)) != int(width):
        raise SystemExit(f"{path} is not {width}-D")
    if not getattr(module, "ema_centered", False) or getattr(module, "center_mean", None) is None:
        raise SystemExit(f"{path} did not load an EMA mean")
    if int(module.center_mean.numel()) != int(width):
        raise SystemExit(f"{path} EMA mean has {module.center_mean.numel()} dims")
    return module


def _compressor_bank(task: str, method: str, hidden_pool: dict, memory_ids: list[str], module, manifest: dict, device: str) -> dict:
    import torch

    size = len(memory_ids)
    width = _method_width(method)
    path = _output() / "banks" / method / f"{task}_e{size}.npz"
    reference = materialize_condition(hidden_pool, memory_ids)
    if path.exists():
        bank = load_bank(path)
        assert_same_memory_contents(bank, {**reference, "z": bank["z"]})
        if int(bank["z"].shape[-1]) != width:
            raise SystemExit(f"{path} is not {width}-D")
        return bank
    hidden = reference["z"]
    if hidden.ndim != 2:
        raise SystemExit(f"{task} last-H pool has shape {tuple(hidden.shape)}")
    features = hidden.unsqueeze(1).contiguous()
    encoded = embed_rows(module, "last_h", features, device)
    if int(encoded.shape[-1]) != width:
        raise SystemExit(f"{task} {method} encoded dim {encoded.shape[-1]}")
    arrays = projected_hidden_bank(reference, encoded)
    arrays["task_id"] = list(reference["task_id"])
    if not torch.allclose(arrays["action_chunk"], reference["action_chunk"]):
        raise SystemExit(f"{task} {method} n={size} changed action chunks")
    save_bank(
        path,
        arrays,
        {
            "name": f"{task}_e{size}_{method}",
            "encoder": "last_h",
            "compressor": str(_compressor_checkpoint(width)),
            "nested_size": size,
            "acquisition_seed": ACQUISITION_SEED,
            "embedding_dim": width,
            "ema_centered": True,
        },
        manifest=manifest,
    )
    return load_bank(path)


def _key_transform(method: str, random_seed: int):
    width = _method_width(method)
    if method.startswith("pca"):
        projection = load_pca(_pca_path(width))
        return lambda hidden, projection=projection: apply_pca(hidden, projection)
    if method.startswith("random"):
        weight, _sidecar = load_random(_random_path(width, random_seed))
        return lambda hidden, weight=weight: apply_random(hidden, weight)
    raise ValueError(method)


def _hidden_pool(task: str, pool: dict, expert_ids: list[str], manifest: dict) -> dict:
    import torch

    path = _output() / "banks" / f"{task}_e{max(SIZES)}_last_h.npz"
    if path.exists():
        bank = load_bank(path)
        if set(bank["episode_id"]) != set(expert_ids) or len(set(bank["episode_id"])) != max(SIZES):
            raise SystemExit(f"{path} episode ids do not match nested E{max(SIZES)}")
        return bank
    reference = materialize_condition(pool, expert_ids)
    dataset = dataset_dir_for(task)
    episodes = {episode_id: load_episode_arrays(dataset, episode_id, "features_last_h") for episode_id in expert_ids}
    hidden = pooled_last_h_matrix(reference, episodes)
    arrays = {
        "z": hidden.contiguous(),
        "action_chunk": reference["action_chunk"].float().contiguous(),
        "episode_id": list(reference["episode_id"]),
        "timestep": [int(value) for value in reference["timestep"].tolist()],
        "task_id": list(reference["task_id"]),
    }
    if not torch.allclose(arrays["action_chunk"], reference["action_chunk"]):
        raise SystemExit(f"{task} last-H bank changed action chunks")
    save_bank(
        path,
        arrays,
        {
            "name": f"{task}_e{max(SIZES)}_unnormalized_last_h",
            "encoder": "last_h_unnormalized",
            "nested_size": max(SIZES),
            "acquisition_seed": ACQUISITION_SEED,
        },
        manifest=manifest,
    )
    print(f"wrote {path}: {len(expert_ids)} episodes dim={int(hidden.shape[-1])}", flush=True)
    return load_bank(path)


def _projected_bank(task: str, method: str, hidden_pool: dict, memory_ids: list[str], transform, manifest: dict) -> dict:
    import torch

    size = len(memory_ids)
    path = _output() / "banks" / method / f"{task}_e{size}.npz"
    reference = materialize_condition(hidden_pool, memory_ids)
    if path.exists():
        bank = load_bank(path)
        assert_same_memory_contents(bank, {**reference, "z": bank["z"]})
        if int(bank["z"].shape[-1]) != _method_width(method):
            raise SystemExit(f"{path} is not {_method_width(method)}-D")
        return bank
    encoded = transform(reference["z"])
    if int(encoded.shape[-1]) != _method_width(method):
        raise SystemExit(f"{task} {method} encoded dim {encoded.shape[-1]}")
    arrays = projected_hidden_bank(reference, encoded)
    arrays["task_id"] = list(reference["task_id"])
    if not torch.allclose(arrays["action_chunk"], reference["action_chunk"]):
        raise SystemExit(f"{task} {method} n={size} changed action chunks")
    save_bank(
        path,
        arrays,
        {
            "name": f"{task}_e{size}_{method}",
            "encoder": method,
            "compressor": None,
            "nested_size": size,
            "acquisition_seed": ACQUISITION_SEED,
        },
        manifest=manifest,
    )
    return load_bank(path)


def _make_projected_steerer(runtime, bank, rate: float, transform, *, exponent: str):
    import torch

    from eval_ema_intention_m50 import DIRECTION_STATS
    from robot_memory.intent_steering import IntentionReranker

    policy = runtime["policy"]
    mean_std = action_norm_signature(runtime["normalizer"])
    mean = torch.tensor(mean_std["mean"][:4], dtype=torch.float32)
    std = torch.tensor(mean_std["std"][:4], dtype=torch.float32)
    retriever = CosineRetriever(
        bank["z"],
        bank["action_chunk"],
        episode_ids=list(bank["episode_id"]),
        task_ids=list(bank["task_id"]),
        timesteps=[int(value) for value in bank["timestep"].tolist()],
        allowed_tasks=None,
        center_mean=None,
        top_k=1,
        mode="top1",
    )
    reranker = IntentionReranker(
        retriever,
        signal="direction",
        stats=DIRECTION_STATS,
        mean=mean,
        std=std,
        horizon=HORIZON,
        candidate_m=CANDIDATES,
        blend="top1",
        abstain=False,
    )
    if exponent == "fixed":
        schedule_from_cosine = lambda cosine, success_rate=rate: steering_exponent(success_rate, None)
    else:
        schedule_from_cosine = lambda cosine, success_rate=rate: steering_exponent(success_rate, cosine)
    return RetrievedActionSteerer(
        policy,
        None,
        "projected_h",
        reranker,
        beta=1.0,
        schedule=gamma_schedule(rate),
        schedule_from_cosine=schedule_from_cosine,
        steer_steps=STEER_STEPS,
        record_plans=True,
        memory_scale=MEMORY_SCALE,
        action_mean=mean,
        action_std=std,
        key_transform=transform,
    )


def _diagnostics(plans: list[dict]) -> dict:
    def values(name: str) -> list[float]:
        return [float(row[name]) for row in plans if row.get(name) is not None]

    return {
        "mean_selected_cosine": _mean(values("selected_cosine")),
        "mean_top1_cosine": _mean(values("top1_cosine")),
        "mean_selected_rank": _mean(
            [float(row["selected_prefix_rank"]) for row in plans if row.get("selected_prefix_rank") is not None]
        ),
        "mean_gamma_exponent": _mean(values("gamma_exponent")),
        "mean_intention_agreement": _mean(
            [float(row["selected_direction"]) for row in plans if row.get("selected_direction") is not None]
        ),
        "mean_retrieval_s": _mean([float(row["retrieval_s"]) for row in plans if row.get("retrieval_s") is not None]),
        "mean_planning_s": _mean([float(row["planning_s"]) for row in plans if row.get("planning_s") is not None]),
    }


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    if n < 1:
        return None, None
    p = successes / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / den
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return center - margin, center + margin


def paired_counts(left: list[dict], right: list[dict]) -> dict:
    """Discordant episodes of ``right`` against ``left``.

    ``rescued`` counts episodes that ``right`` solves and ``left`` misses.
    ``lost`` counts the opposite. Pass the baseline as ``left`` and the
    method being described as ``right``.
    """
    by_left = {row["episode_id"]: bool(row["success"]) for row in left}
    by_right = {row["episode_id"]: bool(row["success"]) for row in right}
    shared = sorted(set(by_left) & set(by_right))
    rescued = sum(1 for episode_id in shared if by_right[episode_id] and not by_left[episode_id])
    lost = sum(1 for episode_id in shared if by_left[episode_id] and not by_right[episode_id])
    return {"n_paired": len(shared), "rescued": rescued, "lost": lost}


def write_report(held_out: list[str]) -> Path:
    methods = ("full_h", "random64", "pca64", "compressor")
    lines = [
        "# Holdout representation ablation",
        "",
        "Same nested seed-0 target-task prefixes and `intention_k3` (replan 20, steer 25, "
        "weight 1.0). PCA widths are prefixes of one 64-D fit on `compressor_train` of the "
        "40 training tasks. Each random width is a seed-0 Gaussian matrix with variance "
        "`1/k`. Last-H and the 64-D compressor numbers are reused from the existing size "
        "sweep. Compressors at dim 2 and 4 are new 40-task holdout EMA trainings. "
        f"Default retrieval key is PCA-{DEFAULT_PROJECTION_WIDTH}. "
        "Memory is nested same-task prefixes, not the shared 35-task bank.",
        "",
        "| Memory size | Raw Last-H | Random-64 | PCA-64 | Learned compressor |",
        "|---|---:|---:|---:|---:|",
    ]
    summary = {
        "protocol": PROTOCOL,
        "sizes": list(SIZES),
        "widths": list(PROJECTION_WIDTHS),
        "compressor_widths": list(COMPRESSOR_WIDTHS),
        "tasks": [],
        "macros": {},
    }
    pca = load_pca(_pca_path(64)) if _pca_path(64).exists() else {}
    if pca:
        lines.insert(
            3,
            f"PCA-64 retains {float(pca['total_explained_variance_ratio']):.1%} of training variance "
            f"({int(pca['n_train_rows'])} windows, sha `{pca.get('sha256', '')[:12]}`).",
        )
        lines.insert(4, "")

    def rate_for(method: str, size: int, task: str) -> dict:
        if method == "compressor":
            return _rate(read_jsonl(_compressor_path(task, size)))
        if method == "full_h":
            return _rate(read_jsonl(_last_h_path(task, size)))
        return _rate(read_jsonl(_eval_path(method, size, task, exponent="adaptive")))

    def cell(item: dict) -> str:
        if not item["n_episodes"]:
            return "—"
        return f"{item['success_rate']:.3f}"

    for size in SIZES:
        rates = {method: [rate_for(method, size, task) for task in held_out] for method in methods}
        complete = all(item["n_episodes"] == EPISODES for method in methods for item in rates[method])
        if complete:
            macros = {method: sum(item["success_rate"] for item in rates[method]) / len(held_out) for method in methods}
            summary["macros"][str(size)] = macros
            lines.append(
                "| "
                + " | ".join(
                    [f"E{size}"] + [f"{macros[method]:.3f}" for method in methods]
                )
                + " |"
            )
        else:
            lines.append(f"| E{size} | — | — | — | — |")

    lines += ["", "## Per-task adaptive exponent", ""]
    for size in SIZES:
        lines += [
            f"### E{size}",
            "",
            "| Task | Tier | Base A20 | Raw Last-H | Random-64 | PCA-64 | Compressor |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for task in held_out:
            base = _base_a20(task)
            row = {
                "task": task,
                "tier": tier_of(task),
                "size": size,
                "base_a20": base,
                "methods": {method: rate_for(method, size, task) for method in methods},
            }
            summary["tasks"].append(row)
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{task}`",
                        tier_of(task),
                        f"{base['n_success']}/{base['n_episodes']}" if base["n_episodes"] else "—",
                        *[
                            f"{row['methods'][method]['n_success']}/{row['methods'][method]['n_episodes']}"
                            if row["methods"][method]["n_episodes"]
                            else "—"
                            for method in methods
                        ],
                    ]
                )
                + " |"
            )
        lines.append("")

    lines += [
        "## E50 embedding width",
        "",
        "| Dim | Random | PCA | Learned compressor | Raw Last-H |",
        "|---|---:|---:|---:|---:|",
    ]
    last_h = [rate_for("full_h", 50, task) for task in held_out]
    last_h_macro = sum(item["success_rate"] for item in last_h) / len(held_out) if all(item["n_episodes"] == EPISODES for item in last_h) else None

    def compressor_at(width: int) -> dict | None:
        if width in COMPRESSOR_WIDTHS:
            rates = [rate_for(f"compressor{width}", 50, task) for task in held_out]
        elif width == 64:
            rates = [rate_for("compressor", 50, task) for task in held_out]
        else:
            return None
        if not all(item["n_episodes"] == EPISODES for item in rates):
            return None
        return {"success_rate": sum(item["success_rate"] for item in rates) / len(held_out)}

    width_macros = {}
    for width in PROJECTION_WIDTHS:
        random_rates = [rate_for(f"random{width}", 50, task) for task in held_out]
        pca_rates = [rate_for(f"pca{width}", 50, task) for task in held_out]
        complete = all(item["n_episodes"] == EPISODES for item in random_rates + pca_rates)
        compressor_macro = compressor_at(width)
        last_h_cell = "—" if last_h_macro is None else f"{last_h_macro:.3f}"
        compressor_cell = "—" if compressor_macro is None else f"{compressor_macro['success_rate']:.3f}"
        if complete:
            random_macro = sum(item["success_rate"] for item in random_rates) / len(held_out)
            pca_macro = sum(item["success_rate"] for item in pca_rates) / len(held_out)
            width_macros[str(width)] = {
                "random": random_macro,
                "pca": pca_macro,
                "compressor": None if compressor_macro is None else compressor_macro["success_rate"],
            }
            lines.append(f"| {width} | {random_macro:.3f} | {pca_macro:.3f} | {compressor_cell} | {last_h_cell} |")
        else:
            width_macros[str(width)] = {
                "random": None,
                "pca": None,
                "compressor": None if compressor_macro is None else compressor_macro["success_rate"],
            }
            lines.append(f"| {width} | — | — | {compressor_cell} | {last_h_cell} |")
    lines.append("")
    summary["e50_width_macros"] = width_macros
    report = reports_dir() / "general_task_benchmark" / "holdout10_representation_ablation.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n")
    (_output() / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(report.read_text(), flush=True)
    return report


def run_offline(held_out: list[str], random_seed: int) -> None:
    import torch

    from robot_memory.retrieval_eval import score_retrieval

    output = _output() / "offline_retrieval"
    output.mkdir(parents=True, exist_ok=True)
    pca = load_pca(_pca_path(64))
    weight, _ = load_random(_random_path(64, random_seed))
    rows = []
    for task in held_out:
        dataset = dataset_dir_for(task)
        manifest = load_manifest(dataset / "manifest.json")
        queries = load_windows(
            dataset,
            manifest,
            "retrieval_test",
            allowed=("retrieval_test",),
            feature_dirname="features_last_h",
        )
        hidden_q = last_h_rows(queries.features)
        pool = load_bank(holdout_root() / "banks" / task / "m300.npz")
        unique = list(dict.fromkeys(pool["episode_id"]))
        nested = nested_memory_episodes(unique, SIZES, ACQUISITION_SEED)
        hidden_pool = _hidden_pool(task, pool, nested[max(SIZES)], manifest)
        memory = materialize_condition(hidden_pool, nested[50])
        encodings = {
            "full_h": (
                torch.nn.functional.normalize(hidden_q, dim=-1),
                torch.nn.functional.normalize(memory["z"], dim=-1),
            ),
            "pca64": (apply_pca(hidden_q, pca), apply_pca(memory["z"], pca)),
            "random64": (apply_random(hidden_q, weight), apply_random(memory["z"], weight)),
        }
        last_h_idx = (encodings["full_h"][0] @ encodings["full_h"][1].T).argmax(dim=-1)
        for name, (query_z, bank_z) in encodings.items():
            metrics = score_retrieval(query_z, queries.actions, bank_z, memory["action_chunk"])
            retrieved = (query_z @ bank_z.T).argmax(dim=-1)
            metrics["top1_agreement_with_last_h"] = float((retrieved == last_h_idx).float().mean().item())
            metrics["method"] = name
            metrics["task"] = task
            rows.append(metrics)
            print(f"offline {task} {name}: dtw={metrics['mean_dtw']:.4f} r@1={metrics['recall_at_1']:.3f}", flush=True)
    (output / "summary.json").write_text(json.dumps({"queries": "retrieval_test", "memory": "E50", "rows": rows}, indent=2) + "\n")


def run_efficiency() -> None:
    import torch

    output = _output() / "efficiency"
    output.mkdir(parents=True, exist_ok=True)
    pca = load_pca(_pca_path(64))
    weight, _ = load_random(_random_path(64, RANDOM_SEED))
    query = torch.randn(1, 960)
    rows = []
    for n in (1_000, 10_000, 100_000, 1_000_000):
        bank64 = torch.nn.functional.normalize(torch.randn(n, 64), dim=-1)
        bank960 = torch.nn.functional.normalize(torch.randn(min(n, 100_000), 960), dim=-1)
        for name, dim, bank, encode in (
            ("full_h", 960, bank960, lambda q: torch.nn.functional.normalize(q, dim=-1)),
            ("pca64", 64, bank64, lambda q: apply_pca(q, pca)),
            ("random64", 64, bank64, lambda q: apply_random(q, weight)),
        ):
            if name == "full_h" and n > bank.shape[0]:
                continue
            started = time.perf_counter()
            for _ in range(20):
                encode(query)
            encode_ms = (time.perf_counter() - started) * 1000 / 20
            z = torch.nn.functional.normalize(encode(query), dim=-1)
            started = time.perf_counter()
            for _ in range(20):
                z @ bank.T
            retrieve_ms = (time.perf_counter() - started) * 1000 / 20
            rows.append(
                {
                    "method": name,
                    "n_windows": int(bank.shape[0]),
                    "requested_windows": n,
                    "synthetic": True,
                    "encode_ms": encode_ms,
                    "retrieve_ms": retrieve_ms,
                    "key_bytes": int(bank.shape[0] * dim * 4),
                    "action_bytes": int(bank.shape[0] * 50 * 4 * 4),
                }
            )
    (output / "summary.json").write_text(json.dumps({"rows": rows}, indent=2) + "\n")
    print(json.dumps(rows, indent=2), flush=True)


def evaluate(args) -> None:
    import yaml

    held_out = _held_out()
    tasks = list(args.tasks) if args.tasks else list(held_out)
    sizes = tuple(int(value) for value in args.sizes)
    methods = tuple(args.methods)
    for task in tasks:
        if task not in held_out:
            raise SystemExit(f"{task} is not a seed-42 holdout task")
    rates = {
        row["task"]: float(row["p_calibration"])
        for row in json.loads((results_dir() / "general_task_benchmark" / "steering_manifest.json").read_text())["tasks"]
    }
    config = yaml.safe_load((ROOT / "configs" / "general_task_benchmark.yaml").read_text())
    output = _output()
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "held_out": held_out,
                "method": "intention_k3",
                "sizes": list(sizes),
                "new_methods": list(methods),
                "random_seed": args.random_seed,
                "exponent": args.exponent,
                "replan": REPLAN_INTERVAL,
                "chunk_size": CHUNK,
                "steer_steps": STEER_STEPS,
                "candidates": CANDIDATES,
                "intention_horizon": HORIZON,
                "memory_scale": MEMORY_SCALE,
                "path_invariant_scale": False,
                "exponent_floor": EXPONENT_FLOOR,
                "exponent_cap": EXPONENT_CAP,
            },
            indent=2,
        )
        + "\n"
    )
    for method in methods:
        kind, width = _method_kind(method)
        if kind in {"pca", "random"} and width not in PROJECTION_WIDTHS:
            raise SystemExit(f"unsupported projection {method}")
        if kind == "compressor" and width not in COMPRESSOR_WIDTHS:
            raise SystemExit(f"unsupported compressor width {method}")
        if kind == "compressor" and args.exponent != "adaptive":
            raise SystemExit("narrow compressors use the adaptive exponent")
    transforms = {
        method: _key_transform(method, args.random_seed)
        for method in methods
        if _method_kind(method)[0] != "compressor"
    }
    compressors = {}
    for method in methods:
        if _method_kind(method)[0] == "compressor":
            compressors[method] = _load_narrow_compressor(_method_width(method), args.device)
    for task in tasks:
        dataset = dataset_dir_for(task)
        manifest = load_manifest(dataset / "manifest.json")
        online_ids = list(manifest["roles"]["online_eval"])[:EPISODES]
        pending = [
            (method, size)
            for method in methods
            for size in sizes
            if _complete(_eval_path(method, size, task, exponent=args.exponent), online_ids) is None
        ]
        if not pending:
            print(f"skip {task}", flush=True)
            write_report(held_out)
            continue
        pool = load_bank(holdout_root() / "banks" / task / "m300.npz")
        unique = list(dict.fromkeys(pool["episode_id"]))
        nested = nested_memory_episodes(unique, SIZES, ACQUISITION_SEED)
        assert_episode_roles_disjoint(nested[max(SIZES)], online_ids)
        hidden_pool = _hidden_pool(task, pool, nested[max(SIZES)], manifest)
        runtime = load_runtime(task, config["policy"], args.device)
        policy = runtime["policy"]
        if int(policy.config.chunk_size) != CHUNK:
            raise SystemExit(f"{task} chunk size is {policy.config.chunk_size}")
        policy.config.n_action_steps = REPLAN_INTERVAL
        policy.reset()
        try:
            for method, size in pending:
                memory_ids = nested[size]
                kind, width = _method_kind(method)
                if kind == "compressor":
                    bank = _compressor_bank(
                        task, method, hidden_pool, memory_ids, compressors[method], manifest, args.device
                    )
                else:
                    bank = _projected_bank(task, method, hidden_pool, memory_ids, transforms[method], manifest)
                log_path = _eval_path(method, size, task, exponent=args.exponent)
                log_path.parent.mkdir(parents=True, exist_ok=True)
                done = {row["episode_id"] for row in (read_jsonl(log_path) if log_path.exists() else [])}
                for episode_id in online_ids:
                    if episode_id in done:
                        continue
                    record = manifest["episodes"][episode_id]
                    if kind == "compressor":
                        steerer = _make_steerer(runtime, bank, compressors[method], rates[task])
                        if steerer.encoder != "last_h" or steerer.compressor is None:
                            raise SystemExit(f"{task} {method} is not last_h with a compressor")
                        inner = getattr(steerer.retriever, "retriever", steerer.retriever)
                        if getattr(inner, "center_mean", None) is None:
                            raise SystemExit(f"{task} {method} dropped the EMA mean")
                    else:
                        steerer = _make_projected_steerer(
                            runtime, bank, rates[task], transforms[method], exponent=args.exponent
                        )
                        if steerer.encoder != "projected_h" or steerer.compressor is not None:
                            raise SystemExit(f"{task} {method} is not projected_h")
                        inner = getattr(steerer.retriever, "retriever", steerer.retriever)
                        if getattr(inner, "center_mean", None) is not None:
                            raise SystemExit(f"{task} {method} applied an embedding center")
                    steerer.install()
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
                        )
                        plans = _plans(steerer)
                    finally:
                        steerer.uninstall()
                    stored = {
                        "protocol": PROTOCOL,
                        "method": "intention_k3",
                        "encoder": method,
                        "exponent": args.exponent,
                        "task": task,
                        "memory_size": size,
                        "episode_id": episode_id,
                        "seed": int(record["seed"]),
                        "success": bool(episode["success"]),
                        "n_steps": int(episode["n_steps"]),
                        "n_memory_episodes": len(memory_ids),
                        "n_memory_windows": len(bank["episode_id"]),
                        "embedding_dim": int(bank["z"].shape[-1]),
                        "n_steered_chunks": steerer.n_chunks,
                        **_diagnostics(plans),
                    }
                    append_unique_jsonl(log_path, stored, "episode_id")
                    print(
                        f"{method} {args.exponent} E{size} {task} {episode_id}: "
                        f"success={stored['success']} steps={stored['n_steps']}",
                        flush=True,
                    )
                if _complete(log_path, online_ids) is None:
                    raise SystemExit(f"{log_path} is still incomplete")
                write_report(held_out)
        finally:
            runtime["env"].close()
    write_report(held_out)


def main() -> int:
    _silence_rollout_progress()
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mode", choices=("fit", "eval", "offline", "efficiency", "report"), default="eval")
    parser.add_argument(
        "--methods",
        nargs="*",
        default=[f"pca{DEFAULT_PROJECTION_WIDTH}"],
    )
    parser.add_argument("--sizes", nargs="*", default=["50"], type=int)
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--exponent", choices=("adaptive", "fixed"), default="adaptive")
    parser.add_argument("--random-seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()
    apply_default_env()
    _output().mkdir(parents=True, exist_ok=True)
    held_out = _held_out()
    if args.mode == "report":
        write_report(held_out)
        return 0
    needs_projection = any(_method_kind(method)[0] in {"pca", "random"} for method in (args.methods or []))
    if args.mode in {"fit", "eval", "offline", "efficiency"} and (args.mode != "eval" or needs_projection):
        fit_projections(args.random_seed)
    if args.mode == "fit":
        return 0
    if args.mode == "offline":
        run_offline(held_out, args.random_seed)
        return 0
    if args.mode == "efficiency":
        run_efficiency()
        return 0
    evaluate(args)
    print("HOLDOUT10_REPRESENTATION_ABLATION_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
