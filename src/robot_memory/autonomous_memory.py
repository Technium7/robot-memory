"""Autonomous memories from unsteered VLA successes, and the expert comparison.

A window keeps the first five normalized policy commands that the environment
actually consumed. Steps after termination are dropped. Expert labels and the
deployment one-shot are not memories.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from robot_memory.continual import nested_memory_episodes, rescued_and_lost
from robot_memory.heldout import DIAGNOSTIC_TASKS
from robot_memory.rollout_state import executed_prefix_lengths
from robot_memory.task_roster import EVAL_TASKS, FROZEN_TIER

PREFIX_STEPS = 5
REPLAN_STEPS = 20
CHUNK_STEPS = 50
ACTION_DIM = 32
COMMAND_DIM = 4
EMBEDDING_DIM = 64
MEMORY_SIZES = (1, 5)
SUBSET_SEEDS = (0, 1, 2)
EVAL_EPISODES = 30
EXPECTED_SUCCESS_EPISODES = 554
COLLECTION_ROLES = ("compressor_train", "memory_pool", "compressor_val", "retrieval_test")
SATURATION_ABS = 2.0


def prefix_to_chunk(prefix: np.ndarray, chunk_size: int = CHUNK_STEPS, action_dim: int = ACTION_DIM) -> np.ndarray:
    """Pad a five-step command to the policy chunk, repeating the last command."""
    command = np.asarray(prefix, dtype=np.float32)
    if command.shape != (PREFIX_STEPS, COMMAND_DIM):
        raise ValueError(f"a memory prefix must be {(PREFIX_STEPS, COMMAND_DIM)}, got {command.shape}")
    if not np.isfinite(command).all():
        raise ValueError("a memory prefix contains a non-finite command")
    padded = np.zeros((PREFIX_STEPS, int(action_dim)), dtype=np.float32)
    padded[:, :COMMAND_DIM] = command
    index = np.minimum(np.arange(int(chunk_size)), PREFIX_STEPS - 1)
    return padded[index]


def autonomous_windows(
    executed: np.ndarray,
    embedding: np.ndarray,
    n_steps: int,
    *,
    replan: int = REPLAN_STEPS,
    prefix: int = PREFIX_STEPS,
) -> list[dict[str, Any]]:
    """Windows whose five commands were sent before the episode ended."""
    commands = np.asarray(executed, dtype=np.float32)
    vectors = np.asarray(embedding, dtype=np.float32)
    if commands.ndim != 3 or commands.shape[-1] < COMMAND_DIM:
        raise ValueError(f"executed commands must be (replans, stored, >=4), got {commands.shape}")
    if vectors.shape[0] != commands.shape[0] or vectors.ndim != 2 or vectors.shape[-1] != EMBEDDING_DIM:
        raise ValueError(f"embeddings must be {(commands.shape[0], EMBEDDING_DIM)}, got {vectors.shape}")
    lengths = executed_prefix_lengths(int(n_steps), int(commands.shape[0]), replan=int(replan), stored=int(commands.shape[1]))
    windows = []
    for index, length in enumerate(lengths):
        if int(length) < int(prefix):
            continue
        command = commands[index, : int(prefix), :COMMAND_DIM]
        vector = vectors[index]
        if not np.isfinite(command).all() or not np.isfinite(vector).all():
            continue
        windows.append(
            {
                "timestep": int(index) * int(replan),
                "z": vector.astype(np.float32),
                "action_chunk": prefix_to_chunk(command),
            }
        )
    return windows


def stack_memory(records: Sequence[Mapping[str, Any]]) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """Stack per-episode windows into the arrays ``load_bank`` reads."""
    embeddings = []
    chunks = []
    timesteps = []
    episode_ids: list[str] = []
    task_ids: list[str] = []
    provenance = []
    for record in records:
        windows = list(record["windows"])
        if not windows:
            raise ValueError(f"{record['episode_id']} has no valid five-step window")
        for window in windows:
            embeddings.append(np.asarray(window["z"], dtype=np.float32))
            chunks.append(np.asarray(window["action_chunk"], dtype=np.float32))
            timesteps.append(int(window["timestep"]))
            episode_ids.append(str(record["episode_id"]))
            task_ids.append(str(record["task"]))
        provenance.append(
            {
                "episode_id": str(record["episode_id"]),
                "task": str(record["task"]),
                "seed": int(record["seed"]),
                "split": str(record.get("split", "")),
                "n_steps": int(record["n_steps"]),
                "n_replans": int(record["n_replans"]),
                "n_windows": len(windows),
                "success": True,
            }
        )
    if not embeddings:
        raise ValueError("autonomous memory has no windows")
    chunk = np.stack(chunks).astype(np.float32)
    if chunk.shape[1:] != (CHUNK_STEPS, ACTION_DIM):
        raise ValueError(f"chunks must be {(CHUNK_STEPS, ACTION_DIM)}, got {chunk.shape[1:]}")
    if float(np.max(np.abs(chunk[:, :, COMMAND_DIM:]))) != 0.0:
        raise ValueError("padded action dimensions must stay zero")
    if not np.allclose(chunk[:, PREFIX_STEPS], chunk[:, PREFIX_STEPS - 1]):
        raise ValueError("the chunk must repeat the last executed command")
    arrays = {
        "z": np.stack(embeddings).astype(np.float16),
        "action_chunk": chunk,
        "timestep": np.asarray(timesteps, dtype=np.int32),
        "episode_id": np.asarray(episode_ids),
        "task_id": np.asarray(task_ids),
    }
    return arrays, provenance


def save_memory_arrays(path: Path, arrays: Mapping[str, np.ndarray], metadata: Mapping[str, Any]) -> None:
    """Write a bank without the memory-pool episode check."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{key: arrays[key] for key in ("z", "action_chunk", "timestep", "episode_id", "task_id")})
    payload = dict(metadata)
    payload["n_entries"] = int(len(arrays["episode_id"]))
    payload["source_episodes"] = sorted({str(value) for value in arrays["episode_id"].tolist()})
    path.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n")


def temporal_keep_indices(n_windows: int, target: int) -> list[int]:
    """Evenly spaced positions. The choice does not look at evaluation success."""
    count = int(n_windows)
    keep = int(target)
    if count < 1 or keep < 1 or keep > count:
        raise ValueError(f"cannot keep {keep} windows from {count}")
    if keep == count:
        return list(range(count))
    if keep == 1:
        return [0]
    chosen: list[int] = []
    used: set[int] = set()
    for slot in range(keep):
        preferred = int(round(slot * (count - 1) / (keep - 1)))
        if preferred not in used:
            pick = preferred
        else:
            pick = None
            for offset in range(1, count):
                for candidate in (preferred - offset, preferred + offset):
                    if 0 <= candidate < count and candidate not in used:
                        pick = candidate
                        break
                if pick is not None:
                    break
            if pick is None:
                raise RuntimeError("temporal subsample could not find a free window")
        chosen.append(pick)
        used.add(pick)
    return sorted(chosen)


def rows_in_time_order(episode_ids: Sequence[str], timesteps: Sequence[int], selected: Sequence[str]) -> list[int]:
    """Bank rows for ``selected``, ordered by the requested episodes and then time."""
    rank = {str(episode_id): index for index, episode_id in enumerate(selected)}
    present = {str(episode_id) for episode_id in episode_ids}
    missing = [str(episode_id) for episode_id in selected if str(episode_id) not in present]
    if missing:
        raise KeyError(f"memory is missing episodes {missing[:3]}")
    rows = []
    for index, episode_id in enumerate(episode_ids):
        key = str(episode_id)
        if key not in rank:
            continue
        rows.append((rank[key], int(timesteps[index]), index))
    rows.sort()
    return [index for _, _, index in rows]


def diagnostic_candidates(manifest: Mapping[str, Any], limit: int = 100) -> list[str]:
    """Up to ``limit`` episodes whose seeds are outside ``online_eval``."""
    episodes = manifest["episodes"]
    online = [str(episode_id) for episode_id in manifest["roles"]["online_eval"]]
    blocked_ids = set(online)
    blocked_seeds = {int(episodes[episode_id]["seed"]) for episode_id in online}
    chosen: list[str] = []
    seen: set[int] = set()
    for role in COLLECTION_ROLES:
        for episode_id in manifest["roles"].get(role, []):
            key = str(episode_id)
            if key in blocked_ids:
                continue
            seed = int(episodes[key]["seed"])
            if seed in blocked_seeds or seed in seen:
                continue
            seen.add(seed)
            chosen.append(key)
            if len(chosen) == int(limit):
                return chosen
    return chosen


def _ids(pools: Mapping[str, Sequence[str]], task: str) -> list[str]:
    return [str(episode_id) for episode_id in pools.get(task, [])]


def _unavailable_size(size: int, n_autonomous: int, n_expert: int) -> dict[str, Any] | None:
    if n_autonomous >= size and n_expert >= size:
        return None
    reasons = []
    if n_autonomous < size:
        noun = "episode" if n_autonomous == 1 else "episodes"
        reasons.append(f"autonomous pool has {n_autonomous} successful {noun}")
    if n_expert < size:
        noun = "episode" if n_expert == 1 else "episodes"
        reasons.append(f"expert pool has {n_expert} {noun}")
    return {"size": int(size), "reason": "; ".join(reasons)}


def build_comparison_plan(
    *,
    eval_tasks: Sequence[str] = EVAL_TASKS,
    easy_tasks: Sequence[str],
    diagnostic_tasks: Sequence[str] = DIAGNOSTIC_TASKS,
    autonomous_ids: Mapping[str, Sequence[str]],
    expert_ids: Mapping[str, Sequence[str]],
    evaluation_ids: Mapping[str, Sequence[str]],
    baselines: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Episode subsets for the static comparison. Missing sizes stay explicit."""
    diagnostic = {str(task) for task in diagnostic_tasks}
    comparisons = []
    unavailable = []
    for task in eval_tasks:
        task = str(task)
        auto = _ids(autonomous_ids, task)
        expert = _ids(expert_ids, task)
        if len(set(auto)) != len(auto) or len(set(expert)) != len(expert):
            raise ValueError(f"{task} memory episode ids are not unique")
        evaluated = [str(episode_id) for episode_id in evaluation_ids.get(task, [])]
        overlap = sorted((set(auto) | set(expert)) & set(evaluated))
        if overlap:
            raise ValueError(f"{task} memory overlaps evaluation episodes: {overlap[:3]}")
        record: dict[str, Any] = {
            "task": task,
            "tier": FROZEN_TIER[task],
            "n_autonomous_episodes": len(auto),
            "n_expert_episodes": len(expert),
            "evaluation_episodes": evaluated,
            "baseline": list(baselines.get(task, [])) if baselines else [],
        }
        if task in diagnostic:
            record["reason"] = (
                "the audited unsteered dataset has no episodes for this diagnostic task; "
                "collection is separate and those episodes are not inserted into this comparison"
            )
            record["unavailable_sizes"] = [{"size": size, "reason": record["reason"]} for size in MEMORY_SIZES]
            unavailable.append(record)
            continue
        sizes = [size for size in MEMORY_SIZES if len(auto) >= size and len(expert) >= size]
        record["unavailable_sizes"] = [
            row
            for row in (_unavailable_size(size, len(auto), len(expert)) for size in MEMORY_SIZES)
            if row is not None
        ]
        if not sizes or not expert:
            if not expert and task not in diagnostic:
                record["reason"] = "the published expert bank has no episodes"
            elif len(auto) < 1:
                record["reason"] = "no successful unsteered episode"
            else:
                record["reason"] = record["unavailable_sizes"][0]["reason"]
            unavailable.append(record)
            continue
        n_subsets = min(len(SUBSET_SEEDS), len(auto), len(expert))
        cells = []
        for seed in range(n_subsets):
            expert_draw = nested_memory_episodes(expert, sizes, seed)
            auto_draw = nested_memory_episodes(sorted(auto), sizes, seed)
            for size in sizes:
                cells.append(
                    {
                        "size": int(size),
                        "seed": int(seed),
                        "expert_episodes": list(expert_draw[size]),
                        "autonomous_episodes": list(auto_draw[size]),
                    }
                )
        record["cells"] = cells
        record["n_subsets"] = n_subsets
        record["subsets_independent"] = n_subsets >= len(SUBSET_SEEDS) and len(auto) > 1
        if len(auto) == 1:
            record["subset_note"] = "one successful episode, so every subset seed would select that same episode"
        elif n_subsets < len(SUBSET_SEEDS):
            record["subset_note"] = f"{n_subsets} of {len(SUBSET_SEEDS)} subsets; the pool has {len(auto)} episodes"
        else:
            record["subset_note"] = f"{n_subsets} independently permuted subsets"
        comparisons.append(record)
    easy = []
    for task in easy_tasks:
        task = str(task)
        if FROZEN_TIER[task] != "easy":
            raise ValueError(f"{task} is not an easy task")
        easy.append(
            {
                "task": task,
                "tier": "easy",
                "n_autonomous_episodes": len(_ids(autonomous_ids, task)),
                "n_expert_episodes": len(_ids(expert_ids, task)),
                "expert_bank": bool(_ids(expert_ids, task)),
                "reason": "easy tasks are not pooled with medium, hard, and very hard; the published expert bank does not contain them",
            }
        )
    return {
        "protocol": {
            "retrieval": "K3",
            "prefix": PREFIX_STEPS,
            "memory_weight": 0.5,
            "replan": REPLAN_STEPS,
            "sizes": list(MEMORY_SIZES),
            "seeds": list(SUBSET_SEEDS),
            "evaluation": f"online_eval[0:{EVAL_EPISODES}]",
            "matches": ["episode", "window"],
            "window_rule": "even temporal stride down to the smaller window count; windows are not chosen by evaluation success",
            "vla": "frozen Meta-World SmolVLA",
            "compressor": "frozen cross-task EMA",
            "closed_loop": False,
        },
        "comparisons": comparisons,
        "unavailable": unavailable,
        "easy": easy,
    }


def _axis_sign_changes(values: np.ndarray, deadzone: float) -> float:
    """Mean count of sign flips along the last axis. ``values`` is (windows, time, ...)."""
    signed = np.sign(values)
    signed[np.abs(values) <= deadzone] = 0.0
    flips = (signed[:, 1:] * signed[:, :-1]) < 0
    return float(flips.reshape(len(values), -1).sum(axis=1).mean())


def memory_quality(commands: np.ndarray, embeddings: np.ndarray, lengths: Sequence[int], windows_per_episode: Sequence[int]) -> dict[str, Any]:
    """Trajectory and embedding statistics for one task's memory pool."""
    action = np.asarray(commands, dtype=np.float64)
    if action.size and action.shape[1:] != (PREFIX_STEPS, COMMAND_DIM):
        raise ValueError(f"quality commands must be (n, 5, 4), got {action.shape}")
    vectors = np.asarray(embeddings, dtype=np.float64)
    n_windows = int(action.shape[0]) if action.size else 0
    if sum(windows_per_episode) != n_windows:
        raise ValueError(f"window counts sum to {sum(windows_per_episode)}, not {n_windows}")
    if lengths and len(lengths) != len(windows_per_episode):
        raise ValueError("episode lengths and window counts describe different episodes")
    stats: dict[str, Any] = {
        "n_episodes": len(windows_per_episode),
        "n_windows": n_windows,
        "mean_windows": float(np.mean(windows_per_episode)) if len(windows_per_episode) else None,
        "mean_length": float(np.mean(lengths)) if len(lengths) else None,
    }
    if action.size == 0:
        stats.update(
            {
                "mean_prefix_l2": None,
                "saturation_abs_gt_2": None,
                "mean_abs_step": None,
                "mean_direction_changes": None,
                "mean_gripper_flips": None,
                "embedding_cosine_distance": None,
            }
        )
        return stats
    step = np.diff(action[:, :, :3], axis=1)
    stats["mean_prefix_l2"] = float(np.linalg.norm(action, axis=-1).mean())
    stats["saturation_abs_gt_2"] = float(np.mean(np.abs(action) > SATURATION_ABS))
    stats["mean_abs_step"] = float(np.abs(step).mean())
    stats["mean_direction_changes"] = _axis_sign_changes(step, 1e-3)
    stats["mean_gripper_flips"] = _axis_sign_changes(action[:, :, 3][:, :, None], 0.05)
    stats["embedding_cosine_distance"] = _embedding_distance(vectors)
    return stats


def _embedding_distance(vectors: np.ndarray) -> float | None:
    if vectors.ndim != 2 or len(vectors) < 2:
        return None
    generator = np.random.default_rng(0)
    if len(vectors) > 64:
        vectors = vectors[generator.choice(len(vectors), 64, replace=False)]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    cosine = (vectors / norms) @ (vectors / norms).T
    upper = cosine[np.triu_indices(len(vectors), k=1)]
    return float(1.0 - upper.mean())


def _fmt_rate(value: float | None) -> str:
    if value is None:
        return "pending"
    return f"{100.0 * value:.1f}%"


def _fmt_pp(value: float | None) -> str:
    if value is None:
        return "pending"
    return f"{100.0 * value:+.1f} pp"


def _fmt_num(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def _mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _std(values: Sequence[float]) -> float | None:
    if len(values) < 2:
        return None
    return float(np.std(np.asarray(values, dtype=np.float64), ddof=1))


def _read_flags(path: Path) -> dict[str, bool]:
    found = {}
    if not path.exists():
        return found
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        found[str(row["episode_id"])] = bool(row["success"])
    return found


def _cell_flags(directory: Path, episode_ids: Sequence[str]) -> list[bool] | None:
    alias = directory / "same_as_episode.json"
    if alias.exists():
        pointer = json.loads(alias.read_text())
        if pointer.get("same_as") == "episode":
            directory = directory.parent / "episode"
    flags = _read_flags(directory / "episodes.jsonl")
    if any(episode_id not in flags for episode_id in episode_ids):
        return None
    return [flags[episode_id] for episode_id in episode_ids]


def _baseline_flags(record: Mapping[str, Any]) -> list[bool] | None:
    rows = list(record.get("baseline") or [])
    episode_ids = [str(episode_id) for episode_id in record.get("evaluation_episodes") or []]
    by_id = {str(row["episode_id"]): bool(row["success"]) for row in rows}
    if not episode_ids or any(episode_id not in by_id for episode_id in episode_ids):
        return None
    return [by_id[episode_id] for episode_id in episode_ids]


def _job_dir(root: Path, task: str, source: str, size: int, seed: int, match: str) -> Path:
    return root / task / source / f"n{size}" / f"seed{seed}" / match


def _summarize_cell(root: Path, record: Mapping[str, Any], size: int, source: str, match: str) -> dict[str, Any] | None:
    """Mean over complete subset seeds. A partial seed keeps the cell out of the macro."""
    cells = [cell for cell in record.get("cells", []) if int(cell["size"]) == int(size)]
    if not cells:
        return None
    baseline = _baseline_flags(record)
    rates = []
    spreads = []
    rescued = []
    lost = []
    complete = 0
    for cell in cells:
        flags = _cell_flags(
            _job_dir(root, str(record["task"]), source, int(size), int(cell["seed"]), match),
            record["evaluation_episodes"],
        )
        if flags is None:
            continue
        complete += 1
        rate = sum(flags) / len(flags)
        rates.append(rate)
        spreads.append(rate)
        if baseline is not None:
            paired = rescued_and_lost(baseline, flags)
            rescued.append(paired["rescued"])
            lost.append(paired["lost"])
    if complete == 0:
        return {"state": "pending", "n_seeds": 0, "n_planned": len(cells)}
    if complete < len(cells):
        return {"state": "partial", "n_seeds": complete, "n_planned": len(cells), "rate": _mean(rates)}
    return {
        "state": "complete",
        "n_seeds": complete,
        "n_planned": len(cells),
        "rate": _mean(rates),
        "std": _std(spreads),
        "rescued": _mean(rescued),
        "lost": _mean(lost),
    }


def _quality_macro(rows: Sequence[Mapping[str, Any]], key: str) -> float | None:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return _mean(values)


RARE_SUCCESS_TASKS = ("soccer-v3", "door-lock-v3", "dial-turn-v3", "basketball-v3", "lever-pull-v3")


def _historical_rows(record: Mapping[str, Any]) -> list[bool] | None:
    rows = list(record.get("historical_baseline") or record.get("baseline") or [])
    episode_ids = [str(episode_id) for episode_id in record.get("evaluation_episodes") or []]
    by_id = {str(row["episode_id"]): bool(row["success"]) for row in rows}
    if not episode_ids or any(episode_id not in by_id for episode_id in episode_ids):
        return None
    return [by_id[episode_id] for episode_id in episode_ids]


def _replan20_rows(record: Mapping[str, Any]) -> list[bool] | None:
    rows = list(record.get("replan20_baseline") or [])
    episode_ids = [str(episode_id) for episode_id in record.get("evaluation_episodes") or []]
    by_id = {str(row["episode_id"]): bool(row["success"]) for row in rows}
    if not episode_ids or any(episode_id not in by_id for episode_id in episode_ids):
        return None
    return [by_id[episode_id] for episode_id in episode_ids]


def _baseline_protocol_section(plan: Mapping[str, Any]) -> list[str]:
    """Historical replan-50 log versus the replan-20 baseline, on the same episode ids."""
    lines = [
        "## Baseline protocol",
        "",
        "The K3 evaluations set `n_action_steps` to 20, use the environment seed as the flow seed, and check the manifest fingerprint inside the rollout reset. The gains in `expert_vs_autonomous_memory_historical_baseline.md` instead subtract `results/general_task_benchmark/online/{task}/base.jsonl`. That log is the earlier general-benchmark `base` method. `eval_kv_steering.py` does not override `n_action_steps` for it, and the SmolVLA default is 50. `base.json` does not record a replan interval. Episode ids, environment seeds, and manifest fingerprints match the replan-20 runs. The trajectories do not: success and step counts disagree on every comparison task.",
        "",
        "The historical aggregate gains of +14.7 and +19.7 percentage points are not a replan-20 result. They are withheld. Steered K3 episodes were not rerun. An empty K3 bank resolves to the unsteered replan-20 arm. Repeating one push episode five times kept the same success and changed the length by one or two steps, so the comparison uses success on the shared episode ids rather than identical step counts.",
        "",
    ]
    compared = [record for record in plan["comparisons"] if _historical_rows(record) and _replan20_rows(record)]
    if not compared:
        lines.append("The replan-20 baseline has not been attached yet, so the tables below still show the historical log and must not be quoted as gains.")
        return lines
    lines.extend(
        [
            "| Task | Tier | Historical replan 50 | Replan 20 | Episodes agreeing |",
            "|---|---|---:|---:|---:|",
        ]
    )
    hist_rates = []
    new_rates = []
    for record in compared:
        historical = _historical_rows(record)
        current = _replan20_rows(record)
        agree = sum(left == right for left, right in zip(historical, current, strict=True))
        hist_rates.append(sum(historical) / len(historical))
        new_rates.append(sum(current) / len(current))
        lines.append(
            f"| `{record['task']}` | {record['tier']} | {_fmt_rate(hist_rates[-1])} | {_fmt_rate(new_rates[-1])} | {agree}/{len(historical)} |"
        )
    lines.append(
        f"| **macro** |  | {_fmt_rate(_mean(hist_rates))} | {_fmt_rate(_mean(new_rates))} |  |"
    )
    if plan.get("baseline_status") == "replan20":
        lines.append("")
        lines.append("Tables below use the replan-20 baseline. The historical report is unchanged.")
    else:
        lines.append("")
        lines.append("Tables below have not been switched to replan 20 yet.")
    return lines


def _seed_flags(eval_root: Path, record: Mapping[str, Any], size: int, source: str, match: str, seed: int) -> list[bool] | None:
    return _cell_flags(
        _job_dir(eval_root, str(record["task"]), source, int(size), int(seed), match),
        record["evaluation_episodes"],
    )


def _paired_section(plan: Mapping[str, Any], eval_root: Path) -> list[str]:
    """One paired test per acquisition seed, so the same 30 episodes are not pooled three times."""
    from robot_memory.broad_report import episode_difference_interval, task_difference_interval, task_outcomes
    from robot_memory.transfer_stats import mcnemar_pvalue, paired_counts

    lines = [
        "## Paired comparisons against replan 20",
        "",
        "Each seed is tested on its own. Rescued and lost counts pool the 30 evaluation episodes across the tasks that have that memory size. The episode interval resamples episodes inside each task. The task interval resamples tasks.",
        "",
        "| Match | Size | Source | Seed | Tasks | Baseline | Steered | Gain | Episode interval | Task interval | Rescued | Lost | McNemar p | Improved | Unchanged | Degraded |",
        "|---|---:|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    if plan.get("baseline_status") != "replan20":
        lines.append("| pending |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |")
        return lines
    for match in ("episode", "window"):
        for size in MEMORY_SIZES:
            for source in ("expert", "autonomous"):
                for seed in SUBSET_SEEDS:
                    paired = []
                    for record in plan["comparisons"]:
                        if any(int(row["size"]) == size for row in record.get("unavailable_sizes", [])):
                            continue
                        if not any(int(cell["seed"]) == seed and int(cell["size"]) == size for cell in record.get("cells", [])):
                            continue
                        base = _baseline_flags(record)
                        steered = _seed_flags(eval_root, record, size, source, match, seed)
                        if base is None or steered is None:
                            paired = []
                            break
                        paired.append({"task": record["task"], "base": base, "other": steered, "episode_ids": record["evaluation_episodes"]})
                    if not paired:
                        continue
                    flat_base = [flag for row in paired for flag in row["base"]]
                    flat_other = [flag for row in paired for flag in row["other"]]
                    counts = paired_counts(flat_base, flat_other)
                    episode_interval = episode_difference_interval(paired)
                    task_interval = task_difference_interval(paired)
                    outcomes = task_outcomes(paired)
                    lines.append(
                        f"| {match} | {size} | {source} | {seed} | {len(paired)} | "
                        f"{_fmt_rate(sum(flat_base) / len(flat_base))} | {_fmt_rate(sum(flat_other) / len(flat_other))} | "
                        f"{_fmt_pp(episode_interval['difference'])} | "
                        f"{_fmt_pp(episode_interval['ci_low'])} to {_fmt_pp(episode_interval['ci_high'])} | "
                        f"{_fmt_pp(task_interval['ci_low'])} to {_fmt_pp(task_interval['ci_high'])} | "
                        f"{counts['rescued']} | {counts['lost']} | {mcnemar_pvalue(counts['rescued'], counts['lost']):.3f} | "
                        f"{outcomes['improved']} | {outcomes['unchanged']} | {outcomes['degraded']} |"
                    )
    return lines


def _rare_section(plan: Mapping[str, Any], eval_root: Path) -> list[str]:
    lines = [
        "## Rare-success tasks",
        "",
        (
            "Soccer, door-lock, dial-turn, basketball, and lever-pull are reported on their own. Coverage is the number of successful unsteered episodes available as autonomous memory. Gains use the replan-20 unsteered rerun. Uncertainty is the sample standard deviation across subset seeds when at least two subsets exist."
            if plan.get("baseline_status") == "replan20"
            else "Soccer, door-lock, dial-turn, basketball, and lever-pull are reported on their own. Coverage is the number of successful unsteered episodes available as autonomous memory. Gains still use the historical replan-50 log. Uncertainty is the sample standard deviation across subset seeds when at least two subsets exist."
        ),
        "",
        "| Task | Autonomous episodes | Subsets | Baseline | Expert N=1 | Auto N=1 | Δ_auto N=1 | Auto std | Expert N=5 | Auto N=5 | Δ_auto N=5 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    by_task = {record["task"]: record for record in plan["comparisons"]}
    for task in RARE_SUCCESS_TASKS:
        record = by_task.get(task)
        if record is None:
            lines.append(f"| `{task}` | — | — | — | unavailable | unavailable | unavailable | — | unavailable | unavailable | unavailable |")
            continue
        baseline = _baseline_flags(record)
        base_rate = None if baseline is None else sum(baseline) / len(baseline)
        cells = {}
        for size in MEMORY_SIZES:
            if any(int(row["size"]) == size for row in record.get("unavailable_sizes", [])):
                cells[size] = None
                continue
            cells[size] = _summarize_cell(eval_root, record, size, "autonomous", "episode")
            cells[(size, "expert")] = _summarize_cell(eval_root, record, size, "expert", "episode")
        def _gain(size: int) -> str:
            summary = cells.get(size)
            if summary is None:
                return "unavailable"
            if summary["state"] != "complete" or base_rate is None:
                return "pending"
            return _fmt_pp(summary["rate"] - base_rate)
        def _rate(size: int, source: str) -> str:
            summary = cells.get(size) if source == "autonomous" else cells.get((size, source))
            if summary is None:
                return "unavailable"
            return _cell_text(summary)
        auto1 = cells.get(1)
        lines.append(
            f"| `{task}` | {record['n_autonomous_episodes']} | {record['n_subsets']} | {_fmt_rate(base_rate)} | "
            f"{_rate(1, 'expert')} | {_rate(1, 'autonomous')} | {_gain(1)} | {_spread(auto1)} | "
            f"{_rate(5, 'expert')} | {_rate(5, 'autonomous')} | {_gain(5)} |"
        )
    return lines


def render_expert_vs_autonomous_report(
    plan: Mapping[str, Any],
    quality: Mapping[str, Any],
    eval_root: Path,
    diagnostic_summary: Mapping[str, Any] | None = None,
) -> str:
    """Markdown for the static expert-versus-autonomous comparison."""
    corrected = plan.get("baseline_status") == "replan20"
    gain_sentence = (
        "Gains below use the replan-20 unsteered baseline. Δ_expert is expert minus that baseline, Δ_auto is autonomous minus that baseline, and G is autonomous minus expert."
        if corrected
        else "The gain tables have not been switched to replan 20. Do not quote them as improvements over the matched unsteered policy."
    )
    diagnostic_cohort = plan.get("protocol", {}).get("cohort") == "diagnostic"
    lines = [
        "# Diagnostic expert versus autonomous memory" if diagnostic_cohort else "# Expert versus autonomous memory",
        "",
        "Autonomous memories are the first five normalized commands of each unsteered VLA replan that ended before termination. Expert memories are the published target-only bank. Both are retrieved with the frozen SmolVLA and the frozen cross-task EMA compressor, K3 (cosine top-3, then five-step direction agreement), prefix 5, memory weight 0.5, and replan 20. Evaluation is `online_eval[0:30]` for every arm. Subset seeds 0, 1, and 2 are drawn independently inside each source. Closed-loop acquisition has not started.",
        "",
        gain_sentence + " A task macro is the unweighted mean of per-task rates. Each task rate is the mean across its available subset seeds. Easy tasks are not in these averages.",
        "",
    ]
    lines.extend(_baseline_protocol_section(plan))
    lines.extend(
        [
            "",
            "## Unavailable memory sizes",
            "",
            "| Task | Tier | Autonomous episodes | Expert episodes | Unavailable |",
            "|---|---|---:|---:|---|",
        ]
    )
    for record in list(plan["unavailable"]) + [
        {**row, "unavailable_sizes": [{"size": size, "reason": "expert bank has no easy-task episodes"} for size in MEMORY_SIZES]}
        for row in plan["easy"]
    ]:
        missing = ", ".join(f"N={row['size']}: {row['reason']}" for row in record.get("unavailable_sizes", []))
        if not missing:
            missing = str(record.get("reason", "unavailable"))
        lines.append(
            f"| `{record['task']}` | {record['tier']} | {record.get('n_autonomous_episodes', 0)} | "
            f"{record.get('n_expert_episodes', 0)} | {missing} |"
        )
    partial = []
    for record in plan["comparisons"]:
        for row in record.get("unavailable_sizes", []):
            partial.append(
                f"| `{record['task']}` | {record['tier']} | {record['n_autonomous_episodes']} | "
                f"{record['n_expert_episodes']} | N={row['size']}: {row['reason']} |"
            )
    if partial:
        lines.extend(
            [
                "",
                "Sizes that are missing while a smaller memory is still evaluated:",
                "",
                "| Task | Tier | Autonomous episodes | Expert episodes | Unavailable |",
                "|---|---|---:|---:|---|",
            ]
        )
        lines.extend(partial)
    lines.extend(["", "## Memory quality and trajectory statistics", ""])
    lines.append(
        "Pool statistics use every successful autonomous episode and every published expert episode of that task. Commands are the five-step prefix the steerer reads. Saturation is the fraction of normalized components with absolute value above 2. Direction changes count sign flips of the xyz step-to-step delta inside a window. Embedding distance is the mean cosine distance over at most 64 embeddings."
    )
    lines.extend(["", "| Tier | Source | Tasks | Episodes | Windows / episode | Length | Prefix L2 | Saturation | Abs step | Direction changes | Gripper flips | Embedding distance |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for tier in ("medium", "hard", "very_hard", "easy"):
        for source in ("autonomous", "expert"):
            rows = [
                quality.get(source, {}).get(task, {})
                for task, name in ((row["task"], row["tier"]) for row in _macro_quality_tasks(plan, tier))
                if name == tier and quality.get(source, {}).get(task)
            ]
            rows = [row for row in rows if row]
            if not rows:
                lines.append(f"| {tier} | {source} | 0 | — | — | — | — | — | — | — | — | — |")
                continue
            lines.append(
                f"| {tier} | {source} | {len(rows)} | {_fmt_num(_quality_macro(rows, 'n_episodes'), 1)} | "
                f"{_fmt_num(_quality_macro(rows, 'mean_windows'), 1)} | {_fmt_num(_quality_macro(rows, 'mean_length'), 1)} | "
                f"{_fmt_num(_quality_macro(rows, 'mean_prefix_l2'), 3)} | {_fmt_num(_quality_macro(rows, 'saturation_abs_gt_2'), 3)} | "
                f"{_fmt_num(_quality_macro(rows, 'mean_abs_step'), 3)} | {_fmt_num(_quality_macro(rows, 'mean_direction_changes'), 2)} | "
                f"{_fmt_num(_quality_macro(rows, 'mean_gripper_flips'), 2)} | {_fmt_num(_quality_macro(rows, 'embedding_cosine_distance'), 3)} |"
            )
    lines.extend(["", "### Per-task memory pools", "", "| Task | Tier | Source | Episodes | Windows | Mean length | Prefix L2 | Embedding distance |", "|---|---|---|---:|---:|---:|---:|---:|"])
    for tier in ("medium", "hard", "very_hard", "easy"):
        for record in _quality_tasks(plan, tier):
            for source in ("expert", "autonomous"):
                row = quality.get(source, {}).get(record["task"])
                if not row:
                    lines.append(f"| `{record['task']}` | {tier} | {source} | 0 | — | — | — | — |")
                    continue
                lines.append(
                    f"| `{record['task']}` | {tier} | {source} | {row['n_episodes']} | {row['n_windows']} | "
                    f"{_fmt_num(row.get('mean_length'), 1)} | {_fmt_num(row.get('mean_prefix_l2'), 3)} | "
                    f"{_fmt_num(row.get('embedding_cosine_distance'), 3)} |"
                )
    lines.extend(["", "## Episode-matched success", ""])
    lines.extend(_success_section(plan, eval_root, "episode"))
    lines.extend(["", "## Window-matched success", ""])
    lines.append(
        "Each side is subsampled with a fixed temporal stride to the smaller window count of that subset. When the counts are already equal, the episode-matched rollout is reused."
    )
    lines.extend([""])
    lines.extend(_success_section(plan, eval_root, "window"))
    lines.extend(["", "## Acquisition-seed variability", ""])
    lines.append(
        "The spread is the sample standard deviation of success across subset seeds. A pool of one episode has no independent second seed. Environment seeds of the source episodes are stored in the bank metadata and are not this spread."
    )
    lines.extend(["", "| Task | Tier | Size | Subsets | Expert std | Autonomous std | Note |", "|---|---|---:|---:|---:|---:|---|"])
    for record in plan["comparisons"]:
        for size in MEMORY_SIZES:
            if any(int(row["size"]) == size for row in record.get("unavailable_sizes", [])):
                lines.append(
                    f"| `{record['task']}` | {record['tier']} | {size} | 0 | — | — | { _size_reason(record, size) } |"
                )
                continue
            expert = _summarize_cell(eval_root, record, size, "expert", "episode")
            auto = _summarize_cell(eval_root, record, size, "autonomous", "episode")
            lines.append(
                f"| `{record['task']}` | {record['tier']} | {size} | {record['n_subsets']} | "
                f"{_spread(expert)} | {_spread(auto)} | {record.get('subset_note', '')} |"
            )
    lines.extend(["", "## Rescued and lost baseline episodes", ""])
    lines.append(
        "Rescued means the unsteered episode failed and the steered episode succeeded. Lost means the opposite. Counts are the mean across complete subset seeds, out of 30 evaluation episodes."
    )
    lines.extend(["", "| Task | Size | Match | Source | Rescued | Lost |", "|---|---:|---|---|---:|---:|"])
    for record in plan["comparisons"]:
        for size in MEMORY_SIZES:
            if any(int(row["size"]) == size for row in record.get("unavailable_sizes", [])):
                continue
            for match in ("episode", "window"):
                for source in ("expert", "autonomous"):
                    cell = _summarize_cell(eval_root, record, size, source, match)
                    if cell is None or cell["state"] != "complete" or cell.get("rescued") is None:
                        rescued = "pending"
                        lost = "pending"
                    else:
                        rescued = f"{cell['rescued']:.1f}"
                        lost = f"{cell['lost']:.1f}"
                    lines.append(f"| `{record['task']}` | {size} | {match} | {source} | {rescued} | {lost} |")
    lines.extend(["", *_paired_section(plan, eval_root), ""])
    lines.extend(_rare_section(plan, eval_root))
    lines.extend(["", "## Easy tasks", ""])
    lines.append(
        "These fifteen tasks are the compressor-only tier. Their autonomous successes are in the bank, with provenance, but they are not averaged with medium, hard, or very hard. The published expert bank has none of their episodes, so expert versus autonomous success is unavailable. No easy-task steering was run for this comparison."
    )
    lines.extend(["", "| Task | Autonomous successes | Expert episodes |", "|---|---:|---:|"])
    for record in plan["easy"]:
        lines.append(f"| `{record['task']}` | {record['n_autonomous_episodes']} | {record['n_expert_episodes']} |")
    lines.extend(["", "## Diagnostic collection", ""])
    lines.append(_diagnostic_paragraph(diagnostic_summary))
    lines.extend(
        [
            "",
            (
                "This report is the diagnostic cohort. Its autonomous bank is the 159 unsteered successes and is separate from the source-task bank. One-shot evaluation uses the three acquisition seeds already in the plan. Expansion to ten seeds waits on these results. Closed-loop acquisition has not started."
                if diagnostic_cohort
                else "Large-scale closed-loop acquisition is waiting on this static comparison. Diagnostic rollouts are unsteered collection only and are not written into the source-task comparison bank."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _macro_quality_tasks(plan: Mapping[str, Any], tier: str) -> list[Mapping[str, Any]]:
    """Tasks in the success comparison. Easy stays in its own average."""
    if tier == "easy":
        return list(plan["easy"])
    return [row for row in plan["comparisons"] if row["tier"] == tier]


def _quality_tasks(plan: Mapping[str, Any], tier: str) -> list[Mapping[str, Any]]:
    rows = [row for row in plan["comparisons"] if row["tier"] == tier]
    rows.extend(row for row in plan["unavailable"] if row["tier"] == tier and tier != "easy")
    if tier == "easy":
        rows.extend(plan["easy"])
    return rows


def _size_reason(record: Mapping[str, Any], size: int) -> str:
    for row in record.get("unavailable_sizes", []):
        if int(row["size"]) == int(size):
            return str(row["reason"])
    return "unavailable"


def _success_section(plan: Mapping[str, Any], eval_root: Path, match: str) -> list[str]:
    lines = [
        "| Task | Tier | Subsets | Baseline | Expert N=1 | Auto N=1 | Δ_expert | Δ_auto | G | Expert N=5 | Auto N=5 | Δ_expert | Δ_auto | G |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    macros: dict[tuple[str, int, str], list[float]] = {}
    for tier in ("medium", "hard", "very_hard"):
        for record in [row for row in plan["comparisons"] if row["tier"] == tier]:
            baseline = _baseline_flags(record)
            base_rate = None if baseline is None else sum(baseline) / len(baseline)
            cells = {}
            gains = {}
            for size in MEMORY_SIZES:
                if any(int(row["size"]) == size for row in record.get("unavailable_sizes", [])):
                    cells[size] = {"expert": "unavailable", "autonomous": "unavailable"}
                    gains[size] = {"expert": "unavailable", "autonomous": "unavailable", "gap": "unavailable"}
                    continue
                for source in ("expert", "autonomous"):
                    summary = _summarize_cell(eval_root, record, size, source, match)
                    cells[(size, source)] = _cell_text(summary)
                    if summary and summary["state"] == "complete" and base_rate is not None:
                        gains[(size, source)] = _fmt_pp(summary["rate"] - base_rate)
                        macros.setdefault((tier, size, source), []).append(summary["rate"])
                        macros.setdefault(("all", size, source), []).append(summary["rate"])
                        if base_rate is not None:
                            macros.setdefault((tier, size, f"delta_{source}"), []).append(summary["rate"] - base_rate)
                            macros.setdefault(("all", size, f"delta_{source}"), []).append(summary["rate"] - base_rate)
                    else:
                        gains[(size, source)] = "pending" if not _is_unavailable(record, size) else "unavailable"
                expert = _summarize_cell(eval_root, record, size, "expert", match)
                auto = _summarize_cell(eval_root, record, size, "autonomous", match)
                if expert and auto and expert["state"] == "complete" and auto["state"] == "complete":
                    gains[(size, "gap")] = _fmt_pp(auto["rate"] - expert["rate"])
                    macros.setdefault((tier, size, "gap"), []).append(auto["rate"] - expert["rate"])
                    macros.setdefault(("all", size, "gap"), []).append(auto["rate"] - expert["rate"])
                else:
                    gains[(size, "gap")] = "pending"
            lines.append(
                f"| `{record['task']}` | {tier} | {record['n_subsets']} | {_fmt_rate(base_rate)} | "
                f"{cells.get((1, 'expert'), 'unavailable')} | {cells.get((1, 'autonomous'), 'unavailable')} | "
                f"{gains.get((1, 'expert'), 'unavailable')} | {gains.get((1, 'autonomous'), 'unavailable')} | {gains.get((1, 'gap'), 'unavailable')} | "
                f"{cells.get((5, 'expert'), 'unavailable')} | {cells.get((5, 'autonomous'), 'unavailable')} | "
                f"{gains.get((5, 'expert'), 'unavailable')} | {gains.get((5, 'autonomous'), 'unavailable')} | {gains.get((5, 'gap'), 'unavailable')} |"
            )
        lines.append(_macro_row(tier, macros))
    lines.append(_macro_row("medium+hard+very hard", macros, key="all"))
    return lines


def _is_unavailable(record: Mapping[str, Any], size: int) -> bool:
    return any(int(row["size"]) == int(size) for row in record.get("unavailable_sizes", []))


def _cell_text(summary: Mapping[str, Any] | None) -> str:
    if summary is None:
        return "unavailable"
    if summary["state"] == "pending":
        return "pending"
    if summary["state"] == "partial":
        return f"in progress ({summary['n_seeds']}/{summary['n_planned']} seeds) {_fmt_rate(summary.get('rate'))}"
    text = _fmt_rate(summary["rate"])
    if summary.get("std") is not None:
        text += f" ± {_fmt_rate(summary['std'])}"
    return text


def _spread(summary: Mapping[str, Any] | None) -> str:
    if summary is None or summary.get("state") != "complete":
        return "pending"
    if summary.get("std") is None:
        return "—"
    return f"{100.0 * float(summary['std']):.1f} pp"


def _macro_row(label: str, macros: Mapping[tuple[str, int, str], list[float]], key: str | None = None) -> str:
    tier = label if key is None else key
    display = label if key is None else label
    n1 = [macros.get((tier, 1, name), []) for name in ("expert", "autonomous", "delta_expert", "delta_autonomous", "gap")]
    n5 = [macros.get((tier, 5, name), []) for name in ("expert", "autonomous", "delta_expert", "delta_autonomous", "gap")]
    n1_count = len(macros.get((tier, 1, "expert"), []))
    n5_count = len(macros.get((tier, 5, "expert"), []))
    cells = [
        _fmt_rate(_mean(rows)) if name in {"expert", "autonomous"} else _fmt_pp(_mean(rows))
        for name, rows in zip(("expert", "autonomous", "delta_expert", "delta_autonomous", "gap"), n1, strict=True)
    ]
    cells += [
        _fmt_rate(_mean(rows)) if name in {"expert", "autonomous"} else _fmt_pp(_mean(rows))
        for name, rows in zip(("expert", "autonomous", "delta_expert", "delta_autonomous", "gap"), n5, strict=True)
    ]
    return f"| **{display}** |  | {n1_count} at N=1, {n5_count} at N=5 |  | " + " | ".join(cells) + " |"


def _diagnostic_paragraph(summary: Mapping[str, Any] | None) -> str:
    if not summary:
        return "Unsteered diagnostic collection has not written a summary yet. The cap is 100 attempts and 20 successes per task. Seeds that appear in `online_eval` are excluded. Expert demonstrations are not substituted."
    rows = summary.get("tasks") or []
    if not rows:
        return "Diagnostic collection is running. No task summary has been recorded yet."
    lines = [
        "Unsteered rollouts for the eight diagnostic tasks. A task stops at 20 successes or 100 attempts. These episodes are not in the comparison bank.",
        "",
        "| Task | Attempts | Successes | Failures | Attempts to 1 | Attempts to 5 | Attempts to 20 | Wall seconds | Stopped |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['task']}` | {row.get('attempts', 0)} | {row.get('successes', 0)} | {row.get('failures', 0)} | "
            f"{row.get('attempts_to_1') if row.get('attempts_to_1') is not None else '—'} | "
            f"{row.get('attempts_to_5') if row.get('attempts_to_5') is not None else '—'} | "
            f"{row.get('attempts_to_20') if row.get('attempts_to_20') is not None else '—'} | "
            f"{_fmt_num(row.get('wall_seconds'), 0)} | {row.get('stopped_because', 'in progress')} |"
        )
    return "\n".join(lines)


def _attach_replan20_baseline(plan: dict[str, Any], matched_root: Path | None, *, adopt: bool) -> None:
    """Record the replan-20 flags. Adopt them as the gain baseline only when every comparison task is covered."""
    covered = True
    for record in list(plan["comparisons"]) + list(plan["unavailable"]):
        episode_ids = [str(episode_id) for episode_id in record.get("evaluation_episodes") or []]
        record["historical_baseline"] = list(record.get("baseline") or [])
        if matched_root is None or not episode_ids:
            covered = False
            continue
        flags = _cell_flags(matched_root / str(record["task"]), episode_ids)
        if flags is None:
            covered = False
            continue
        record["replan20_baseline"] = [
            {"episode_id": episode_id, "success": flag} for episode_id, flag in zip(episode_ids, flags, strict=True)
        ]
    if adopt and covered:
        for record in plan["comparisons"]:
            record["baseline"] = list(record["replan20_baseline"])
        plan["baseline_status"] = "replan20"
    else:
        plan["baseline_status"] = "historical"


def write_expert_vs_autonomous_report(
    plan_path: Path,
    quality_path: Path,
    eval_root: Path,
    destination: Path,
    diagnostic_summary_path: Path | None = None,
    matched_baseline: Path | None = None,
    adopt_matched_baseline: bool = False,
) -> None:
    plan = json.loads(plan_path.read_text())
    _attach_replan20_baseline(plan, matched_baseline, adopt=adopt_matched_baseline)
    quality = json.loads(quality_path.read_text()) if quality_path.exists() else {}
    diagnostic = None
    if diagnostic_summary_path is not None and diagnostic_summary_path.exists():
        diagnostic = json.loads(diagnostic_summary_path.read_text())
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(render_expert_vs_autonomous_report(plan, quality, eval_root, diagnostic))
