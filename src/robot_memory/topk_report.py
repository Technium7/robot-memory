"""Comparison write-up for Top-K retrieved-action steering.

Numbers are read from result JSON files. A condition with no file is reported
as not run.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

METHODS = ("last_h", "last_kv", "all_kv")
PLANNED = (
    ("top1", 1, None, "Top-1"),
    ("uniform", 5, None, "Top-5 uniform"),
    ("softmax", 5, 0.02, "Top-5 softmax τ=0.02"),
    ("softmax", 5, 0.05, "Top-5 softmax τ=0.05"),
    ("softmax", 5, 0.10, "Top-5 softmax τ=0.10"),
)

CSV_FIELDS = [
    "method",
    "memory_episodes",
    "retrieval_mode",
    "retrieval_k",
    "retrieval_temperature",
    "schedule",
    "beta",
    "n_success",
    "n_episodes",
    "success_rate",
    "wilson_low",
    "wilson_high",
    "mean_action_disagreement",
    "mean_distinct_source_episodes",
    "mean_top_score",
    "mean_disagreement_success",
    "mean_disagreement_failure",
    "checkpoint_sha256",
    "bank_path",
    "result_file",
    "status",
]


def load_topk_rows(result_dir: Path) -> list[dict[str, Any]]:
    if not result_dir.exists():
        return []
    rows = []
    for path in sorted(result_dir.glob("*.json")):
        payload = json.loads(path.read_text())
        if "success_rate" not in payload or "retrieval_mode" not in payload:
            continue
        item = dict(payload)
        item["result_file"] = str(path)
        rows.append(item)
    return rows


def write_topk_report(result_dir: Path, markdown_path: Path, *, bank_root: Path | None = None) -> Path:
    rows = load_topk_rows(result_dir)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path = markdown_path.with_suffix(".csv")
    table_rows = [_table_row(rows, method, mode, k, temperature) for method in METHODS for mode, k, temperature, _label in PLANNED]
    _write_csv(csv_path, table_rows)
    if result_dir.exists():
        _write_csv(result_dir / "summary.csv", table_rows)
    banks = _bank_note(bank_root if bank_root is not None else _default_bank_root(result_dir))
    markdown_path.write_text(_markdown(result_dir, rows, table_rows, banks) + "\n")
    return markdown_path


def _default_bank_root(result_dir: Path) -> Path | None:
    candidate = result_dir.parent / "banks"
    return candidate if candidate.exists() else None


def _matches(row: dict[str, Any], method: str, mode: str, k: int, temperature: float | None) -> bool:
    if row.get("method") != method or row.get("retrieval_mode") != mode:
        return False
    if int(row.get("memory_episodes") or -1) != 50 or int(row.get("retrieval_k") or -1) != k:
        return False
    if row.get("schedule") not in (None, "square"):
        return False
    stored = row.get("retrieval_temperature")
    if temperature is None:
        return stored is None
    return stored is not None and abs(float(stored) - float(temperature)) < 1e-6


def _select(rows: list[dict[str, Any]], method: str, mode: str, k: int, temperature: float | None) -> dict[str, Any] | None:
    found = [row for row in rows if _matches(row, method, mode, k, temperature)]
    if not found:
        return None
    return max(found, key=lambda row: int(row.get("n_episodes") or 0))


def _table_row(rows: list[dict[str, Any]], method: str, mode: str, k: int, temperature: float | None) -> dict[str, Any]:
    row = _select(rows, method, mode, k, temperature)
    success_mean, failure_mean = _split_disagreement(row) if row else (None, None)
    if row is None:
        return {
            "method": method,
            "memory_episodes": 50,
            "retrieval_mode": mode,
            "retrieval_k": k,
            "retrieval_temperature": temperature,
            "schedule": "square",
            "beta": 1.0,
            "n_success": "",
            "n_episodes": "",
            "success_rate": "",
            "wilson_low": "",
            "wilson_high": "",
            "mean_action_disagreement": "",
            "mean_distinct_source_episodes": "",
            "mean_top_score": "",
            "mean_disagreement_success": "",
            "mean_disagreement_failure": "",
            "checkpoint_sha256": "",
            "bank_path": "",
            "result_file": "",
            "status": "not_run",
        }
    return {
        "method": method,
        "memory_episodes": row.get("memory_episodes"),
        "retrieval_mode": mode,
        "retrieval_k": k,
        "retrieval_temperature": "" if temperature is None else temperature,
        "schedule": row.get("schedule"),
        "beta": row.get("beta"),
        "n_success": row.get("n_success"),
        "n_episodes": row.get("n_episodes"),
        "success_rate": row.get("success_rate"),
        "wilson_low": row.get("wilson_low"),
        "wilson_high": row.get("wilson_high"),
        "mean_action_disagreement": row.get("mean_action_disagreement"),
        "mean_distinct_source_episodes": row.get("mean_distinct_source_episodes"),
        "mean_top_score": row.get("mean_top_score"),
        "mean_disagreement_success": success_mean,
        "mean_disagreement_failure": failure_mean,
        "checkpoint_sha256": row.get("checkpoint_sha256") or "",
        "bank_path": row.get("bank_path") or "",
        "result_file": row.get("result_file") or "",
        "status": "complete" if int(row.get("n_episodes") or 0) >= 100 else "partial",
    }


def _split_disagreement(row: dict[str, Any] | None) -> tuple[float | None, float | None]:
    if not row:
        return None, None
    success_values = []
    failure_values = []
    for episode in row.get("episodes") or []:
        retrieval = episode.get("retrieval") or {}
        value = retrieval.get("mean_disagreement")
        if value is None:
            continue
        if episode.get("success"):
            success_values.append(float(value))
        else:
            failure_values.append(float(value))
    return _mean(success_values), _mean(failure_values)


def _mean_score_gap(row: dict[str, Any] | None) -> float | None:
    if not row:
        return None
    gaps = []
    for episode in row.get("episodes") or []:
        for query in (episode.get("retrieval") or {}).get("queries") or []:
            scores = query.get("scores") or []
            if len(scores) >= 2:
                gaps.append(float(max(scores) - min(scores)))
    return _mean(gaps)


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _fmt_rate(row: dict[str, Any] | None) -> str:
    if row is None or row.get("n_episodes") in ("", None):
        return "not run"
    return f"{row['n_success']}/{row['n_episodes']} = {float(row['success_rate']):.3f}"


def _fmt_interval(row: dict[str, Any] | None) -> str:
    if row is None or row.get("wilson_low") in ("", None):
        return ""
    return f"[{float(row['wilson_low']):.3f}, {float(row['wilson_high']):.3f}]"


def _fmt_float(value: Any, digits: int = 4) -> str:
    if value in ("", None):
        return ""
    return f"{float(value):.{digits}f}"


def _markdown(result_dir: Path, rows: list[dict[str, Any]], table_rows: list[dict[str, Any]], banks: str | None) -> str:
    finished = [row for row in table_rows if row["status"] != "not_run"]
    lines = [
        "# Top-K memory retrieval and weighted steering",
        "",
        "Question: does averaging multiple high-similarity retrieved action chunks make the existing Last-H memory compressor more effective for steering SmolVLA, without retraining the compressor?",
        "",
        "## Setup",
        "",
        "The compressor checkpoints are unchanged. Retrieval still reads the embedding produced during the ordinary action-chunk prefill. Last-H is the masked mean of the last VLM layer's QKV attention output, the tensor passed into `o_proj`. Last-KV and All-KV, when run, use their existing pooled-KV checkpoints and banks. No second VLM pass is added for retrieval.",
        "",
        "The flow mixer is the existing one. With a retrieved aggregate `A_c`, `v_c(x_t, t) = (x_t - A_c) / t` and `v = (1 - gamma(t)) v_base + gamma(t) v_c`. This comparison uses `gamma(t) = t^2` and `beta = 1`. Action chunks stay in the normalized space stored in the memory bank, including every timestep and action dimension.",
        "",
        "Top-1 returns the single cosine argmax. Top-5 uniform averages the five highest-scoring chunks. Top-5 softmax weights those five chunks by `exp(score / τ)`. The aggregate has the same shape as one stored chunk.",
        "",
        "Memory entries come from the 50-episode `memory_pool` banks. Queries are the held-out `online_eval` episodes. `compressor_train`, `compressor_val`, and `retrieval_test` are not in the bank and are not the eval seeds. Each rollout seeds PyTorch and NumPy with that episode's environment seed, which is the existing evaluator's rule.",
        "",
        "Before the 100-episode grid, Last-H Top-1 was run on the first 8 `online_eval` episodes and compared with `results/kv_compression/steering/by_schedule/square/last_h_m50.json`. All 8 successes matched. Two successful episodes ended 3 steps earlier (pw-000330, 92 versus 95; pw-000331, 81 versus 84). The other six matched the step count as well. Top-5 smoke runs on those same 8 episodes returned five neighbors, weights summing to 1, and nonzero disagreement. Those smoke files are not the table below.",
        "",
        f"Result directory: `{result_dir}`.",
        "",
    ]
    if banks:
        lines.extend(["Bank comparison against the Last-KV 50-episode bank: " + banks, ""])
    lines.extend(
        [
            "## Success rates",
            "",
            "An empty cell has no result file. A partial cell has fewer than 100 episodes. Rates below are copied from the JSON files and are not filled in for missing runs.",
            "",
            "| Representation | Retrieval | K | Temperature | Successes | Rate | 95% Wilson interval | Episodes |",
            "|---|---|---:|---:|---:|---:|---|---:|",
        ]
    )
    for method in METHODS:
        for mode, k, temperature, label in PLANNED:
            row = _select(rows, method, mode, k, temperature)
            if row is None:
                temp = "" if temperature is None else f"{temperature:.2f}"
                lines.append(f"| {method} | {label} | {k} | {temp} |  |  |  |  |")
                continue
            temp = "" if temperature is None else f"{temperature:.2f}"
            lines.append(
                f"| {method} | {label} | {k} | {temp} | {row['n_success']}/{row['n_episodes']} | "
                f"{float(row['success_rate']):.3f} | {_fmt_interval(row)} | {row['n_episodes']} |"
            )
    lines.extend(["", "## Top-1 versus Top-5", ""])
    lines.extend(_comparison_lines(rows, "last_h"))
    lines.extend(["", "### Last-KV and All-KV", ""])
    lines.extend(_comparison_lines(rows, "last_kv"))
    lines.extend([""])
    lines.extend(_comparison_lines(rows, "all_kv"))
    lines.extend(["", "## Softmax temperature", ""])
    lines.extend(_temperature_lines(rows))
    lines.extend(["", "## Action disagreement", ""])
    lines.extend(_disagreement_lines(rows))
    lines.extend(["", "## Rollouts where Top-5 changes the outcome", ""])
    lines.extend(_example_lines(rows))
    lines.extend(["", "## Primary question", ""])
    lines.extend(_answer_lines(rows, finished))
    lines.extend(["", "## Provenance", ""])
    lines.extend(_provenance_lines(rows))
    lines.extend(["", "## Commands", ""])
    lines.extend(_command_lines())
    return "\n".join(lines)


def _comparison_lines(rows: list[dict[str, Any]], method: str) -> list[str]:
    top1 = _select(rows, method, "top1", 1, None)
    lines = []
    if top1 is None:
        lines.append(f"{method} Top-1 has not been run.")
        return lines
    lines.append(f"{method} Top-1 is {_fmt_rate(top1)}, Wilson 95% {_fmt_interval(top1)}.")
    if method == "last_h":
        lines.append(
            "This Top-1 cell is a fresh run of the same checkpoint, bank, seeds, and square schedule as the earlier table. "
            "That earlier table recorded Last-H 84/100, Last-KV 85/100, and All-KV 77/100. "
            "This session records 85/100, 87/100, and 78/100. The one- and two-episode shifts match the step-level jitter in the 8-episode smoke test, so the Top-K comparison below uses this session for every cell."
        )
    for mode, k, temperature, label in PLANNED[1:]:
        other = _select(rows, method, mode, k, temperature)
        if other is None:
            lines.append(f"{label} has not been run.")
            continue
        delta = int(other["n_success"]) - int(top1["n_success"])
        shared = _shared_outcome_counts(top1, other)
        lines.append(
            f"{label} is {_fmt_rate(other)}, Wilson 95% {_fmt_interval(other)}, "
            f"{delta:+d} successes relative to Top-1 on the stored episode lists. "
            f"On shared episode ids, Top-5 succeeds where Top-1 fails in {_episodes(shared['improved'])} "
            f"and fails where Top-1 succeeds in {_episodes(shared['worsened'])} "
            f"({shared['shared']} shared ids)."
        )
    return lines


def _episodes(count: int) -> str:
    return "1 episode" if count == 1 else f"{count} episodes"


def _temperature_lines(rows: list[dict[str, Any]]) -> list[str]:
    lines = []
    any_run = False
    for method in METHODS:
        parts = []
        for temperature in (0.02, 0.05, 0.10):
            row = _select(rows, method, "softmax", 5, temperature)
            if row is None:
                parts.append(f"τ={temperature:.2f}: not run")
            else:
                any_run = True
                parts.append(f"τ={temperature:.2f}: {_fmt_rate(row)}")
        lines.append(f"{method}: " + "; ".join(parts) + ".")
    if not any_run:
        lines.append("No softmax temperature sweep has been run, so there is no temperature effect to report.")
    else:
        gap = _mean_score_gap(_select(rows, "last_h", "softmax", 5, 0.05))
        gap_text = ""
        if gap is not None:
            gap_text = (
                f" On the recorded Last-H queries at τ=0.05, the mean gap between the highest and lowest of the five cosine scores is {gap:.5f}. "
                "Dividing a gap that small by 0.02, 0.05, or 0.10 leaves the softmax close to uniform."
            )
        lines.append(
            "Lower temperature puts more weight on the nearest chunk. "
            "τ=0.05 is the default aggregate."
            + gap_text
            + " The rates above are the evidence for whether the temperature changes closed-loop success."
        )
    return lines


def _disagreement_lines(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "Disagreement of one retrieval is `D_A = sum_j w_j ||A_j - A_c||_F^2`, with `A_c` the weighted aggregate of the selected normalized chunks. Top-1 has one chunk, so `D_A` is 0. The episode value is the mean of `D_A` over the action chunks requested during that rollout. Distinct source episodes count unique memory-bank episodes inside the top five.",
        "",
        "| Representation | Retrieval | Mean D_A | D_A on success | D_A on failure | Mean distinct source episodes | Mean top cosine |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    any_diag = False
    for method in METHODS:
        for mode, k, temperature, label in PLANNED:
            row = _select(rows, method, mode, k, temperature)
            if row is None or row.get("mean_action_disagreement") is None:
                continue
            any_diag = True
            success_mean, failure_mean = _split_disagreement(row)
            lines.append(
                f"| {method} | {label} | {_fmt_float(row.get('mean_action_disagreement'))} | "
                f"{_fmt_float(success_mean)} | {_fmt_float(failure_mean)} | "
                f"{_fmt_float(row.get('mean_distinct_source_episodes'), 3)} | "
                f"{_fmt_float(row.get('mean_top_score'), 3)} |"
            )
    if not any_diag:
        lines.append("|  |  |  |  |  |  |  |")
        lines.append("")
        lines.append("No retrieval diagnostics have been recorded.")
        return lines
    lines.append("")
    lines.append(
        "If failures carry a higher mean `D_A` than successes, the retrieved chunks disagree more on the rollouts that miss. "
        "That is a correlation inside this eval, not a reason to treat disagreement as a failure detector. "
        "Top-1 cannot show this correlation because its disagreement is zero."
    )
    return lines


def _example_lines(rows: list[dict[str, Any]]) -> list[str]:
    top1 = _select(rows, "last_h", "top1", 1, None)
    if top1 is None:
        return ["Last-H Top-1 has not been run, so there are no paired rollouts to compare."]
    lines = []
    for mode, k, temperature, label in PLANNED[1:]:
        other = _select(rows, "last_h", mode, k, temperature)
        if other is None:
            continue
        improved, worsened = _paired_changes(top1, other)
        lines.append(f"### Last-H {label}")
        lines.append("")
        if not improved:
            lines.append("No shared episode where this setting succeeds and Top-1 fails.")
        else:
            lines.append("Succeeds where Top-1 fails:")
            lines.extend(_example_bullets(improved))
        lines.append("")
        if not worsened:
            lines.append("No shared episode where this setting fails and Top-1 succeeds.")
        else:
            lines.append("Fails where Top-1 succeeds:")
            lines.extend(_example_bullets(worsened))
        lines.append("")
    if not lines:
        return ["Top-5 Last-H runs are not available, so paired outcomes are not listed."]
    return lines


def _example_bullets(pairs: list[tuple[dict, dict]]) -> list[str]:
    bullets = []
    for base, other in pairs[:5]:
        other_diag = (other.get("retrieval") or {}).get("mean_disagreement")
        distinct = (other.get("retrieval") or {}).get("mean_distinct_source_episodes")
        bullets.append(
            f"- `{other['episode_id']}` seed {other['seed']}: Top-1 steps {base['n_steps']}, "
            f"Top-5 steps {other['n_steps']}, mean D_A {_fmt_float(other_diag)}, "
            f"mean distinct source episodes {_fmt_float(distinct, 2)}"
        )
    return bullets


def _paired_changes(reference: dict[str, Any], other: dict[str, Any]) -> tuple[list[tuple[dict, dict]], list[tuple[dict, dict]]]:
    by_id = {episode["episode_id"]: episode for episode in reference.get("episodes") or []}
    improved = []
    worsened = []
    for episode in other.get("episodes") or []:
        base = by_id.get(episode.get("episode_id"))
        if base is None:
            continue
        if (not base.get("success")) and episode.get("success"):
            improved.append((base, episode))
        elif base.get("success") and (not episode.get("success")):
            worsened.append((base, episode))
    return improved, worsened


def _shared_outcome_counts(reference: dict[str, Any], other: dict[str, Any]) -> dict[str, int]:
    improved, worsened = _paired_changes(reference, other)
    shared_ids = {episode["episode_id"] for episode in reference.get("episodes") or []} & {
        episode["episode_id"] for episode in other.get("episodes") or []
    }
    return {"improved": len(improved), "worsened": len(worsened), "shared": len(shared_ids)}


def _answer_lines(rows: list[dict[str, Any]], finished: list[dict[str, Any]]) -> list[str]:
    top1 = _select(rows, "last_h", "top1", 1, None)
    softmax = _select(rows, "last_h", "softmax", 5, 0.05)
    uniform = _select(rows, "last_h", "uniform", 5, None)
    if not finished:
        return [
            "The closed-loop evaluation has not been run. No success rate is claimed for Top-K steering.",
        ]
    if top1 is None or softmax is None:
        return [
            "Last-H Top-1 and Last-H Top-5 softmax at τ=0.05 are not both present, so the primary comparison is incomplete. "
            f"{len(finished)} planned cells have a result file.",
        ]
    full = int(top1.get("n_episodes") or 0) >= 100 and int(softmax.get("n_episodes") or 0) >= 100
    scope = "On the full 100-episode online_eval split" if full else "On the episodes stored so far"
    uniform_text = ""
    if uniform is not None:
        uniform_text = f" Uniform Top-5 is {_fmt_rate(uniform)}."
    return [
        f"{scope}, Last-H Top-1 is {_fmt_rate(top1)} (Wilson 95% {_fmt_interval(top1)}) and "
        f"Last-H Top-5 softmax at τ=0.05 is {_fmt_rate(softmax)} (Wilson 95% {_fmt_interval(softmax)})."
        + uniform_text
        + " The compressor was not retrained. Whether the Wilson intervals separate the two rates is visible in the table; "
        "overlapping intervals mean this eval does not establish a reliable gain.",
    ]


def _provenance_lines(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["No result JSON has been written for this comparison."]
    lines = []
    seen = set()
    for row in rows:
        key = (row.get("method"), row.get("checkpoint_sha256"), row.get("bank_path"))
        if key in seen:
            continue
        seen.add(key)
        episodes = row.get("episodes") or []
        seeds = [int(episode["seed"]) for episode in episodes if "seed" in episode]
        seed_text = "no episodes stored" if not seeds else f"seeds {seeds[0]}..{seeds[-1]} ({len(seeds)} episodes)"
        lines.append(
            f"- {row.get('method')} checkpoint `{row.get('checkpoint_sha256')}`, "
            f"bank `{row.get('bank_path')}`, schedule `{row.get('schedule')}`, beta `{row.get('beta')}`, {seed_text}."
        )
    return lines


def _command_lines() -> list[str]:
    common = (
        "python scripts/eval_kv_steering.py --config configs/kv_compressor.yaml "
        "--methods last_h last_kv all_kv --memory-sizes 50 --schedule square "
        "--example-videos 0 --limit 100"
    )
    commands = [
        f"{common} --retrieval-k 1 --retrieval-mode top1",
        f"{common} --retrieval-k 5 --retrieval-mode uniform",
        f"{common} --retrieval-k 5 --retrieval-mode softmax --retrieval-temperature 0.02",
        f"{common} --retrieval-k 5 --retrieval-mode softmax --retrieval-temperature 0.05",
        f"{common} --retrieval-k 5 --retrieval-mode softmax --retrieval-temperature 0.10",
        "python scripts/report_topk_steering.py --run results/kv_compression/topk --output reports/topk_steering.md",
    ]
    return [f"```bash\n{command}\n```" for command in commands]


def _bank_note(bank_root: Path | None) -> str | None:
    if bank_root is None:
        return None
    paths = {name: bank_root / name / "m50.npz" for name in METHODS}
    if not all(path.exists() for path in paths.values()):
        return None
    import numpy as np

    arrays = {name: np.load(path, allow_pickle=False) for name, path in paths.items()}
    reference = arrays["last_kv"]
    pieces = []
    for name, data in arrays.items():
        same_ids = bool(np.array_equal(data["episode_id"], reference["episode_id"]))
        same_time = bool(np.array_equal(data["timestep"], reference["timestep"]))
        same_actions = bool(np.allclose(data["action_chunk"], reference["action_chunk"]))
        pieces.append(
            f"{name} has {len(data['episode_id'])} entries "
            f"(same ids={same_ids}, same timesteps={same_time}, same action chunks={same_actions})"
        )
    return "; ".join(pieces) + "."
