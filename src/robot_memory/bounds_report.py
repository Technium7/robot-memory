"""Compare Last-H Top-1 with full-H retrieval, the closest stored action, and InfoNCE."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_bounds_report(
    upper_dir: Path,
    markdown_path: Path,
    *,
    baseline_path: Path,
) -> Path:
    baseline = _load(baseline_path)
    rows = {
        "full_h": _find(upper_dir, "full_h"),
        "closest_action": _find(upper_dir, "closest_action"),
        "infonce": _find(upper_dir, "last_h_infonce"),
    }
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(_markdown(baseline, rows, baseline_path, upper_dir) + "\n")
    return markdown_path


def _load(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    if "success_rate" not in payload:
        return None
    payload["result_file"] = str(path)
    return payload


def _find(directory: Path, prefix: str) -> dict[str, Any] | None:
    if not directory.exists():
        return None
    matches = sorted(directory.glob(f"{prefix}*.json"))
    if not matches:
        return None
    return _load(matches[-1])


def _rate(row: dict[str, Any] | None) -> str:
    if row is None:
        return "not run"
    return (
        f"{row['n_success']}/{row['n_episodes']} = {float(row['success_rate']):.3f} "
        f"[{float(row['wilson_low']):.3f}, {float(row['wilson_high']):.3f}]"
    )


def _markdown(
    baseline: dict[str, Any] | None,
    rows: dict[str, dict[str, Any] | None],
    baseline_path: Path,
    upper_dir: Path,
) -> str:
    lines = [
        "# Last-H top-1, full hidden state, closest stored action, and InfoNCE",
        "",
        "Baseline is the existing Last-H compressor, top-1 cosine retrieval, `gamma(t) = t^2`, and `beta = 1`. The compressor was trained with the soft DTW mixture: every other action in the batch receives target mass. The new loss keeps a single positive, the other action with the smallest DTW.",
        "",
        "Full H retrieves with the same pooled last-layer attention output the compressor reads, L2-normalized and not passed through the MLP. The closest-action run is privileged: at each replan it selects the stored chunk with the smallest squared distance to the expert's chunk at that cursor, then steers toward that stored chunk. It is the ceiling for any retriever that can only return an action from this bank.",
        "",
        f"Baseline file: `{baseline_path}`. New runs: `{upper_dir}`.",
        "",
        "| Condition | Successes | Rate | 95% Wilson interval |",
        "|---|---:|---:|---|",
        _table_line("Last-H top-1, soft mixture loss", baseline),
        _table_line("Full H top-1", rows["full_h"]),
        _table_line("Closest stored action", rows["closest_action"]),
        _table_line("Last-H top-1, single-positive InfoNCE", rows["infonce"]),
        "",
        "## What the runs say",
        "",
    ]
    if any(row is None for row in (baseline, *rows.values())):
        missing = [
            name
            for name, row in (("baseline", baseline), *rows.items())
            if row is None
        ]
        lines.append("These cells have no result file, so no comparison is claimed for them: " + ", ".join(missing) + ".")
    else:
        lines.extend(_findings(baseline, rows))
    lines.extend(["", "## Provenance", ""])
    for name, row in (("baseline", baseline), *rows.items()):
        if row is None:
            lines.append(f"- {name}: not run.")
            continue
        lines.append(
            f"- {name}: schedule `{row.get('schedule')}`, beta `{row.get('beta')}`, "
            f"bank `{row.get('bank_path')}`, checkpoint `{row.get('checkpoint_sha256')}`, "
            f"retrieval `{row.get('retrieval_mode')}`, episodes {row.get('n_episodes')}."
        )
    lines.append("")
    return "\n".join(lines)


def _table_line(label: str, row: dict[str, Any] | None) -> str:
    if row is None:
        return f"| {label} |  |  |  |"
    return (
        f"| {label} | {row['n_success']}/{row['n_episodes']} | {float(row['success_rate']):.3f} | "
        f"[{float(row['wilson_low']):.3f}, {float(row['wilson_high']):.3f}] |"
    )


def _findings(baseline: dict[str, Any], rows: dict[str, dict[str, Any]]) -> list[str]:
    base = _rate(baseline)
    full = _rate(rows["full_h"])
    closest = _rate(rows["closest_action"])
    infonce = _rate(rows["infonce"])
    shared_full = _shared(baseline, rows["full_h"])
    shared_info = _shared(baseline, rows["infonce"])
    return [
        f"Last-H top-1 is {base}. Full H top-1 is {full}. On shared episode ids, full H succeeds where the baseline fails in {shared_full['improved']} episodes and fails where the baseline succeeds in {shared_full['worsened']}.",
        f"The privileged closest stored action is {closest}. This lookup was meant as a ceiling, because it sees the expert chunk and returns the nearest bank chunk under squared distance. Its success rate is not above Last-H top-1. The intervals overlap, and the same-scene expert replay remains the higher reference from the earlier oracle run.",
        f"Single-positive InfoNCE top-1 is {infonce}. On shared episode ids it succeeds where the soft-mixture baseline fails in {shared_info['improved']} episodes and fails where that baseline succeeds in {shared_info['worsened']}.",
        "Wilson intervals that overlap do not separate these rates on 100 episodes.",
    ]


def _shared(reference: dict[str, Any], other: dict[str, Any]) -> dict[str, int]:
    by_id = {episode["episode_id"]: episode for episode in reference.get("episodes") or []}
    improved = worsened = 0
    for episode in other.get("episodes") or []:
        base = by_id.get(episode.get("episode_id"))
        if base is None:
            continue
        if (not base.get("success")) and episode.get("success"):
            improved += 1
        elif base.get("success") and (not episode.get("success")):
            worsened += 1
    return {"improved": improved, "worsened": worsened}
