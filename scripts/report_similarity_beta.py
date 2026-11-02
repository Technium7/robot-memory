#!/usr/bin/env python3
"""Compare fixed beta=1 with proposal beta = max(0, cosine)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_memory.paths import apply_default_env, reports_dir, results_dir  # noqa: E402


def _load(path: Path) -> dict | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    return payload if "success_rate" in payload else None


def _line(label: str, row: dict | None) -> str:
    if row is None:
        return f"| {label} |  |  |  |  |"
    beta = row.get("mean_steering_beta")
    beta_text = "" if beta is None else f"{float(beta):.3f}"
    return (
        f"| {label} | {row['n_success']}/{row['n_episodes']} | {float(row['success_rate']):.3f} | "
        f"[{float(row['wilson_low']):.3f}, {float(row['wilson_high']):.3f}] | {beta_text} |"
    )


def _schedule_line(name: str, gamma: str, row: dict | None) -> str:
    if row is None:
        return f"| {name} | {gamma} |  |  |  |"
    return (
        f"| {name} | {gamma} | {row['n_success']}/{row['n_episodes']} | {float(row['success_rate']):.3f} | "
        f"[{float(row['wilson_low']):.3f}, {float(row['wilson_high']):.3f}] |"
    )


def _shared(reference: dict, other: dict) -> tuple[int, int]:
    by_id = {episode["episode_id"]: episode for episode in reference.get("episodes") or []}
    improved = worsened = 0
    for episode in other.get("episodes") or []:
        base = by_id.get(episode.get("episode_id"))
        if base is None:
            continue
        if episode.get("success") and not base.get("success"):
            improved += 1
        elif base.get("success") and not episode.get("success"):
            worsened += 1
    return improved, worsened


def _schedule_note(schedules: dict[str, dict]) -> str:
    square = schedules["square"]
    parts = []
    for name in ("sqrt", "early"):
        gained, lost = _shared(square, schedules[name])
        parts.append(
            f"`{name}` succeeds where `t^2` fails in {gained} episodes and fails where `t^2` succeeds in {lost}"
        )
    return (
        "Relative to `t^2`: "
        + "; ".join(parts)
        + ". Overlapping Wilson intervals mean 100 episodes do not separate these schedules."
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    apply_default_env()
    root = results_dir() / "kv_compression"
    rows = {
        "last_h_fixed": _load(root / "topk" / "last_h_m50_k1_top1.json"),
        "last_h_sim": _load(root / "similarity_beta" / "last_h_m50_k1_top1_simbeta.json"),
        "full_h_fixed": _load(root / "upper_bound" / "full_h_m50_k1_top1.json"),
        "full_h_sim": _load(root / "similarity_beta" / "full_h_m50_k1_top1_simbeta.json"),
    }
    schedules = {
        "sqrt": _load(root / "similarity_beta" / "sqrt" / "last_h_m50_k1_top1_simbeta.json"),
        "early": _load(root / "similarity_beta" / "early" / "last_h_m50_k1_top1_simbeta.json"),
        "square": rows["last_h_sim"],
    }
    output = args.output or (reports_dir() / "similarity_beta.md")
    lines = [
        "# Cosine similarity as the steering weight",
        "",
        "The proposal sets `beta = max(0, cos(z_now, z_r))` and `gamma(t) = beta * s_flow(t)`. The retrieved chunk `A_c` is unchanged. The cosine scales how strongly the flow field points at that chunk. The first table uses `s_flow(t) = t^2`. The baseline there uses `beta = 1` on the same top-1 retrieval.",
        "",
        "| Condition | Successes | Rate | 95% Wilson interval | Mean beta |",
        "|---|---:|---:|---|---:|",
        _line("Last-H top-1, beta = 1", rows["last_h_fixed"]),
        _line("Last-H top-1, beta = max(0, cosine)", rows["last_h_sim"]),
        _line("Full H top-1, beta = 1", rows["full_h_fixed"]),
        _line("Full H top-1, beta = max(0, cosine)", rows["full_h_sim"]),
        "",
    ]
    if any(row is None for row in rows.values()):
        missing = [name for name, row in rows.items() if row is None]
        lines.append("Not run: " + ", ".join(missing) + ".")
    else:
        lines.append(
            "Retrieved cosines on these banks are usually above 0.9, so `beta` stays close to 1. "
            "A rate inside the other condition's Wilson interval is not a separated difference on 100 episodes."
        )
    lines.extend(
        [
            "",
            "## Last-H schedule with beta = max(0, cosine)",
            "",
            "Same Last-H top-1 bank, same 100 episodes, and the same per-chunk cosine beta. Only `s_flow(t)` changes. `sqrt` is `t^0.5`, `early` is `t`, and `square` is `t^2`.",
            "",
            "| Schedule | gamma | Successes | Rate | 95% Wilson interval |",
            "|---|---|---:|---:|---|",
            _schedule_line("sqrt", "t^0.5", schedules["sqrt"]),
            _schedule_line("early", "t", schedules["early"]),
            _schedule_line("square", "t^2", schedules["square"]),
            "",
        ]
    )
    if any(row is None for row in schedules.values()):
        missing = [name for name, row in schedules.items() if row is None]
        lines.append("Schedule cells not run: " + ", ".join(missing) + ".")
    else:
        lines.append(_schedule_note(schedules))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
