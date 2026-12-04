#!/usr/bin/env python3
"""Rebuild paper tables and figures from committed jsonl. No GPU, no rerun."""

from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "general_task_benchmark"
REPORTS = ROOT / "reports"
PAPER = REPORTS / "paper"
TABLES = PAPER / "tables"
FIGURES = PAPER / "figures"
PILOT = ROOT / "results" / "diffusion_steps" / "pilot"
PILOT_STEPS = (10, 8, 6, 4)
PILOT_TASKS = [
    "assembly-v3",
    "basketball-v3",
    "dial-turn-v3",
    "handle-pull-v3",
    "lever-pull-v3",
    "pick-out-of-hole-v3",
    "push-wall-v3",
    "reach-v3",
]
HOLDOUT = [
    "dial-turn-v3",
    "disassemble-v3",
    "drawer-open-v3",
    "hammer-v3",
    "handle-pull-v3",
    "plate-slide-back-v3",
    "plate-slide-v3",
    "push-wall-v3",
    "reach-v3",
    "sweep-into-v3",
]


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def rate(path: Path) -> dict | None:
    rows = read_jsonl(path)
    if not rows:
        return None
    n = len(rows)
    s = sum(bool(row["success"]) for row in rows)
    return {"n_success": s, "n_episodes": n, "success_rate": s / n}


def successes(path: Path) -> dict[str, bool]:
    return {str(row["episode_id"]): bool(row["success"]) for row in read_jsonl(path)}


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n < 1:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    spread = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (center - spread, center + spread)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_tex(path: Path, caption: str, header: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = "l" + "r" * (len(header) - 1)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\begin{{tabular}}{{{cols}}}",
        r"\toprule",
        " & ".join(header) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    path.write_text("\n".join(lines))


def method_compare() -> dict:
    summary = json.loads((RESULTS / "pca8_e50_method_compare" / "summary.json").read_text())
    remaining = [row for row in summary["tasks"] if row["split"] == "remaining"]
    holdout = [row for row in summary["tasks"] if row["split"] == "holdout-reuse"]
    all_rows = summary["tasks"]

    def macro(rows: list[dict], key: str) -> float:
        return sum(row[key]["success_rate"] for row in rows) / len(rows)

    return {
        "tasks": all_rows,
        "macros": {
            "remaining25": {key: macro(remaining, key) for key in ("base_a20", "default", "top1", "t01")},
            "holdout10": {key: macro(holdout, key) for key in ("base_a20", "default", "top1", "t01")},
            "all35": {key: macro(all_rows, key) for key in ("base_a20", "default", "top1", "t01")},
        },
    }


def paired(ours: dict[str, bool], other: dict[str, bool]) -> tuple[int, int, int]:
    ids = sorted(set(ours) & set(other))
    rescue = sum(1 for i in ids if ours[i] and not other[i])
    lost = sum(1 for i in ids if other[i] and not ours[i])
    return rescue, lost, len(ids)


def save_fig(fig, name: str) -> list[Path]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    pdf = FIGURES / f"{name}.pdf"
    png = FIGURES / f"{name}.png"
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return [pdf, png]


def figure_architecture() -> list[Path]:
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    ax.axis("off")
    boxes = [
        (0.2, 1.1, "Frozen SmolVLA"),
        (2.5, 1.1, "Pooled Last-H\n960-D"),
        (4.8, 1.1, "PCA-8 keys"),
        (7.1, 1.1, "Intention top-3\nvelocity mix"),
    ]
    for x, y, text in boxes:
        ax.add_patch(plt.Rectangle((x, y), 2.0, 1.2, fill=False, linewidth=1.2))
        ax.text(x + 1.0, y + 0.6, text, ha="center", va="center", fontsize=9)
    for x in (2.2, 4.5, 6.8):
        ax.annotate("", xy=(x + 0.3, 1.7), xytext=(x, 1.7), arrowprops=dict(arrowstyle="->"))
    ax.set_title("Default PCA-8 intention steering")
    return save_fig(fig, "fig1_architecture")


def figure_35task(compare: dict) -> list[Path]:
    macros = compare["macros"]["all35"]
    labels = ["Base A20", "t≤0.1 off", "Top-1", "Intention k3"]
    values = [macros["base_a20"], macros["t01"], macros["top1"], macros["default"]]
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.bar(labels, [100 * v for v in values], color=["#9aa0a6", "#c5b0d5", "#8da0cb", "#1b9e77"])
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 80)
    ax.set_title("35-task PCA-8 nested E50")
    for i, v in enumerate(values):
        ax.text(i, 100 * v + 1.2, f"{100 * v:.1f}", ha="center", fontsize=8)
    return save_fig(fig, "fig2_35task")


def figure_representation() -> list[Path]:
    widths = json.loads(
        (RESULTS / "holdout10_representation_ablation" / "summary.json").read_text()
    )["e50_width_macros"]
    dims = [2, 4, 8, 16, 32, 64]
    random = [widths[str(d)]["random"] for d in dims]
    pca = [widths[str(d)]["pca"] for d in dims]
    learned = [widths[str(d)]["compressor"] for d in dims]
    fig, ax = plt.subplots(figsize=(6.0, 3.6))

    def _series(values: list) -> tuple[list[int], list[float]]:
        kept = [(d, v) for d, v in zip(dims, values) if v is not None]
        return [d for d, _ in kept], [100 * v for _, v in kept]

    rx, ry = _series(random)
    px, py = _series(pca)
    lx, ly = _series(learned)
    ax.plot(rx, ry, marker="o", label="Random")
    ax.plot(px, py, marker="s", label="PCA")
    ax.plot(lx, ly, marker="^", label="Learned compressor")
    ax.axhline(69.0, linestyle="--", color="gray", linewidth=1, label="Raw Last-H")
    ax.axhline(58.1, linestyle=":", color="gray", linewidth=1, label="Base A20")
    ax.set_xscale("log", base=2)
    ax.set_xticks(dims)
    ax.set_xticklabels([str(d) for d in dims])
    ax.set_xlabel("Retrieval-key dimension")
    ax.set_ylabel("Holdout-10 success (%)")
    ax.set_title("Representation efficiency (nested E50)")
    ax.legend(fontsize=8)
    return save_fig(fig, "fig3_representation")


def figure_expert_autonomous(e100: dict | None) -> list[Path]:
    continual = json.loads((RESULTS / "holdout10_pca8_continual" / "ours" / "summary.json").read_text())

    def mean_key(key: str) -> float:
        rates = [float(row[key]["success_rate"]) for row in continual["tasks"]]
        return sum(rates) / len(rates)

    labels = ["Base", "E10", "E50", "E10+A50\n(60)", "E10+A100\n(110)"]
    values = [
        mean_key("base_a20"),
        mean_key("E10"),
        mean_key("E50"),
        mean_key("E10+A50"),
        mean_key("E10+A100"),
    ]
    if e100 and e100.get("macro") is not None:
        labels.insert(3, "E100\n(100)")
        values.insert(3, e100["macro"])
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.bar(labels, [100 * v for v in values])
    ax.set_ylabel("Holdout-10 success (%)")
    ax.set_ylim(0, 85)
    ax.set_title("Expert vs autonomous memory (PCA-8)")
    return save_fig(fig, "fig4_expert_autonomous")


def rts_macro() -> float:
    rates = []
    for task in HOLDOUT:
        item = rate(RESULTS / "holdout10_retrieve_then_steer" / "eval" / "E50" / f"{task}.jsonl")
        if item is None or item["n_episodes"] != 100:
            raise SystemExit(f"missing RtS jsonl for {task}")
        rates.append(item["success_rate"])
    return sum(rates) / len(rates)


def figure_competing(compare: dict) -> list[Path]:
    labels = ["Base", "RtS-adapted", "Top-1", "Intention k3"]
    hold = compare["macros"]["holdout10"]
    values = [
        100 * hold["base_a20"],
        100 * rts_macro(),
        100 * hold["top1"],
        100 * hold["default"],
    ]
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.bar(labels, values)
    ax.set_ylabel("Holdout-10 success (%)")
    ax.set_title("Competing retrieval on nested E50")
    ax.set_ylim(0, 85)
    return save_fig(fig, "fig5_competing")


def _pilot_jsonl(steps: int, arm: str, task: str) -> Path:
    if arm == "base":
        return PILOT / f"flow{steps}" / "base" / task / f"base_a20_flow{steps}.jsonl"
    if arm == "last_h":
        return PILOT / f"flow{steps}" / "last_h" / task / f"last_h_m50_a20_s25_flow{steps}.jsonl"
    raise ValueError(arm)


def load_reduced_step_pilot() -> dict:
    if not PILOT.exists():
        return {"complete": False, "n_rollouts": 0, "macros": {}}
    macros: dict[str, dict] = {}
    total = 0
    for steps in PILOT_STEPS:
        for arm in ("base", "last_h"):
            rates = []
            latencies = []
            for task in PILOT_TASKS:
                path = _pilot_jsonl(steps, arm, task)
                episodes = read_jsonl(path)
                if len(episodes) != 25:
                    raise SystemExit(f"{path} has {len(episodes)} episodes, expected 25")
                total += len(episodes)
                rates.append(sum(bool(row["success"]) for row in episodes) / len(episodes))
                for episode in episodes:
                    for plan in episode.get("flow_plans") or []:
                        if plan.get("warmup"):
                            continue
                        seconds = plan.get("inference_seconds")
                        if seconds is not None:
                            latencies.append(1000.0 * float(seconds))
            macros[f"{steps}:{arm}"] = {
                "success": sum(rates) / len(rates),
                "latency_ms_p50": statistics.median(latencies),
                "n_episodes": 25 * len(PILOT_TASKS),
                "n_latency": len(latencies),
            }
    return {"complete": total == 1600, "n_rollouts": total, "macros": macros}


def figure_reduced_step(pilot: dict) -> list[Path]:
    steps = list(PILOT_STEPS)
    base_s = [100 * pilot["macros"][f"{n}:base"]["success"] for n in steps]
    mem_s = [100 * pilot["macros"][f"{n}:last_h"]["success"] for n in steps]
    base_t = [pilot["macros"][f"{n}:base"]["latency_ms_p50"] for n in steps]
    mem_t = [pilot["macros"][f"{n}:last_h"]["latency_ms_p50"] for n in steps]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5))
    axes[0].plot(steps, base_s, marker="o", label="Base")
    axes[0].plot(steps, mem_s, marker="s", label="Memory (Last-H top-1)")
    axes[0].set_xlabel("Flow steps")
    axes[0].set_ylabel("Task-macro success (%)")
    axes[0].set_xticks(steps)
    axes[0].invert_xaxis()
    axes[0].set_ylim(0, 70)
    axes[0].legend(fontsize=8)
    axes[1].plot(steps, base_t, marker="o", label="Base")
    axes[1].plot(steps, mem_t, marker="s", label="Memory (Last-H top-1)")
    axes[1].set_xlabel("Flow steps")
    axes[1].set_ylabel("Steady-state p50 latency (ms)")
    axes[1].set_xticks(steps)
    axes[1].invert_xaxis()
    axes[1].legend(fontsize=8)
    fig.suptitle("Reduced-step pilot: learned Last-H compressor, cosine top-1, shared M50 (not PCA-8 intention)")
    fig.tight_layout()
    return save_fig(fig, "fig6_reduced_step")


def load_e100() -> dict | None:
    path = RESULTS / "pca8_e100_holdout" / "summary.json"
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    if not payload.get("complete"):
        return payload | {"macro": None}
    rates = [row["e100"]["success_rate"] for row in payload["tasks"]]
    return payload | {"macro": sum(rates) / len(rates)}


def acquisition_counts() -> dict:
    total50 = 0
    total100 = 0
    for task in HOLDOUT:
        path = RESULTS / "holdout10_pca8_continual" / "ours" / "summary.json"
        payload = json.loads(path.read_text())
        row = next(item for item in payload["tasks"] if item["task"] == task)
        total50 += int(row["attempts_to_a50"])
        total100 += int(row["attempts_to_a100"])
    return {
        "attempts_to_a50": total50,
        "attempts_to_a100": total100,
        "second_500_attempts": total100 - total50,
    }


def _near(value: float, expected: float, places: int = 3) -> bool:
    return round(value, places) == expected


def assert_descriptions_match(compare: dict, e100: dict | None, acq: dict, pilot: dict, rescue: int, lost: int, n: int) -> None:
    """Fail if committed jsonl no longer supports the numbers in the paper write-up."""
    macros = compare["macros"]
    expected = {
        ("remaining25", "base_a20"): 0.415,
        ("remaining25", "default"): 0.526,
        ("remaining25", "top1"): 0.518,
        ("remaining25", "t01"): 0.484,
        ("holdout10", "base_a20"): 0.581,
        ("holdout10", "default"): 0.690,
        ("holdout10", "top1"): 0.672,
        ("holdout10", "t01"): 0.678,
        ("all35", "base_a20"): 0.463,
        ("all35", "default"): 0.573,
        ("all35", "top1"): 0.562,
        ("all35", "t01"): 0.539,
    }
    for (split, key), target in expected.items():
        got = macros[split][key]
        if not _near(got, target):
            raise SystemExit(f"{split} {key} is {got}, write-up says {target}")
    if e100 is None or not e100.get("complete") or not _near(float(e100["macro"]), 0.702):
        raise SystemExit(f"PCA-8 E100 macro {None if not e100 else e100.get('macro')} does not match 0.702")
    if acq["attempts_to_a50"] != 887 or acq["attempts_to_a100"] != 1685 or acq["second_500_attempts"] != 798:
        raise SystemExit(f"acquisition counts {acq} do not match 887 / 1685")
    if rescue != 129 or lost != 91 or n != 1000:
        raise SystemExit(f"RtS paired counts rescues={rescue} loses={lost} n={n}")
    widths = json.loads(
        (RESULTS / "holdout10_representation_ablation" / "summary.json").read_text()
    )["e50_width_macros"]
    width_expected = {
        "2": (0.425, 0.524, 0.519),
        "4": (0.627, 0.636, 0.582),
        "8": (0.689, 0.690, None),
        "16": (0.681, 0.699, None),
        "32": (0.705, 0.686, None),
        "64": (0.688, 0.692, 0.684),
    }
    for dim, (random, pca, learned) in width_expected.items():
        row = widths[dim]
        for key, target in (("random", random), ("pca", pca), ("compressor", learned)):
            got = row[key]
            if target is None:
                if got is not None:
                    raise SystemExit(f"width {dim} {key} is {got}, write-up leaves it blank")
            elif got is None or not _near(got, target):
                raise SystemExit(f"width {dim} {key} is {got}, write-up says {target}")
    sentence = f"Paired n={n}: ours rescues {rescue}, loses {lost}."
    report = (REPORTS / "general_task_benchmark" / "holdout10_retrieve_then_steer.md").read_text()
    if sentence not in report:
        raise SystemExit(f"RtS report is missing {sentence!r}")
    if not pilot.get("complete") or pilot.get("n_rollouts") != 1600:
        raise SystemExit("reduced-step pilot is not the completed 1,600-rollout set")
    pilot_expected = {
        "10:base": (0.335, 335.0),
        "10:last_h": (0.525, 338.5),
        "8:base": (0.340, 280.0),
        "8:last_h": (0.525, 289.7),
        "6:base": (0.330, 236.4),
        "6:last_h": (0.545, 246.8),
        "4:base": (0.365, 188.1),
        "4:last_h": (0.545, 197.8),
    }
    for key, (success, p50) in pilot_expected.items():
        got = pilot["macros"][key]
        if not _near(got["success"], success) or abs(got["latency_ms_p50"] - p50) >= 0.05:
            raise SystemExit(f"pilot {key} is {got}, write-up says {success} / {p50} ms")


def main() -> int:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    compare = method_compare()
    e100 = load_e100()
    pilot = load_reduced_step_pilot()
    acq = acquisition_counts()
    rescue = lost = n = 0
    for task in HOLDOUT:
        ours = successes(
            RESULTS / "holdout10_representation_ablation" / "eval" / "pca8" / "n50" / f"{task}.jsonl"
        )
        rts = successes(RESULTS / "holdout10_retrieve_then_steer" / "eval" / "E50" / f"{task}.jsonl")
        r, l, k = paired(ours, rts)
        rescue += r
        lost += l
        n += k
    assert_descriptions_match(compare, e100, acq, pilot, rescue, lost, n)
    (PAPER / "generated_macros.json").write_text(
        json.dumps(
            {
                "method_compare": compare["macros"],
                "e100": None if not e100 else {"macro": e100.get("macro"), "complete": e100.get("complete")},
                "acquisition": acq,
                "rts_paired": {
                    "ours_rescues": rescue,
                    "ours_loses": lost,
                    "n": n,
                    "report_sentence": f"Paired n={n}: ours rescues {rescue}, loses {lost}.",
                },
                "reduced_step_pilot": {
                    "complete": pilot.get("complete"),
                    "n_rollouts": pilot.get("n_rollouts"),
                    "protocol": "learned Last-H compressor, cosine top-1, shared M50; not PCA-8 intention",
                    "macros": {
                        key: {
                            "success": round(val["success"], 4),
                            "latency_ms_p50": round(val["latency_ms_p50"], 1),
                        }
                        for key, val in pilot.get("macros", {}).items()
                    },
                },
            },
            indent=2,
        )
        + "\n"
    )
    rows = []
    for split, macros in compare["macros"].items():
        rows.append(
            {
                "split": split,
                "base": f"{macros['base_a20']:.3f}",
                "default_k3": f"{macros['default']:.3f}",
                "top1": f"{macros['top1']:.3f}",
                "t01": f"{macros['t01']:.3f}",
            }
        )
    write_csv(TABLES / "experiment_b_35task.csv", rows, ["split", "base", "default_k3", "top1", "t01"])
    write_tex(
        TABLES / "experiment_b_35task.tex",
        "PCA-8 nested E50 on the 35-task roster. Original shared-memory compressor benchmark excluded.",
        ["Split", "Base A20", "Intention k3", "Top-1", r"t$\leq$0.1 off"],
        [[r.replace("_", r"\_") for r in row.values()] for row in rows],
    )
    if e100 and e100.get("complete"):
        e100_rows = [
            {
                "task": row["task"],
                "base": f"{row['base_a20']['success_rate']:.3f}",
                "e50": f"{row['e50']['success_rate']:.3f}",
                "e100": f"{row['e100']['success_rate']:.3f}",
            }
            for row in e100["tasks"]
        ]
        write_csv(
            TABLES / "experiment_d_pca8_e100.csv",
            e100_rows,
            ["task", "base", "e50", "e100"],
        )
    figure_architecture()
    figure_35task(compare)
    figure_representation()
    figure_expert_autonomous(e100)
    figure_competing(compare)
    if pilot.get("complete"):
        h_rows = [
            {
                "steps": steps,
                "base_success": f"{pilot['macros'][f'{steps}:base']['success']:.3f}",
                "memory_success": f"{pilot['macros'][f'{steps}:last_h']['success']:.3f}",
                "base_p50_ms": f"{pilot['macros'][f'{steps}:base']['latency_ms_p50']:.1f}",
                "memory_p50_ms": f"{pilot['macros'][f'{steps}:last_h']['latency_ms_p50']:.1f}",
            }
            for steps in PILOT_STEPS
        ]
        write_csv(
            TABLES / "experiment_h_reduced_step.csv",
            h_rows,
            ["steps", "base_success", "memory_success", "base_p50_ms", "memory_p50_ms"],
        )
        figure_reduced_step(pilot)
    print(f"wrote {PAPER}", flush=True)
    if e100 and e100.get("macro") is not None:
        print(f"PCA-8 E100 macro {e100['macro']:.3f}", flush=True)
    else:
        print("PCA-8 E100 incomplete; fig4 omits E100 pending jsonl", flush=True)
    print(
        f"acquisition A50 {acq['attempts_to_a50']} A100 {acq['attempts_to_a100']} "
        f"second500 {acq['second_500_attempts']}",
        flush=True,
    )
    if pilot.get("complete"):
        print(f"reduced-step pilot {pilot['n_rollouts']} rollouts", flush=True)
    else:
        print("reduced-step pilot incomplete; fig6 omitted", flush=True)
    pca8_root = ROOT / "results" / "diffusion_steps" / "pca8_e50_holdout10" / "sweep"
    if (pca8_root / "plan.json").exists():
        sys.path.insert(0, str(ROOT / "scripts"))
        from report_pca8_reduced_steps import write_report

        pca8 = write_report(pca8_root)
        if pca8.get("complete"):
            pca8_rows = []
            for steps in (10, 8, 6, 4):
                base = next(row for row in pca8["cells"] if row["flow_steps"] == steps and row["arm"] == "base")
                memory = next(row for row in pca8["cells"] if row["flow_steps"] == steps and row["arm"] == "pca8")
                pca8_rows.append(
                    {
                        "flow_evaluations": steps,
                        "base_success": f"{base['macro_success']:.3f}",
                        "memory_success": f"{memory['macro_success']:.3f}",
                        "base_p50_ms": f"{base['latency_ms_p50']:.1f}",
                        "base_p95_ms": f"{base['latency_ms_p95']:.1f}",
                        "memory_p50_ms": f"{memory['latency_ms_p50']:.1f}",
                        "memory_p95_ms": f"{memory['latency_ms_p95']:.1f}",
                    }
                )
            write_csv(
                TABLES / "experiment_h_pca8_reduced_step.csv",
                pca8_rows,
                [
                    "flow_evaluations",
                    "base_success",
                    "memory_success",
                    "base_p50_ms",
                    "base_p95_ms",
                    "memory_p50_ms",
                    "memory_p95_ms",
                ],
            )
            print("PCA-8 reduced-step sweep complete; wrote fig6_reduced_step_pca8", flush=True)
        else:
            print("PCA-8 reduced-step sweep incomplete; fig6_reduced_step_pca8 omitted", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
