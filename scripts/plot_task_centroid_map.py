#!/usr/bin/env python3
"""Every task as one point: where task centroids sit in each retrieval key's space.

Keys as in scripts/plot_task_embedding_map.py (raw prefix, Xing's compressor, Xing's
EMA compressor, plus --compressors). A task's centroid is the normalized mean of its
shared-bank windows (EMA keys are centered first, as at retrieval time). Positions come
from classical MDS on cosine distance between centroids, so distances in a panel are
real (up to the projection), unlike UMAP/t-SNE. Lines join the opposite-direction twins
(red) and helpful borrow pairs (blue).

Also prints, per key, each twin's and helpful partner's rank among the 34 other tasks
by centroid cosine (1 = nearest) and how far above the typical pair its cosine is,
in units of the spread of all pair cosines (z-score).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

OUT = ROOT / "reports" / "raw_vs_compressed"
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#1a1a19", "#5f5e5a", "#e4e3df"
TWIN, HELP, DOT = "#e34948", "#2a78d6", "#5f5e5a"
TWINS = [("coffee-push-v3", "coffee-pull-v3"), ("assembly-v3", "disassemble-v3"), ("plate-slide-v3", "plate-slide-back-v3")]
HELPFUL = [("stick-push-v3", "stick-pull-v3"), ("sweep-into-v3", "hand-insert-v3"), ("pick-place-wall-v3", "pick-place-v3")]


def classical_mds(d: np.ndarray) -> np.ndarray:
    n = d.shape[0]
    j = np.eye(n) - 1.0 / n
    b = -0.5 * j @ (d**2) @ j
    values, vectors = np.linalg.eigh(b)
    top = np.argsort(values)[::-1][:2]
    return vectors[:, top] * np.sqrt(np.maximum(values[top], 0))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compressors", nargs="*", default=[])
    args = parser.parse_args()
    from robot_memory.compressors import compressor_input
    from robot_memory.embedding_geometry import apply_mean_center
    from robot_memory.paths import results_dir
    from eval_ema_conditions import _load_shared
    from eval_ema_conditions_raw import _raw_bank
    from eval_kv_steering import _load_encoder

    benchmark = results_dir() / "general_task_benchmark"
    comp = _load_shared(benchmark / "compressor_ema" / "banks" / "shared_m50.npz", 50)
    raw = _raw_bank(benchmark, comp)
    tasks = np.array([str(t) for t in comp["task_id"]])
    raw_z = torch.nn.functional.normalize(raw["z"].float(), dim=-1)

    def embed(path: Path) -> torch.Tensor:
        module = _load_encoder(path.parents[1], "last_h", "cpu", checkpoint_path=path)
        with torch.no_grad():
            z = torch.nn.functional.normalize(module(compressor_input(raw_z.unsqueeze(1), "last_h")).float(), dim=-1)
        mean = getattr(module, "center_mean", None)
        return apply_mean_center(z, mean.float()) if mean is not None else z

    keys = {
        "Raw VLM prefix": raw_z,
        "Compressor (Xing, same-task loss)": embed(benchmark / "compressor" / "checkpoints" / "general_last_h.pt"),
        "EMA compressor (Xing, same-task loss)": embed(benchmark / "compressor_ema" / "checkpoints" / "general_last_h_ema.pt"),
    }
    for path in args.compressors:
        keys[Path(path).stem.removeprefix("general_last_h_ema_")] = embed(Path(path))

    order = sorted(set(tasks))
    idx = {t: i for i, t in enumerate(order)}
    fig, axes = plt.subplots(1, len(keys), figsize=(6.2 * len(keys), 6.6), facecolor=SURFACE)
    report = {}
    for ax, (name, z) in zip(np.atleast_1d(axes), keys.items()):
        cent = torch.nn.functional.normalize(torch.stack([z[torch.from_numpy(tasks == t)].mean(0) for t in order]), dim=-1)
        cos = (cent @ cent.T).numpy()
        off = cos[~np.eye(len(order), dtype=bool)]
        mu, sd = off.mean(), off.std()
        rows = {}
        for kind, pairs in (("twin", TWINS), ("helpful", HELPFUL)):
            for a, b in pairs:
                for x, y in ((a, b), (b, a)):
                    others = np.delete(cos[idx[x]], idx[x])
                    rank = int((others > cos[idx[x], idx[y]]).sum()) + 1
                    rows[f"{x.removesuffix('-v3')} -> {y.removesuffix('-v3')}"] = {
                        "kind": kind, "cosine": float(cos[idx[x], idx[y]]), "rank_of_34": rank,
                        "z": float((cos[idx[x], idx[y]] - mu) / sd),
                    }
        report[name] = {"median_pair_cosine": float(np.median(off)), "pairs": rows}
        pos = classical_mds(np.sqrt(np.clip(2 - 2 * cos, 0, None)))
        ax.set_facecolor(SURFACE)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        for pairs, color in ((TWINS, TWIN), (HELPFUL, HELP)):
            for a, b in pairs:
                ax.plot(*pos[[idx[a], idx[b]]].T, color=color, linewidth=2, zorder=1)
        special = {t for p in TWINS + HELPFUL for t in p}
        for t in order:
            color = TWIN if any(t in p for p in TWINS) else HELP if any(t in p for p in HELPFUL) else DOT
            ax.scatter(*pos[idx[t]], s=46 if t in special else 26, color=color, edgecolors=SURFACE, linewidths=1.5, zorder=2)
            ax.annotate(t.removesuffix("-v3"), pos[idx[t]], xytext=(4, 3), textcoords="offset points",
                        fontsize=7.5 if t in special else 6.5, color=INK if t in special else MUTED, zorder=3)
        ax.set_title(f"{name}\nmedian cosine between tasks {np.median(off):.2f}", loc="left", fontsize=10, color=INK)
    from matplotlib.lines import Line2D

    fig.legend(handles=[Line2D([], [], color=TWIN, linewidth=2, marker="o", label="opposite-direction twins"),
                        Line2D([], [], color=HELP, linewidth=2, marker="o", label="helpful borrow pairs"),
                        Line2D([], [], color=DOT, linestyle="none", marker="o", label="other tasks")],
               loc="lower center", ncol=3, frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle("Every task as one point (task-average embedding, classical MDS on cosine distance)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(OUT / "task_centroid_map.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)
    (OUT / "task_centroid_stats.json").write_text(json.dumps(report, indent=1))
    for name, r in report.items():
        print(f"\n{name} (median pair cosine {r['median_pair_cosine']:.2f})")
        for pair, v in r["pairs"].items():
            print(f"  {v['kind']:8s} {pair:34s} cos {v['cosine']:.3f}  rank {v['rank_of_34']:2d}/34  z {v['z']:+.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
