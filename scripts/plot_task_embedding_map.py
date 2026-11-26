#!/usr/bin/env python3
"""How close tasks are in each retrieval key's embedding space.

Keys, all on the same shared 50-episode bank rows (35 tasks):
  raw         the raw 960-D VLM prefix (L2-normalized)
  compressed  Xing's general compressor (same-task DTW loss, no centering)
  ema         Xing's EMA-centered compressor (same-task DTW loss)
  plus any extra compressor checkpoints passed with --compressors.

Figure 1 (task_embedding_map.png): a 2-D projection (UMAP by default) of 100 windows per task per key, with the
three opposite-direction twin pairs and two helpful borrow pairs highlighted.
Figure 2 (task_borrow_heatmap.png): for each task (row), the share of its windows
whose top-1 neighbor among the other 34 tasks comes from each column task.

--method umap (default; needs umap-learn, e.g. ~/.venvs/robot-memory-viz) uses cosine distance,
60 neighbors, min_dist 0.5 (wide neighborhoods keep the global layout). --method tsne is a built-in fallback with no extra dependency: perplexity 30,
early exaggeration 12 for 250 of 1000 iterations, fixed seed.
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
BACKGROUND = "#c9c7c0"
# validated default categorical slots 1-5, fixed order
PAIRS = [
    ("coffee-push-v3", "coffee-pull-v3", "#2a78d6", "twin"),
    ("assembly-v3", "disassemble-v3", "#eb6834", "twin"),
    ("plate-slide-v3", "plate-slide-back-v3", "#1baf7a", "twin"),
    ("stick-push-v3", "stick-pull-v3", "#eda100", "helpful"),
    ("sweep-into-v3", "hand-insert-v3", "#e87ba4", "helpful"),
]


def tsne(x: torch.Tensor, perplexity: float = 30.0, iters: int = 1000, seed: int = 0) -> np.ndarray:
    """Exact t-SNE on cosine distances. x: (n, d) unit rows."""
    n = x.shape[0]
    dist = (1.0 - x @ x.T).clamp_min(0)
    dist.fill_diagonal_(float("inf"))
    target = np.log(perplexity)
    lo = torch.full((n, 1), 1e-3, device=x.device)
    hi = torch.full((n, 1), 1e4, device=x.device)
    for _ in range(60):  # binary search for per-row precision
        beta = (lo * hi).sqrt()
        logits = -dist * beta
        p = torch.softmax(logits, dim=1)
        entropy = -(p * torch.log(p.clamp_min(1e-12))).sum(1, keepdim=True)
        too_flat = entropy > target
        lo = torch.where(too_flat, beta, lo)
        hi = torch.where(too_flat, hi, beta)
    p = torch.softmax(-dist * (lo * hi).sqrt(), dim=1)
    p = (p + p.T) / (2 * n)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    y = (torch.randn(n, 2, generator=gen) * 1e-4).to(x.device)
    velocity = torch.zeros_like(y)
    lr = max(n / 12.0, 50.0)
    for step in range(iters):
        exaggeration = 12.0 if step < 250 else 1.0
        momentum = 0.5 if step < 250 else 0.8
        diff = y[:, None, :] - y[None, :, :]
        w = 1.0 / (1.0 + (diff**2).sum(-1))
        w.fill_diagonal_(0)
        q = w / w.sum()
        grad = 4 * (((exaggeration * p - q) * w)[:, :, None] * diff).sum(1)
        velocity = momentum * velocity - lr * grad
        y = y + velocity
        y = y - y.mean(0)
    return y.cpu().numpy()


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compressors", nargs="*", default=[])
    parser.add_argument("--per-task", type=int, default=100)
    parser.add_argument("--method", choices=["umap", "tsne"], default="umap")
    parser.add_argument("--neighbors", type=int, default=60)
    parser.add_argument("--min-dist", type=float, default=0.5)
    parser.add_argument("--plain", action="store_true",
                        help="General view: all windows in grey, every task's centroid marked and labelled, no pair "
                        "highlights (writes task_embedding_map_plain.png, skips the heatmap)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--label", nargs="*", default=[], help="Panel title for each --compressors entry, in order.")
    parser.add_argument("--suffix", default="", help="Appended to every output file name, e.g. _cross_task.")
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
            z = module(compressor_input(raw_z.unsqueeze(1), "last_h")).float()
        z = torch.nn.functional.normalize(z, dim=-1)
        mean = getattr(module, "center_mean", None)
        return apply_mean_center(z, mean.float()) if mean is not None else z

    keys = {
        "Raw VLM prefix": raw_z,
        "Compressor (Xing, same-task loss)": embed(benchmark / "compressor" / "checkpoints" / "general_last_h.pt"),
        "EMA compressor (Xing, same-task loss)": embed(benchmark / "compressor_ema" / "checkpoints" / "general_last_h_ema.pt"),
    }
    for index, path in enumerate(args.compressors):
        name = args.label[index] if index < len(args.label) else Path(path).stem.removeprefix("general_last_h_ema_")
        keys[name] = embed(Path(path))

    order = sorted(set(tasks))
    rng = np.random.default_rng(0)
    sample = np.concatenate([rng.choice(np.flatnonzero(tasks == t), size=min(args.per_task, int((tasks == t).sum())), replace=False) for t in order])
    sample_tasks = tasks[sample]

    # Figure 1: t-SNE maps
    highlighted = {t for a, b, _, _ in PAIRS for t in (a, b)}
    width = 6.6 if args.plain else 5.2
    if args.plain:
        fig, grid = plt.subplots(2, len(keys), figsize=(width * len(keys), width + 2.6), facecolor=SURFACE,
                                 gridspec_kw={"height_ratios": [3.2, 1]})
        axes, dist_axes = grid[0], grid[1]
    else:
        fig, axes = plt.subplots(1, len(keys), figsize=(width * len(keys), width + 0.4), facecolor=SURFACE)
        dist_axes = [None] * len(keys)
    stats = {}
    pair_rng = np.random.default_rng(1)
    n_pairs = 40000
    ia = pair_rng.integers(0, len(sample), n_pairs)
    ib = pair_rng.integers(0, len(sample), n_pairs)
    keep = ia != ib
    ia, ib = ia[keep], ib[keep]
    same = sample_tasks[ia] == sample_tasks[ib]
    for ax, dax, (name, z) in zip(np.atleast_1d(axes), dist_axes, keys.items()):
        if args.method == "umap":
            import umap

            reducer = umap.UMAP(n_neighbors=args.neighbors, min_dist=args.min_dist, metric="cosine", random_state=0)
            y = reducer.fit_transform(z[sample].numpy())
        else:
            reducer = None
            y = tsne(z[sample].to(args.device))
        _style(ax)
        if args.plain:
            # task centroid = normalized mean of all its bank windows, placed into the same map
            cent = torch.nn.functional.normalize(torch.stack([z[torch.from_numpy(tasks == t)].float().mean(0) for t in order]), dim=-1)
            if reducer is not None:
                c2 = reducer.transform(cent.numpy())
            else:
                c2 = np.stack([y[sample_tasks == t].mean(0) for t in order])
            ax.scatter(y[:, 0], y[:, 1], s=4, color=BACKGROUND, linewidths=0, alpha=0.55)
            ax.scatter(c2[:, 0], c2[:, 1], s=38, color=INK, edgecolors=SURFACE, linewidths=1.5, zorder=3)
            for t, (cx, cy) in zip(order, c2):
                ax.annotate(t.removesuffix("-v3"), (cx, cy), xytext=(4, 3), textcoords="offset points",
                            fontsize=6.8, color=INK, zorder=4,
                            bbox=dict(boxstyle="round,pad=0.1", fc=SURFACE, ec="none", alpha=0.7))
            ax.set_title(name, loc="left", fontsize=10, color=INK)
            # cosine distributions: window pairs from the same task vs from different tasks
            zs = z[sample].float()
            cos = (zs[ia] * zs[ib]).sum(-1).numpy()
            within, between = cos[same], cos[~same]
            bins = np.linspace(-1.0, 1.0, 101)
            dax.set_facecolor(SURFACE)
            for side in ("top", "right", "left"):
                dax.spines[side].set_visible(False)
            dax.spines["bottom"].set_color(GRID)
            dax.tick_params(colors=MUTED, length=0, labelsize=8)
            dax.set_yticks([])
            for values, color, label in ((between, "#9a9893", "different tasks"), (within, "#2a78d6", "same task")):
                dax.hist(values, bins=bins, density=True, histtype="stepfilled", color=color, alpha=0.35, linewidth=0)
                dax.hist(values, bins=bins, density=True, histtype="step", color=color, linewidth=1.5)
                med = float(np.median(values))
                dax.axvline(med, color=color, linewidth=1.2, linestyle="--")
            mw, mb = float(np.median(within)), float(np.median(between))
            dax.set_xlim(-1.0, 1.0)
            dax.set_title(f"Cosine between windows: same task {mw:.2f}, different tasks {mb:.2f} (median), gap {mw - mb:.2f}",
                          loc="left", fontsize=8.5, color=INK)
            stats[name] = {"median_within": mw, "median_between": mb, "gap": mw - mb}
            continue
        other = ~np.isin(sample_tasks, list(highlighted))
        ax.scatter(y[other, 0], y[other, 1], s=4, color=BACKGROUND, linewidths=0, alpha=0.6)
        for a, b, color, _kind in PAIRS:
            for task, filled in ((a, True), (b, False)):
                m = sample_tasks == task
                ax.scatter(y[m, 0], y[m, 1], s=14, marker="o" if filled else "^",
                           facecolors=color if filled else "none", edgecolors=color, linewidths=0.9)
                cx, cy = np.median(y[m], axis=0)
                ax.annotate(task.removesuffix("-v3"), (cx, cy), fontsize=7.5, color=INK, ha="center", va="center",
                            bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none", alpha=0.8))
        ax.set_title(name, loc="left", fontsize=10, color=INK)
        # numeric closeness: within-task vs between-task cosine, twin centroid cosine
        zs = z.float()
        cent = torch.nn.functional.normalize(torch.stack([zs[torch.from_numpy(tasks == t)].mean(0) for t in order]), dim=-1)
        cc = cent @ cent.T
        idx = {t: i for i, t in enumerate(order)}
        off = cc[~torch.eye(len(order), dtype=torch.bool)]
        stats[name] = {
            "centroid_cosine_median_all_pairs": float(off.median()),
            "pairs": {f"{a.removesuffix('-v3')}~{b.removesuffix('-v3')}": float(cc[idx[a], idx[b]]) for a, b, _, _ in PAIRS},
        }
    from matplotlib.lines import Line2D

    method = "UMAP, cosine" if args.method == "umap" else "t-SNE"
    if args.plain:
        from matplotlib.patches import Patch

        fig.legend(handles=[Line2D([], [], marker="o", linestyle="none", color=BACKGROUND, label="memory windows"),
                            Line2D([], [], marker="o", linestyle="none", color=INK, label="task centroid (mean embedding)"),
                            Patch(color="#2a78d6", alpha=0.5, label="window pairs from the same task"),
                            Patch(color="#9a9893", alpha=0.5, label="window pairs from different tasks")],
                   loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor=INK)
        print(json.dumps(stats, indent=1))
        fig.suptitle(f"How the 35 tasks cluster in each retrieval key's embedding space ({method}, {args.per_task} windows per task)",
                     x=0.01, ha="left", fontsize=11, color=INK)
        fig.tight_layout(rect=(0, 0.04, 1, 0.96))
        fig.savefig(OUT / f"task_embedding_map_plain{args.suffix}.png", dpi=160, facecolor=SURFACE)
        plt.close(fig)
        return 0
    handles = []

    for a, b, color, kind in PAIRS:
        label = f"{a.removesuffix('-v3')} ● / {b.removesuffix('-v3')} ▲ ({'opposite twin' if kind == 'twin' else 'helpful borrow'})"
        handles.append(Line2D([], [], marker="o", linestyle="none", color=color, label=label))
    handles.append(Line2D([], [], marker="o", linestyle="none", color=BACKGROUND, label="other 25 tasks"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle(f"Where tasks sit in each retrieval key's embedding space ({method}, {args.per_task} windows per task)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    fig.savefig(OUT / f"task_embedding_map{args.suffix}.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)

    # Figure 2: top-1 borrow heatmaps (held out: own task excluded)
    fig, axes = plt.subplots(1, len(keys), figsize=(6.0 * len(keys), 6.4), facecolor=SURFACE)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#fcfcfb", "#cde2fb", "#86b6ef", "#2a78d6", "#184f95", "#0d366b"])
    for ax, (name, z) in zip(np.atleast_1d(axes), keys.items()):
        zs = z.float().to(args.device)
        t_idx = torch.tensor([order.index(t) for t in tasks], device=args.device)
        share = torch.zeros(len(order), len(order))
        for i, t in enumerate(order):
            q = (t_idx == i).nonzero()[:, 0]
            sims = zs[q] @ zs.T
            sims[:, t_idx == i] = -9
            picks = t_idx[sims.argmax(1)]
            share[i] = torch.bincount(picks, minlength=len(order)).float().cpu() / len(q)
        stats[name]["mean_top_source_share"] = float(share.max(1).values.mean())
        ax.imshow(share.numpy(), cmap=cmap, vmin=0, vmax=1)
        labels = [t.removesuffix("-v3") for t in order]
        ax.set_xticks(range(len(order)), labels, rotation=90, fontsize=6, color=MUTED)
        ax.set_yticks(range(len(order)), labels, fontsize=6, color=MUTED)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(name, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("borrowed from", fontsize=8, color=MUTED)
    fig.suptitle("Who each held-out task borrows from (share of top-1 picks among the other 34 tasks)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / f"task_borrow_heatmap{args.suffix}.png", dpi=160, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    (OUT / f"task_embedding_stats{args.suffix}.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
