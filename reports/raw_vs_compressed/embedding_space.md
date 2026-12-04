# How tasks sit in each retrieval key's embedding space

**Why this matters.** In the held-out setting every memory is borrowed from another task, so the retrieval key
decides *which* task gets borrowed from. Online, most borrows hurt and opposite-direction twins are the worst
([held_out_summary.md](held_out_summary.md), section 2). These figures show why: the keys group tasks by scene, not
by motion.

**Keys compared**, all on the same shared 50-episode-per-task bank (35 tasks):

| Key | What it is |
|---|---|
| Raw VLM prefix | The VLM's prefix output (image, instruction, state), pooled to 960-D. No training. |
| Compressor (Xing) | 960 → 256 → 64 MLP trained so windows with similar future actions (DTW) are close. **Pairs from different tasks are masked out of the loss.** |
| EMA compressor (Xing) | Same, plus EMA mean-centering. The key used in Xing's steering runs. |

## 1. Tasks in general: the EMA compressor separates tasks, the raw prefix barely does

![Task clusters and cosine distributions](task_embedding_map_plain.png)

Top: UMAP of 150 windows per task (grey) with each task's mean embedding (black). Bottom: cosine between pairs of
windows from the same task (blue) and from different tasks (grey). All panels share one x-axis.

| Key | Same task (median) | Different tasks (median) | Gap |
|---|---:|---:|---:|
| Raw VLM prefix | 0.97 | 0.89 | 0.08 |
| Compressor | 0.84 | 0.64 | 0.20 |
| EMA compressor | 0.83 | 0.05 | 0.77 |

- **Raw:** everything sits between 0.75 and 1.0, and the two distributions nearly overlap. The map looks well
  separated only because UMAP stretches small differences.
- **EMA centering** is what pushes different tasks apart (median 0.05) while same-task windows stay at about 0.8–1.0.
- UMAP keeps neighbourhoods, not distances, so compare distances in the bottom row, not in the maps.

## 2. Opposite twins and helpful pairs sit equally close

![Pairs highlighted](task_embedding_map.png)

Same maps with three opposite-direction twins (coffee-push/pull, assembly/disassemble, plate-slide/back) and two
helpful borrow pairs (stick-push/pull, sweep-into/hand-insert) highlighted. In every key, both kinds of pair sit
right next to each other.

## 3. Each task as one point: the twin is always the nearest task

![Task centroids](task_centroid_map.png)

Each task's mean embedding, laid out by classical MDS on cosine distance. Red lines join twins, blue lines join
helpful pairs. Below, each partner's rank among the 34 other tasks by cosine (1 = nearest):

| Pair | Raw prefix | Compressor | EMA compressor |
|---|---|---|---|
| Typical pair of tasks (median cosine) | 0.93 | 0.83 | 0.09 |
| coffee-push ↔ coffee-pull (twin) | **#1**, 0.99 | **#1**, 0.98 | **#1**, 0.95 |
| assembly ↔ disassemble (twin) | **#1**, 0.96 | **#1**, 0.95 | **#1**, 0.96 |
| plate-slide ↔ plate-slide-back (twin) | **#1**, 0.97 | #2, 0.90 | **#1**, 0.86 |
| stick-push ↔ stick-pull (helpful) | #1, 0.99 | #1–3, 0.94 | #1, 0.93 |
| sweep-into ↔ hand-insert (helpful) | #1, 0.99 | #5–10, 0.87 | #4–9, 0.70 |
| pick-place-wall ↔ pick-place (helpful) | #1–2, 0.97 | #3–15, 0.89 | #2–8, 0.71 |

Ranges are given because rank is not symmetric (A's rank for B can differ from B's rank for A).

- Every opposite twin is its partner's nearest task in every key (plate-slide is #2 in the compressor).
- The compressors loosen some helpful pairs (sweep-into, pick-place) while the twins stay #1. That is the wrong way
  round.
- The EMA compressor isolates twins: unrelated tasks are far apart, so the twin is the obvious nearest neighbour.
- A 2-D layout cannot keep all 35 distances; use the ranks for exact closeness.

## 4. Who each task borrows from

![Borrow heatmap](task_borrow_heatmap.png)

Rows: held-out task. Columns: task its top-1 memories come from (own task excluded). Average share of a task's picks
that come from its single most common source: raw **0.69**, compressor 0.43, EMA **0.76**.

- Raw and EMA keys lock onto one neighbour, usually the twin.
- The non-EMA compressor spreads borrowing across many tasks.

## 5. What that borrowing does online

![Borrow map](borrow_map.png)

From the held-out online runs: of 58 borrowed-from pairs with enough episodes, 7 help and 33 hurt. Helpful borrows
share the motion (stick-push ← stick-pull 0.08 → 0.50). Opposite twins collapse (coffee-push ← coffee-pull
0.56 → 0.01). Full tables in [borrow_map.md](borrow_map.md).

## Takeaway and next step

The keys put twins and good borrows equally close (sections 2–3), so retrieval picks the twin (section 4), and
that produces the losses (section 5). The compressors cannot fix this: their training never compares windows from
different tasks. Next: train the same compressor **with cross-task pairs in the loss** (`--cross-task-loss`), so
coffee-push and coffee-pull are pushed apart once their motions diverge. A strict version will leave the evaluated
tasks out of training.

## Reproduce

UMAP needs `umap-learn` (kept out of the project env, e.g. a venv built with `--system-site-packages`):

```bash
export ROBOT_MEMORY_MANIFEST_ONLY=1 PYTHONPATH=$PWD/src PROJECT_ROOT=$PWD
python scripts/plot_task_embedding_map.py --plain --per-task 150   # section 1
python scripts/plot_task_embedding_map.py --per-task 150           # sections 2 and 4
python scripts/plot_task_centroid_map.py                           # section 3
```

`--method tsne` uses a built-in t-SNE with no extra dependency. `--compressors <checkpoint>` adds a panel for any
other EMA-style compressor.
