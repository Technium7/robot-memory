# Oracle cross-task retrieval

Memory-held-out diagnostic. Each query is an expert window from the shared 50-episode bank.
Cross-task methods cannot retrieve that task. The same-task oracle also drops the query episode,
so it measures another demonstration of the same task rather than a neighboring window.
Distances use the four Meta-World command dimensions. Direction cosines omit near-zero displacements.
First-step reranking is not in this table: the stored episodes do not all keep camera frames,
so the VLA plan was not recomputed. The published offline VLA error on a different query set
(retrieval-test windows, full chunk, four dimensions) is 0.303 per the veto report.

## Horizon 5

| Method | DTW | Per-step L2 | XYZ displacement | Direction | Subwindow agreement | Gripper | Physical XYZ (m) |
|---|---:|---:|---:|---:|---:|---:|---:|
| random | 2.196 | 2.196 | 7.118 | 0.061 | 0.522 | 1.260 | 0.0593 |
| raw_prefix | 1.330 | 1.331 | 5.900 | 0.346 | 0.681 | 0.270 | 0.0489 |
| ema | 1.111 | 1.113 | 4.727 | 0.279 | 0.640 | 0.277 | 0.0508 |
| cross_task | 0.691 | 0.698 | 3.149 | 0.648 | 0.864 | 0.069 | 0.0366 |
| oracle_cross | 0.210 | 0.239 | 0.985 | 0.949 | 0.996 | 0.043 | 0.0127 |
| oracle_same | 0.042 | 0.072 | 0.336 | 0.977 | 0.994 | 0.001 | 0.0034 |

## Horizon 10

| Method | DTW | Per-step L2 | XYZ displacement | Direction | Subwindow agreement | Gripper | Physical XYZ (m) |
|---|---:|---:|---:|---:|---:|---:|---:|
| random | 2.183 | 2.186 | 12.994 | 0.084 | 0.544 | 1.261 | 0.1065 |
| raw_prefix | 1.268 | 1.285 | 10.442 | 0.327 | 0.689 | 0.281 | 0.0849 |
| ema | 1.003 | 1.060 | 8.565 | 0.269 | 0.699 | 0.255 | 0.0903 |
| cross_task | 0.635 | 0.710 | 5.737 | 0.658 | 0.880 | 0.086 | 0.0626 |
| oracle_cross | 0.227 | 0.338 | 2.613 | 0.894 | 0.981 | 0.044 | 0.0315 |
| oracle_same | 0.037 | 0.095 | 0.785 | 0.983 | 0.993 | 0.003 | 0.0076 |

## Horizon 16

| Method | DTW | Per-step L2 | XYZ displacement | Direction | Subwindow agreement | Gripper | Physical XYZ (m) |
|---|---:|---:|---:|---:|---:|---:|---:|
| random | 2.128 | 2.151 | 19.092 | 0.107 | 0.551 | 1.242 | 0.1515 |
| raw_prefix | 1.155 | 1.234 | 14.442 | 0.325 | 0.680 | 0.303 | 0.1153 |
| ema | 0.913 | 1.035 | 12.167 | 0.321 | 0.706 | 0.270 | 0.1253 |
| cross_task | 0.527 | 0.695 | 7.749 | 0.698 | 0.890 | 0.132 | 0.0849 |
| oracle_cross | 0.236 | 0.507 | 4.174 | 0.899 | 0.964 | 0.158 | 0.0513 |
| oracle_same | 0.032 | 0.113 | 0.969 | 0.987 | 0.993 | 0.013 | 0.0097 |

## Horizon 25

| Method | DTW | Per-step L2 | XYZ displacement | Direction | Subwindow agreement | Gripper | Physical XYZ (m) |
|---|---:|---:|---:|---:|---:|---:|---:|
| random | 2.047 | 2.079 | 27.650 | 0.108 | 0.559 | 1.172 | 0.2123 |
| raw_prefix | 1.044 | 1.166 | 19.927 | 0.350 | 0.668 | 0.287 | 0.1607 |
| ema | 0.959 | 1.090 | 18.576 | 0.371 | 0.685 | 0.267 | 0.1708 |
| cross_task | 0.527 | 0.690 | 10.777 | 0.716 | 0.867 | 0.146 | 0.1242 |
| oracle_cross | 0.241 | 0.530 | 5.426 | 0.923 | 0.956 | 0.150 | 0.0669 |
| oracle_same | 0.029 | 0.122 | 1.347 | 0.990 | 0.994 | 0.016 | 0.0131 |

## Horizon 50

| Method | DTW | Per-step L2 | XYZ displacement | Direction | Subwindow agreement | Gripper | Physical XYZ (m) |
|---|---:|---:|---:|---:|---:|---:|---:|
| random | 1.927 | 1.998 | 54.224 | 0.038 | 0.537 | 1.015 | 0.4046 |
| raw_prefix | 1.109 | 1.300 | 45.850 | 0.135 | 0.603 | 0.270 | 0.3631 |
| ema | 1.183 | 1.347 | 49.769 | 0.124 | 0.592 | 0.241 | 0.3754 |
| cross_task | 0.851 | 0.996 | 33.525 | 0.433 | 0.719 | 0.191 | 0.3171 |
| oracle_cross | 0.447 | 0.879 | 22.348 | 0.623 | 0.834 | 0.302 | 0.2309 |
| oracle_same | 0.027 | 0.100 | 1.826 | 0.994 | 0.993 | 0.015 | 0.0180 |

## Decision

Queries: 100 windows per task, two per memory episode, eight diagnostic tasks, shared 50-episode bank, memory-held-out. Macro averages above give every task equal weight.

At 50 steps the oracle cross-task DTW is 0.447, against 0.851 for the cross-task EMA key and 1.109 for the raw prefix. That is 0.53 times the cross-task key. The oracle is closer on every task in the per-task table, not on one or two of them. The same-task oracle, with the query episode removed, is 0.027. Another demonstration of the same task is much closer than the best other-task chunk.

Time-aligned error tells a narrower story. At 50 steps, per-step L2 moves only from 0.996 (cross-task key) to 0.879 (oracle). Gripper absolute error gets worse, 0.191 to 0.302, because DTW can spend alignment on XYZ. Direction cosine rises from 0.43 to 0.62. The published base-VLA per-step error on a different query set is 0.303, so the closest stored cross-task chunk is still farther from the expert, step for step, than that VLA sample was.

Short windows are where the bank clearly contains a compatible motion. At 5 steps, oracle DTW is 0.210 against 0.691 for the cross-task key, per-step L2 is 0.239 against 0.698, and direction cosine is 0.95 against 0.65. Physical XYZ error falls from 3.7 cm to 1.3 cm.

So retrieval is a real bottleneck relative to the current keys, and it is mostly a short-horizon bottleneck. A full 50-step chunk, even the DTW-optimal one, is a weak replacement for the VLA's own action on a per-step error basis. A better key can still help, but only if what it retrieves is applied to a short prefix or as a residual. Minimum-DTW retrieval remains an action-similarity oracle, not a task-success oracle.

The closed-loop screen is in `reports/cross_task_residual/steering_horizon.md`. On the same eight tasks and 30 paired episodes, full-chunk oracle steering is 29.2% against a 33.8% base VLA. Stick-push still jumps from 2/30 to 24/30, and that gain is offset by pick-place-wall, coffee-push, plate-slide, and peg-insert-side. Steering only the first 10 steps, with the replan interval held at 50, raises the oracle to 60.8%. Short retrieved prefixes are the condition that produces positive transfer.

The cross-task key beats the original EMA key on the macro (DTW 0.851 against 1.183 at 50 steps). Hand-insert is the exception in the per-task table: there the original EMA key is closer.

## Per-task DTW at horizon 50

| Task | random | raw_prefix | ema | cross_task | oracle_cross | oracle_same |
|---|---:|---:|---:|---:|---:|---:|
| stick-push-v3 | 1.693 | 0.595 | 0.594 | 0.613 | 0.334 | 0.006 |
| sweep-into-v3 | 1.948 | 1.031 | 1.592 | 1.131 | 0.679 | 0.056 |
| hand-insert-v3 | 1.333 | 1.513 | 0.298 | 0.389 | 0.141 | 0.022 |
| pick-place-wall-v3 | 1.798 | 1.076 | 2.538 | 0.854 | 0.478 | 0.014 |
| coffee-push-v3 | 1.647 | 0.600 | 0.570 | 0.424 | 0.267 | 0.025 |
| assembly-v3 | 1.359 | 0.504 | 0.515 | 0.467 | 0.216 | 0.003 |
| plate-slide-v3 | 2.633 | 0.979 | 1.044 | 0.986 | 0.631 | 0.004 |
| peg-insert-side-v3 | 3.003 | 2.572 | 2.313 | 1.945 | 0.827 | 0.087 |

