# EMA compressor task holdout

Same 10 seed-42 holdout tasks as published `compressor_holdout10`. The compressor is the
project's default EMA-centered Last-H, trained on the other 40 of 50 Meta-World tasks.
Held-out tasks are absent from `compressor_train` and `compressor_val`. Memory episode ids,
trajectories, and sampling density stay the published m300 banks; only embeddings change.
Retrieval subtracts the checkpoint EMA mean. Replan 50, last_h masked-mean prefix, 64-D L2,
per-task m300 same-task bank, top-1 cosine, original `pow:p_calibration`, frozen SmolVLA,
100 `online_eval` episodes. `--path-invariant-scale` was not passed.

Macro success: base 0.380, 50-task Last-H 0.573,
uncentered holdout 0.671, EMA holdout 0.684.
Published holdout10 reference: 38.0% base, 57.3% 50-task Last-H, 67.1% uncentered holdout.

| Task | Tier | Base | 50-task Last-H | Uncentered holdout | EMA holdout | EMA − Last-H | EMA − uncentered |
|---|---|---:|---:|---:|---:|---:|---:|
| `dial-turn-v3` | hard | 3/100 | 18/100 | 17/100 | 19/100 | +0.010 | +0.020 |
| `disassemble-v3` | medium | 61/100 | 90/100 | 92/100 | 91/100 | +0.010 | -0.010 |
| `drawer-open-v3` | medium | 54/100 | 62/100 | 60/100 | 66/100 | +0.040 | +0.060 |
| `hammer-v3` | hard | 47/100 | 56/100 | 72/100 | 70/100 | +0.140 | -0.020 |
| `handle-pull-v3` | hard | 9/100 | 34/100 | 61/100 | 62/100 | +0.280 | +0.010 |
| `plate-slide-back-v3` | hard | 13/100 | 88/100 | 98/100 | 97/100 | +0.090 | -0.010 |
| `plate-slide-v3` | medium | 47/100 | 58/100 | 83/100 | 84/100 | +0.260 | +0.010 |
| `push-wall-v3` | medium | 78/100 | 82/100 | 86/100 | 89/100 | +0.070 | +0.030 |
| `reach-v3` | very_hard | 29/100 | 20/100 | 18/100 | 21/100 | +0.010 | +0.030 |
| `sweep-into-v3` | medium | 39/100 | 65/100 | 84/100 | 85/100 | +0.200 | +0.010 |

Macro gain over base: Last-H +0.193, uncentered holdout +0.291, EMA holdout +0.304.

EMA holdout matches the uncentered 40-task holdout rather than adding a second jump: 0.684 vs 0.671 (+0.013). The holdout gain is still clearly above 50-task Last-H 0.573 and base 0.380, in the same direction as published +0.291 vs +0.193.

Checkpoint `general_last_h_ema.pt`: 40-task EMA Last-H, best epoch 28, validation DTW 0.110889, SHA256 `f6cb93f628b958c566ad63ec6d1da4bf54e93052bd7c6cc4b6cf178a770913b9`, `tau_a` 1.077 reused from the uncentered 40-task holdout so held-out tasks do not leak into temperature.

Follow-up one-memory vs all-other (replan 20): `reports/general_task_benchmark/ema_holdout10_one_memory.md`. Macros: top-1 all other 0.211, top-1 one-memory 0.400, K3 all other 0.258, K3 one-memory 0.431.

Nested same-task sizes with K3: `reports/general_task_benchmark/ema_holdout10_memory_sizes.md`. Macros: n=1 0.457, n=5 0.591, n=10 0.643, n=50 0.684, n=100 0.696.

