# Holdout EMA one-memory vs all-other-memory

Same 10 seed-42 holdout tasks. Compressor is the 40-task EMA Last-H from `ema_compressor_holdout10`.
Shared bank: published 50 episodes × 35 evaluation tasks, re-embedded, EMA-centered.
All other memory is condition C (target task dropped). One-memory is condition T, size 1, seed 0.
Replan 20. Top-1 arms are full-chunk weight-1 cosine-scaled exponents. K3 uses five-step direction reranking, steer 25.

| Task | Tier | Top-1 all other | Top-1 one-memory | K3 all other | K3 one-memory | T − C | K3T − T |
|---|---|---:|---:|---:|---:|---:|---:|
| `dial-turn-v3` | hard | 4/100 | 23/100 | 1/100 | 26/100 | +0.19 | +0.03 |
| `disassemble-v3` | medium | 16/100 | 74/100 | 21/100 | 74/100 | +0.58 | +0.00 |
| `drawer-open-v3` | medium | 0/100 | 57/100 | 21/100 | 58/100 | +0.57 | +0.01 |
| `hammer-v3` | hard | 10/100 | 23/100 | 17/100 | 4/100 | +0.13 | -0.19 |
| `handle-pull-v3` | hard | 0/100 | 25/100 | 2/100 | 75/100 | +0.25 | +0.50 |
| `plate-slide-back-v3` | hard | 0/100 | 26/100 | 0/100 | 22/100 | +0.26 | -0.04 |
| `plate-slide-v3` | medium | 94/100 | 74/100 | 97/100 | 75/100 | -0.20 | +0.01 |
| `push-wall-v3` | medium | 21/100 | 42/100 | 28/100 | 55/100 | +0.21 | +0.13 |
| `reach-v3` | very_hard | 11/100 | 17/100 | 13/100 | 18/100 | +0.06 | +0.01 |
| `sweep-into-v3` | medium | 55/100 | 39/100 | 58/100 | 24/100 | -0.16 | -0.15 |

Macro top-1 all other (C): 0.211. Top-1 one-memory (T): 0.400. K3 all other (C): 0.258. K3 one-memory (T): 0.431.
One target-task memory beats all-other top-1 by +0.189. K3 one-memory vs top-1 one-memory: +0.031.
Best one-memory method: `k3_target_one` at 0.431.

Follow-up nested same-task sizes with that method: `reports/general_task_benchmark/ema_holdout10_memory_sizes.md`.

