# Holdout EMA closed-loop continual learning

Frozen SmolVLA and frozen 40-task EMA Last-H compressor. Target-task memory only. Retrieval is `intention_k3` (cosine top-3, five-step direction, steer 25, weight 1.0, exponent `clip(r / selected_cosine, 0.05, 4)`). Replan 20. Starts from nested expert E10 (seed 0) and inserts successful autonomous 50-step replan-span windows. No eviction. Baseline is unsteered replan-20 (Base A20), not replan-50.

| Task | Tier | Base A20 | E10 | E50 | E100 | E10+A50 | E10+A100 | Attempts to A50 | Attempts to A100 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dial-turn-v3` | hard | 33/100 | 34/100 | 35/100 | 38/100 | 45/100 | 48/100 | 126 | 222 |
| `disassemble-v3` | medium | 46/100 | 76/100 | 75/100 | 83/100 | 81/100 | 83/100 | 63 | 118 |
| `drawer-open-v3` | medium | 85/100 | 81/100 | 84/100 | 81/100 | 82/100 | 88/100 | 58 | 111 |
| `hammer-v3` | hard | 66/100 | 63/100 | 72/100 | 63/100 | 59/100 | 65/100 | 75 | 139 |
| `handle-pull-v3` | hard | 7/100 | 32/100 | 51/100 | 63/100 | 39/100 | 47/100 | 113 | 203 |
| `plate-slide-back-v3` | hard | 92/100 | 100/100 | 100/100 | 100/100 | 100/100 | 100/100 | 51 | 102 |
| `plate-slide-v3` | medium | 100/100 | 99/100 | 100/100 | 100/100 | 99/100 | 99/100 | 51 | 101 |
| `push-wall-v3` | medium | 79/100 | 81/100 | 86/100 | 85/100 | 74/100 | 83/100 | 71 | 136 |
| `reach-v3` | very_hard | 44/100 | 35/100 | 32/100 | 32/100 | 39/100 | 39/100 | 159 | 327 |
| `sweep-into-v3` | medium | 29/100 | 42/100 | 49/100 | 51/100 | 47/100 | 49/100 | 98 | 176 |

Macro: Base A20 0.581, E10 0.643, E50 0.684, E100 0.696, E10+A50 0.665, E10+A100 0.701.

