# Holdout PCA-8 closed-loop continual learning

Frozen SmolVLA and frozen 40-task PCA-8 projection. No compressor. Target-task memory only. Retrieval is `intention_k3` (cosine top-3, five-step direction, steer 25, weight 1.0, exponent `clip(r / selected_cosine, 0.05, 4)`). Replan 20. Starts from nested expert E10 (seed 0) and inserts successful autonomous 50-step replan-span windows. No eviction. Baseline is unsteered replan-20 (Base A20). E50 is the existing nested expert PCA-8 size-sweep arm.

| Task | Tier | Base A20 | E10 | E50 | E10+A50 | E10+A100 | Attempts to A50 | Attempts to A100 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `dial-turn-v3` | hard | 33/100 | — | 27/100 | — | — | — | — |
| `disassemble-v3` | medium | 46/100 | — | 72/100 | — | — | — | — |
| `drawer-open-v3` | medium | 85/100 | — | 87/100 | — | — | — | — |
| `hammer-v3` | hard | 66/100 | — | 75/100 | — | — | — | — |
| `handle-pull-v3` | hard | 7/100 | — | 59/100 | — | — | — | — |
| `plate-slide-back-v3` | hard | 92/100 | — | 100/100 | — | — | — | — |
| `plate-slide-v3` | medium | 100/100 | — | 100/100 | — | — | — | — |
| `push-wall-v3` | medium | 79/100 | — | 91/100 | — | — | — | — |
| `reach-v3` | very_hard | 44/100 | — | 27/100 | — | — | — | — |
| `sweep-into-v3` | medium | 29/100 | — | 52/100 | — | — | — | — |

Macro: Base A20 0.581, E50 0.690.

