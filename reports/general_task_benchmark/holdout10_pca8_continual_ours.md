# Holdout PCA-8 closed-loop continual learning

Frozen SmolVLA and frozen 40-task PCA-8 projection. No compressor. Target-task memory only. Steering method `ours` (ours = default intention_k3 velocity mix; t01 = same with gamma=0 at t≤0.1; rts = cosine top-10 + DTW elite + t0=0.6, not a published VLAC reproduction). Replan 20. Starts from nested expert E10 (seed 0) and inserts successful autonomous 50-step replan-span windows. No eviction. Baseline is unsteered replan-20 (Base A20). E50 is that method's nested expert PCA-8 eval (100 online_eval).

| Task | Tier | Base A20 | E10 | E50 | E10+A50 | E10+A100 | Attempts to A50 | Attempts to A100 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `dial-turn-v3` | hard | 33/100 | 7/100 | 27/100 | 32/100 | 39/100 | 142 | 263 |
| `disassemble-v3` | medium | 46/100 | 87/100 | 72/100 | 76/100 | 79/100 | 63 | 121 |
| `drawer-open-v3` | medium | 85/100 | 53/100 | 87/100 | 85/100 | 89/100 | 56 | 112 |
| `hammer-v3` | hard | 66/100 | 54/100 | 75/100 | 67/100 | 73/100 | 72 | 138 |
| `handle-pull-v3` | hard | 7/100 | 10/100 | 59/100 | 53/100 | 48/100 | 100 | 181 |
| `plate-slide-back-v3` | hard | 92/100 | 100/100 | 100/100 | 96/100 | 98/100 | 50 | 100 |
| `plate-slide-v3` | medium | 100/100 | 86/100 | 100/100 | 100/100 | 100/100 | 50 | 100 |
| `push-wall-v3` | medium | 79/100 | 73/100 | 91/100 | 87/100 | 85/100 | 68 | 129 |
| `reach-v3` | very_hard | 44/100 | 25/100 | 27/100 | 31/100 | 35/100 | 187 | 361 |
| `sweep-into-v3` | medium | 29/100 | 54/100 | 52/100 | 43/100 | 49/100 | 99 | 180 |

Macro: Base A20 0.581, E10 0.549, E50 0.690, E10+A50 0.670, E10+A100 0.695.

