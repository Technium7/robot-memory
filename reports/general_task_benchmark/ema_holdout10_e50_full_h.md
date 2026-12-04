# Holdout E50 replan 20: EMA compressor vs raw last-H

Same nested expert-50 memories (seed 0) and the default `intention_k3` steering (cosine top-3, five-step direction, steer 25, weight 1.0, replan 20). `E50 compressor` is the holdout EMA Last-H 64-D bank from the memory-size sweep. `E50 last-H` retrieves with L2-normalized pooled last-H and no compressor.

| Task | Tier | Base A20 | E50 compressor | E50 last-H | Δ vs compressor |
|---|---|---:|---:|---:|---:|
| `dial-turn-v3` | hard | 33/100 | 35/100 | 28/100 | -0.070 |
| `disassemble-v3` | medium | 46/100 | 75/100 | 63/100 | -0.120 |
| `drawer-open-v3` | medium | 85/100 | 84/100 | 86/100 | +0.020 |
| `hammer-v3` | hard | 66/100 | 72/100 | 78/100 | +0.060 |
| `handle-pull-v3` | hard | 7/100 | 51/100 | 65/100 | +0.140 |
| `plate-slide-back-v3` | hard | 92/100 | 100/100 | 100/100 | +0.000 |
| `plate-slide-v3` | medium | 100/100 | 100/100 | 100/100 | +0.000 |
| `push-wall-v3` | medium | 79/100 | 86/100 | 88/100 | +0.020 |
| `reach-v3` | very_hard | 44/100 | 32/100 | 34/100 | +0.020 |
| `sweep-into-v3` | medium | 29/100 | 49/100 | 48/100 | -0.010 |

Macro: Base A20 0.581, E50 compressor 0.684, E50 last-H 0.690, Δ +0.006.

