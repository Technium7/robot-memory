# Holdout E1/E5/E10 replan 20: EMA compressor vs raw last-H

Same nested target-task prefixes (seed 0) as the memory-size sweep. Default `intention_k3` (cosine top-3, five-step direction, steer 25, weight 1.0, replan 20). Last-H is L2-normalized pooled prefix-H with no compressor.

| Task | Tier | Base A20 | E1 compressor | E1 last-H | Δ1 | E5 compressor | E5 last-H | Δ5 | E10 compressor | E10 last-H | Δ10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dial-turn-v3` | hard | 33/100 | 38/100 | 40/100 | +0.020 | 37/100 | 32/100 | -0.050 | 34/100 | 26/100 | -0.080 |
| `disassemble-v3` | medium | 46/100 | 63/100 | 56/100 | -0.070 | 63/100 | 60/100 | -0.030 | 76/100 | 76/100 | +0.000 |
| `drawer-open-v3` | medium | 85/100 | 64/100 | 65/100 | +0.010 | 75/100 | 79/100 | +0.040 | 81/100 | 84/100 | +0.030 |
| `hammer-v3` | hard | 66/100 | 17/100 | 19/100 | +0.020 | 53/100 | 50/100 | -0.030 | 63/100 | 65/100 | +0.020 |
| `handle-pull-v3` | hard | 7/100 | 1/100 | 0/100 | -0.010 | 28/100 | 29/100 | +0.010 | 32/100 | 37/100 | +0.050 |
| `plate-slide-back-v3` | hard | 92/100 | 87/100 | 95/100 | +0.080 | 100/100 | 100/100 | +0.000 | 100/100 | 100/100 | +0.000 |
| `plate-slide-v3` | medium | 100/100 | 92/100 | 92/100 | +0.000 | 100/100 | 100/100 | +0.000 | 99/100 | 100/100 | +0.010 |
| `push-wall-v3` | medium | 79/100 | 38/100 | 36/100 | -0.020 | 65/100 | 70/100 | +0.050 | 81/100 | 73/100 | -0.080 |
| `reach-v3` | very_hard | 44/100 | 20/100 | 20/100 | +0.000 | 34/100 | 27/100 | -0.070 | 35/100 | 34/100 | -0.010 |
| `sweep-into-v3` | medium | 29/100 | 37/100 | 32/100 | -0.050 | 36/100 | 38/100 | +0.020 | 42/100 | 41/100 | -0.010 |

Macro: Base A20 0.581, E1 compressor 0.457, E1 last-H 0.455, Δ1 -0.002, E5 compressor 0.591, E5 last-H 0.585, Δ5 -0.006, E10 compressor 0.643, E10 last-H 0.636, Δ10 -0.007.

