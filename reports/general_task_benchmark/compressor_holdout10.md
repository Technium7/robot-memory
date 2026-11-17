# Compressor task holdout

The published compressor is trained on all 50 tasks. This compressor is trained on the other 40.
The 10 held-out tasks are a seed-42 sample of the 35 evaluation tasks.
Steered rates use the same 100 online episodes, the same 300 memory episodes, and the same calibration rate.
Memory embeddings were recomputed with the holdout compressor.

| Task | Tier | Base | Default steered | Holdout steered | Default gain | Holdout gain | Holdout − default |
|---|---|---:|---:|---:|---:|---:|---:|
| `dial-turn-v3` | hard | 3/100 | 18/100 | 17/100 | +0.150 | +0.140 | -0.010 |
| `disassemble-v3` | medium | 61/100 | 90/100 | 92/100 | +0.290 | +0.310 | +0.020 |
| `drawer-open-v3` | medium | 54/100 | 62/100 | 60/100 | +0.080 | +0.060 | -0.020 |
| `hammer-v3` | hard | 47/100 | 56/100 | 72/100 | +0.090 | +0.250 | +0.160 |
| `handle-pull-v3` | hard | 9/100 | 34/100 | 61/100 | +0.250 | +0.520 | +0.270 |
| `plate-slide-back-v3` | hard | 13/100 | 88/100 | 98/100 | +0.750 | +0.850 | +0.100 |
| `plate-slide-v3` | medium | 47/100 | 58/100 | 83/100 | +0.110 | +0.360 | +0.250 |
| `push-wall-v3` | medium | 78/100 | 82/100 | 86/100 | +0.040 | +0.080 | +0.040 |
| `reach-v3` | very_hard | 29/100 | 20/100 | 18/100 | -0.090 | -0.110 | -0.020 |
| `sweep-into-v3` | medium | 39/100 | 65/100 | 84/100 | +0.260 | +0.450 | +0.190 |

Macro steered rate: default 0.573, holdout 0.671.
Macro gain over base: default +0.193, holdout +0.291.

