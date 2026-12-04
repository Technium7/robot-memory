# PCA-8 nested E100 on representation-held-out tasks

Frozen SmolVLA. Existing 40-task Last-H PCA-8 (125,386 windows), not refit. Nested same-task prefixes E10 ⊂ E50 ⊂ E100, seed 0. Intention top-3, replan 20, steer 25, no online insertion. E50 numbers are the published representation-ablation PCA-8 n50 eval and are not re-run. Continual E10+A50 / E10+A100 are from `holdout10_pca8_continual_ours.md`.

| Task | Tier | Base A20 | E50 | E100 |
|---|---|---:|---:|---:|
| `dial-turn-v3` | hard | 33/100 | 27/100 | 20/100 |
| `disassemble-v3` | medium | 46/100 | 72/100 | 76/100 |
| `drawer-open-v3` | medium | 85/100 | 87/100 | 95/100 |
| `hammer-v3` | hard | 66/100 | 75/100 | 69/100 |
| `handle-pull-v3` | hard | 7/100 | 59/100 | 61/100 |
| `plate-slide-back-v3` | hard | 92/100 | 100/100 | 100/100 |
| `plate-slide-v3` | medium | 100/100 | 100/100 | 100/100 |
| `push-wall-v3` | medium | 79/100 | 91/100 | 87/100 |
| `reach-v3` | very_hard | 44/100 | 27/100 | 35/100 |
| `sweep-into-v3` | medium | 29/100 | 52/100 | 59/100 |

Macro: Base A20 0.581, E50 0.690, E100 0.702.
Continual macros on the same ten tasks: E10 0.549, E10+A50 0.670 (60 stored episodes), E10+A100 0.695 (110 stored). E100 stores 100 expert demos and is not the same size as E10+A100.

