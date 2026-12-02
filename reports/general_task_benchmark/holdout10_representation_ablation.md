# Holdout representation ablation

Same nested seed-0 target-task prefixes and `intention_k3` (replan 20, steer 25, weight 1.0). PCA widths are prefixes of one 64-D fit on `compressor_train` of the 40 training tasks. Each random width is a seed-0 Gaussian matrix with variance `1/k`. Last-H and the 64-D compressor numbers are reused from the existing size sweep. Compressors at dim 2 and 4 are new 40-task holdout EMA trainings. Default retrieval key is PCA-8. Memory is nested same-task prefixes, not the shared 35-task bank.
PCA-64 retains 93.2% of training variance (125386 windows, sha `c15870057780`).


| Memory size | Raw Last-H | Random-64 | PCA-64 | Learned compressor |
|---|---:|---:|---:|---:|
| E1 | — | — | — | — |
| E5 | — | — | — | — |
| E10 | — | — | — | — |
| E50 | 0.690 | 0.688 | 0.692 | 0.684 |

## Per-task adaptive exponent

### E1

| Task | Tier | Base A20 | Raw Last-H | Random-64 | PCA-64 | Compressor |
|---|---|---:|---:|---:|---:|---:|
| `dial-turn-v3` | hard | 33/100 | 40/100 | — | 39/100 | 38/100 |
| `disassemble-v3` | medium | 46/100 | 56/100 | — | — | 63/100 |
| `drawer-open-v3` | medium | 85/100 | 65/100 | — | — | 64/100 |
| `hammer-v3` | hard | 66/100 | 19/100 | — | — | 17/100 |
| `handle-pull-v3` | hard | 7/100 | 0/100 | — | — | 1/100 |
| `plate-slide-back-v3` | hard | 92/100 | 95/100 | — | — | 87/100 |
| `plate-slide-v3` | medium | 100/100 | 92/100 | — | — | 92/100 |
| `push-wall-v3` | medium | 79/100 | 36/100 | — | — | 38/100 |
| `reach-v3` | very_hard | 44/100 | 20/100 | — | — | 20/100 |
| `sweep-into-v3` | medium | 29/100 | 32/100 | — | — | 37/100 |

### E5

| Task | Tier | Base A20 | Raw Last-H | Random-64 | PCA-64 | Compressor |
|---|---|---:|---:|---:|---:|---:|
| `dial-turn-v3` | hard | 33/100 | 32/100 | — | 29/100 | 37/100 |
| `disassemble-v3` | medium | 46/100 | 60/100 | — | — | 63/100 |
| `drawer-open-v3` | medium | 85/100 | 79/100 | — | — | 75/100 |
| `hammer-v3` | hard | 66/100 | 50/100 | — | — | 53/100 |
| `handle-pull-v3` | hard | 7/100 | 29/100 | — | — | 28/100 |
| `plate-slide-back-v3` | hard | 92/100 | 100/100 | — | — | 100/100 |
| `plate-slide-v3` | medium | 100/100 | 100/100 | — | — | 100/100 |
| `push-wall-v3` | medium | 79/100 | 70/100 | — | — | 65/100 |
| `reach-v3` | very_hard | 44/100 | 27/100 | — | — | 34/100 |
| `sweep-into-v3` | medium | 29/100 | 38/100 | — | — | 36/100 |

### E10

| Task | Tier | Base A20 | Raw Last-H | Random-64 | PCA-64 | Compressor |
|---|---|---:|---:|---:|---:|---:|
| `dial-turn-v3` | hard | 33/100 | 26/100 | — | 22/73 | 34/100 |
| `disassemble-v3` | medium | 46/100 | 76/100 | — | — | 76/100 |
| `drawer-open-v3` | medium | 85/100 | 84/100 | — | — | 81/100 |
| `hammer-v3` | hard | 66/100 | 65/100 | — | — | 63/100 |
| `handle-pull-v3` | hard | 7/100 | 37/100 | — | — | 32/100 |
| `plate-slide-back-v3` | hard | 92/100 | 100/100 | — | — | 100/100 |
| `plate-slide-v3` | medium | 100/100 | 100/100 | — | — | 99/100 |
| `push-wall-v3` | medium | 79/100 | 73/100 | — | — | 81/100 |
| `reach-v3` | very_hard | 44/100 | 34/100 | — | — | 35/100 |
| `sweep-into-v3` | medium | 29/100 | 41/100 | — | — | 42/100 |

### E50

| Task | Tier | Base A20 | Raw Last-H | Random-64 | PCA-64 | Compressor |
|---|---|---:|---:|---:|---:|---:|
| `dial-turn-v3` | hard | 33/100 | 28/100 | 28/100 | 28/100 | 35/100 |
| `disassemble-v3` | medium | 46/100 | 63/100 | 67/100 | 71/100 | 75/100 |
| `drawer-open-v3` | medium | 85/100 | 86/100 | 84/100 | 84/100 | 84/100 |
| `hammer-v3` | hard | 66/100 | 78/100 | 80/100 | 79/100 | 72/100 |
| `handle-pull-v3` | hard | 7/100 | 65/100 | 56/100 | 66/100 | 51/100 |
| `plate-slide-back-v3` | hard | 92/100 | 100/100 | 100/100 | 100/100 | 100/100 |
| `plate-slide-v3` | medium | 100/100 | 100/100 | 100/100 | 100/100 | 100/100 |
| `push-wall-v3` | medium | 79/100 | 88/100 | 88/100 | 85/100 | 86/100 |
| `reach-v3` | very_hard | 44/100 | 34/100 | 36/100 | 29/100 | 32/100 |
| `sweep-into-v3` | medium | 29/100 | 48/100 | 49/100 | 50/100 | 49/100 |

## E50 embedding width

| Dim | Random | PCA | Learned compressor | Raw Last-H |
|---|---:|---:|---:|---:|
| 2 | 0.425 | 0.524 | 0.519 | 0.690 |
| 4 | 0.627 | 0.636 | 0.582 | 0.690 |
| 8 | 0.689 | 0.690 | — | 0.690 |
| 16 | 0.681 | 0.699 | — | 0.690 |
| 32 | 0.705 | 0.686 | — | 0.690 |
| 64 | 0.688 | 0.692 | 0.684 | 0.690 |

