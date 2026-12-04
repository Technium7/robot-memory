# Cross-task EMA top-3 intention reranking

One new arm on the published 35-task, 100-episode roster. The unsteered replan-20 baseline and the original Last-H top-1 run are reused from `results/general_task_benchmark/sync20_mask25/`.

Retrieval is the cross-task EMA compressor on the same 50 episodes per task, including the target task. The cosine top 3 are reranked by five-step direction agreement. One chunk is executed. The exponent is `clip(r / beta, 0.05, 4)`, with beta the selected chunk's cosine. Steering covers 25 steps and the policy replans every 20.

| Task | Tier | Base | Original top-1 | EMA intention | Vs base | Vs top-1 |
|---|---|---:|---:|---:|---:|---:|
| `hand-insert-v3` | medium | 27/100 | 41/100 | 45/100 | +18 | +4 |
| `plate-slide-v3` | medium | 100/100 | 100/100 | 100/100 | +0 | +0 |
| `stick-push-v3` | medium | 26/100 | 32/100 | 35/100 | +9 | +3 |
| `sweep-into-v3` | medium | 29/100 | 53/100 | 45/100 | +16 | -8 |
| `drawer-open-v3` | medium | 85/100 | 87/100 | 81/100 | -4 | -6 |
| `bin-picking-v3` | medium | 63/100 | 82/100 | 81/100 | +18 | -1 |
| `coffee-push-v3` | medium | 67/100 | 91/100 | 88/100 | +21 | -3 |
| `disassemble-v3` | medium | 46/100 | 78/100 | 84/100 | +38 | +6 |
| `push-v3` | medium | 72/100 | 74/100 | 68/100 | -4 | -6 |
| `sweep-v3` | medium | 73/100 | 77/100 | 90/100 | +17 | +13 |
| `window-open-v3` | medium | 83/100 | 86/100 | 81/100 | -2 | -5 |
| `assembly-v3` | medium | 44/100 | 87/100 | 83/100 | +39 | -4 |
| `door-lock-v3` | medium | 57/100 | 63/100 | 56/100 | -1 | -7 |
| `reach-wall-v3` | medium | 82/100 | 74/100 | 75/100 | -7 | +1 |
| `push-back-v3` | medium | 26/100 | 56/100 | 56/100 | +30 | +0 |
| `push-wall-v3` | medium | 79/100 | 83/100 | 87/100 | +8 | +4 |
| `box-close-v3` | hard | 51/100 | 62/100 | 59/100 | +8 | -3 |
| `handle-pull-v3` | hard | 7/100 | 62/100 | 56/100 | +49 | -6 |
| `peg-insert-side-v3` | hard | 48/100 | 38/100 | 30/100 | -18 | -8 |
| `stick-pull-v3` | hard | 18/100 | 55/100 | 42/100 | +24 | -13 |
| `basketball-v3` | hard | 21/100 | 28/100 | 27/100 | +6 | -1 |
| `dial-turn-v3` | hard | 33/100 | 17/100 | 29/100 | -4 | +12 |
| `faucet-close-v3` | hard | 90/100 | 100/100 | 100/100 | +10 | +0 |
| `hammer-v3` | hard | 66/100 | 73/100 | 77/100 | +11 | +4 |
| `shelf-place-v3` | hard | 29/100 | 18/100 | 25/100 | -4 | +7 |
| `coffee-pull-v3` | hard | 30/100 | 46/100 | 34/100 | +4 | -12 |
| `peg-unplug-side-v3` | hard | 64/100 | 70/100 | 80/100 | +16 | +10 |
| `pick-place-wall-v3` | hard | 22/100 | 58/100 | 53/100 | +31 | -5 |
| `plate-slide-back-v3` | hard | 92/100 | 100/100 | 100/100 | +8 | +0 |
| `handle-pull-side-v3` | very_hard | 4/100 | 38/100 | 22/100 | +18 | -16 |
| `pick-out-of-hole-v3` | very_hard | 4/100 | 99/100 | 90/100 | +86 | -9 |
| `soccer-v3` | very_hard | 3/100 | 33/100 | 25/100 | +22 | -8 |
| `lever-pull-v3` | very_hard | 10/100 | 9/100 | 10/100 | +0 | +1 |
| `pick-place-v3` | very_hard | 24/100 | 46/100 | 38/100 | +14 | -8 |
| `reach-v3` | very_hard | 44/100 | 27/100 | 24/100 | -20 | -3 |

## Tiers

| Tier | Episodes | Success | Rescued vs base | Lost vs base | Rescued vs top-1 | Lost vs top-1 |
|---|---:|---:|---:|---:|---:|---:|
| medium | 1600 | 72.2% | 308 | 112 | 144 | 153 |
| hard | 1300 | 54.8% | 289 | 148 | 160 | 175 |
| very_hard | 600 | 34.8% | 170 | 50 | 54 | 97 |
| all | 3500 | 59.3% | 767 | 310 | 358 | 425 |

## Retrieval and motion

Episodes recorded: 3500.

- Mean selected cosine: 0.977
- Mean five-step direction agreement: 0.763
- Direction-valid rate: 1.000
- Mean selected cosine rank: 1.900
- Target-task retrieval fraction: 0.868
- Mean retrieval time: 0.001 s
- Mean planning time: 0.117 s
- XYZ command RMS step: 1.2159
- XYZ command RMS second difference: 1.7267
- Gripper RMS step: 0.0909

The published unsteered replan-20 rate on these 3,500 episodes is 46.3%, and the original top-1 shared-bank rate is 61.2%. A tier rate above is only over episodes this run has finished.

