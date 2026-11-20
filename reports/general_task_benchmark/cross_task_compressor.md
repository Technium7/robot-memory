# EMA single-task vs EMA cross-task

Both compressors are EMA-centered and trained on all 50 tasks with the same hierarchical batches and temperatures.
The original EMA loss removes other-task pairs. The new EMA loss leaves those pairs in the softmax.
Steering uses each compressor's shared bank of 50 episodes from each of the 35 evaluation tasks, top-1 retrieval, flow weight 1, and `p = clip(r / beta, 0.05, 4)`.
Both banks keep the published episodes and action chunks. Retrieval subtracts that compressor's EMA mean.
Same-task is the fraction of retrieved chunks whose source task is the task being solved.

| Task | Tier | Base | EMA single-task | EMA cross-task | Single-task gain | Cross-task gain | Cross-task − single-task | Single-task same-task | Cross-task same-task |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hand-insert-v3` | medium | 15/100 | 33/100 | 34/100 | +0.180 | +0.190 | +0.010 | 0.971 | 0.774 |
| `plate-slide-v3` | medium | 47/100 | 94/100 | 96/100 | +0.470 | +0.490 | +0.020 | 0.961 | 0.730 |
| `stick-push-v3` | medium | 8/100 | 94/100 | 96/100 | +0.860 | +0.880 | +0.020 | 0.957 | 0.972 |
| `sweep-into-v3` | medium | 39/100 | 64/100 | 69/100 | +0.250 | +0.300 | +0.050 | 0.890 | 0.614 |
| `drawer-open-v3` | medium | 54/100 | 68/100 | 70/100 | +0.140 | +0.160 | +0.020 | 0.939 | 0.786 |
| `bin-picking-v3` | medium | 53/100 | 76/100 | 79/100 | +0.230 | +0.260 | +0.030 | 0.994 | 0.954 |
| `coffee-push-v3` | medium | 56/100 | 80/100 | 83/100 | +0.240 | +0.270 | +0.030 | 0.885 | 0.939 |
| `disassemble-v3` | medium | 61/100 | 88/100 | 92/100 | +0.270 | +0.310 | +0.040 | 0.989 | 0.980 |
| `push-v3` | medium | 58/100 | 61/100 | 40/100 | +0.030 | -0.180 | -0.210 | 0.952 | 0.560 |
| `sweep-v3` | medium | 63/100 | 92/100 | 85/100 | +0.290 | +0.220 | -0.070 | 0.965 | 0.885 |
| `window-open-v3` | medium | 46/100 | 47/100 | 58/100 | +0.010 | +0.120 | +0.110 | 0.728 | 0.827 |
| `assembly-v3` | medium | 34/100 | 62/100 | 57/100 | +0.280 | +0.230 | -0.050 | 0.682 | 0.673 |
| `door-lock-v3` | medium | 60/100 | 84/100 | 80/100 | +0.240 | +0.200 | -0.040 | 0.982 | 0.993 |
| `reach-wall-v3` | medium | 61/100 | 61/100 | 60/100 | +0.000 | -0.010 | -0.010 | 0.862 | 0.977 |
| `push-back-v3` | medium | 49/100 | 57/100 | 45/100 | +0.080 | -0.040 | -0.120 | 0.984 | 0.927 |
| `push-wall-v3` | medium | 78/100 | 83/100 | 86/100 | +0.050 | +0.080 | +0.030 | 0.938 | 0.893 |
| `box-close-v3` | hard | 44/100 | 52/100 | 57/100 | +0.080 | +0.130 | +0.050 | 0.983 | 0.820 |
| `handle-pull-v3` | hard | 9/100 | 34/100 | 39/100 | +0.250 | +0.300 | +0.050 | 0.927 | 0.906 |
| `peg-insert-side-v3` | hard | 37/100 | 35/100 | 32/100 | -0.020 | -0.050 | -0.030 | 0.996 | 0.958 |
| `stick-pull-v3` | hard | 6/100 | 52/100 | 60/100 | +0.460 | +0.540 | +0.080 | 0.973 | 0.926 |
| `basketball-v3` | hard | 11/100 | 26/100 | 22/100 | +0.150 | +0.110 | -0.040 | 1.000 | 0.836 |
| `dial-turn-v3` | hard | 3/100 | 16/100 | 19/100 | +0.130 | +0.160 | +0.030 | 0.998 | 0.971 |
| `faucet-close-v3` | hard | 28/100 | 93/100 | 95/100 | +0.650 | +0.670 | +0.020 | 1.000 | 1.000 |
| `hammer-v3` | hard | 47/100 | 67/100 | 72/100 | +0.200 | +0.250 | +0.050 | 0.952 | 0.787 |
| `shelf-place-v3` | hard | 21/100 | 26/100 | 21/100 | +0.050 | +0.000 | -0.050 | 0.991 | 0.885 |
| `coffee-pull-v3` | hard | 35/100 | 55/100 | 61/100 | +0.200 | +0.260 | +0.060 | 0.760 | 0.780 |
| `peg-unplug-side-v3` | hard | 42/100 | 72/100 | 75/100 | +0.300 | +0.330 | +0.030 | 0.924 | 0.956 |
| `pick-place-wall-v3` | hard | 12/100 | 62/100 | 62/100 | +0.500 | +0.500 | +0.000 | 0.955 | 0.805 |
| `plate-slide-back-v3` | hard | 13/100 | 94/100 | 99/100 | +0.810 | +0.860 | +0.050 | 0.999 | 1.000 |
| `handle-pull-side-v3` | very_hard | 0/100 | 38/100 | 32/100 | +0.380 | +0.320 | -0.060 | 0.959 | 0.948 |
| `pick-out-of-hole-v3` | very_hard | 14/100 | 19/100 | 43/100 | +0.050 | +0.290 | +0.240 | 0.956 | 0.850 |
| `soccer-v3` | very_hard | 2/100 | 29/100 | 20/100 | +0.270 | +0.180 | -0.090 | 0.999 | 0.999 |
| `lever-pull-v3` | very_hard | 4/100 | 8/100 | 9/100 | +0.040 | +0.050 | +0.010 | 0.970 | 0.774 |
| `pick-place-v3` | very_hard | 4/100 | 18/100 | 17/100 | +0.140 | +0.130 | -0.010 | 0.815 | 0.417 |
| `reach-v3` | very_hard | 29/100 | 17/100 | 13/100 | -0.120 | -0.160 | -0.040 | 1.000 | 0.958 |

Macro steered rate: default 0.559, cross-task 0.565.
Macro gain over base: default +0.233, cross-task +0.239.

