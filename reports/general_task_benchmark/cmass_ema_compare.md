# EMA cMass vs the published EMA compressor

All three compressors are EMA-centered and trained on the same 50 task manifests, 200 `compressor_train` episodes per task, and the same hierarchical 4-by-16 same-task batches.
The published arm uses plain action DTW. The cMass arms use the angle-arc-length distance, one with scale normalization and one without.
Steering uses each compressor's re-embedding of the published shared bank: 50 episodes from each of the 35 evaluation tasks, top-1 retrieval, flow weight 1, and `p = clip(r / beta, 0.05, 4)`.
Episode ids and action chunks stay those of the published EMA bank. Retrieval subtracts that compressor's EMA mean.
Selected epochs: keep-scale 80, scale-invariant 5. The scale-invariant run's best epoch is 5, so its validation distance never left the start of training.
Same-task is the fraction of retrieved chunks whose source task is the task being solved.

| Task | Tier | Base | Default EMA | Keep-scale | Scale-invariant | Keep-scale − default | Scale-invariant − default | Keep-scale same-task | Scale-invariant same-task |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hand-insert-v3` | medium | 15/100 | 33/100 | 32/100 | 32/100 | -0.010 | -0.010 | 0.994 | 0.638 |
| `plate-slide-v3` | medium | 47/100 | 94/100 | 95/100 | 93/100 | +0.010 | -0.010 | 1.000 | 0.699 |
| `stick-push-v3` | medium | 8/100 | 94/100 | 98/100 | 98/100 | +0.040 | +0.040 | 0.990 | 0.986 |
| `sweep-into-v3` | medium | 39/100 | 64/100 | 66/100 | 69/100 | +0.020 | +0.050 | 0.921 | 0.643 |
| `drawer-open-v3` | medium | 54/100 | 68/100 | 66/100 | 71/100 | -0.020 | +0.030 | 0.922 | 0.946 |
| `bin-picking-v3` | medium | 53/100 | 76/100 | 73/100 | 60/100 | -0.030 | -0.160 | 0.999 | 0.839 |
| `coffee-push-v3` | medium | 56/100 | 80/100 | 80/100 | 75/100 | +0.000 | -0.050 | 0.938 | 0.768 |
| `disassemble-v3` | medium | 61/100 | 88/100 | 88/100 | 86/100 | +0.000 | -0.020 | 0.999 | 0.964 |
| `push-v3` | medium | 58/100 | 61/100 | 48/100 | 52/100 | -0.130 | -0.090 | 0.913 | 0.563 |
| `sweep-v3` | medium | 63/100 | 92/100 | 90/100 | 72/100 | -0.020 | -0.200 | 0.983 | 0.767 |
| `window-open-v3` | medium | 46/100 | 47/100 | 50/100 | 43/100 | +0.030 | -0.040 | 0.894 | 0.599 |
| `assembly-v3` | medium | 34/100 | 62/100 | 55/100 | 53/100 | -0.070 | -0.090 | 0.703 | 0.713 |
| `door-lock-v3` | medium | 60/100 | 84/100 | 81/100 | 74/100 | -0.030 | -0.100 | 1.000 | 0.992 |
| `reach-wall-v3` | medium | 61/100 | 61/100 | 63/100 | 53/100 | +0.020 | -0.080 | 0.910 | 0.837 |
| `push-back-v3` | medium | 49/100 | 57/100 | 57/100 | 44/100 | +0.000 | -0.130 | 0.965 | 0.798 |
| `push-wall-v3` | medium | 78/100 | 83/100 | 78/100 | 84/100 | -0.050 | +0.010 | 0.978 | 0.852 |
| `box-close-v3` | hard | 44/100 | 52/100 | 46/100 | 45/100 | -0.060 | -0.070 | 0.970 | 0.858 |
| `handle-pull-v3` | hard | 9/100 | 34/100 | 39/100 | 42/100 | +0.050 | +0.080 | 0.937 | 0.864 |
| `peg-insert-side-v3` | hard | 37/100 | 35/100 | 29/100 | 25/100 | -0.060 | -0.100 | 1.000 | 0.671 |
| `stick-pull-v3` | hard | 6/100 | 52/100 | 61/100 | 53/100 | +0.090 | +0.010 | 0.974 | 0.797 |
| `basketball-v3` | hard | 11/100 | 26/100 | 24/100 | 16/100 | -0.020 | -0.100 | 0.980 | 0.929 |
| `dial-turn-v3` | hard | 3/100 | 16/100 | 23/100 | 19/100 | +0.070 | +0.030 | 0.997 | 0.868 |
| `faucet-close-v3` | hard | 28/100 | 93/100 | 94/100 | 86/100 | +0.010 | -0.070 | 1.000 | 0.997 |
| `hammer-v3` | hard | 47/100 | 67/100 | 71/100 | 71/100 | +0.040 | +0.040 | 0.998 | 0.821 |
| `shelf-place-v3` | hard | 21/100 | 26/100 | 15/100 | 16/100 | -0.110 | -0.100 | 0.909 | 0.618 |
| `coffee-pull-v3` | hard | 35/100 | 55/100 | 49/100 | 49/100 | -0.060 | -0.060 | 0.814 | 0.808 |
| `peg-unplug-side-v3` | hard | 42/100 | 72/100 | 73/100 | 60/100 | +0.010 | -0.120 | 0.961 | 0.829 |
| `pick-place-wall-v3` | hard | 12/100 | 62/100 | 46/100 | 41/100 | -0.160 | -0.210 | 0.931 | 0.816 |
| `plate-slide-back-v3` | hard | 13/100 | 94/100 | 95/100 | 100/100 | +0.010 | +0.060 | 0.999 | 1.000 |
| `handle-pull-side-v3` | very_hard | 0/100 | 38/100 | 35/100 | 35/100 | -0.030 | -0.030 | 0.964 | 0.867 |
| `pick-out-of-hole-v3` | very_hard | 14/100 | 19/100 | 51/100 | 52/100 | +0.320 | +0.330 | 0.898 | 0.743 |
| `soccer-v3` | very_hard | 2/100 | 29/100 | 20/100 | 19/100 | -0.090 | -0.100 | 0.995 | 0.983 |
| `lever-pull-v3` | very_hard | 4/100 | 8/100 | 8/100 | 8/100 | +0.000 | +0.000 | 0.994 | 0.670 |
| `pick-place-v3` | very_hard | 4/100 | 18/100 | 16/100 | 11/100 | -0.020 | -0.070 | 0.483 | 0.392 |
| `reach-v3` | very_hard | 29/100 | 17/100 | 22/100 | 13/100 | +0.050 | -0.040 | 0.999 | 0.688 |

Macro steered rate: default 0.559, keep-scale 0.553, scale-invariant 0.520.
Macro gain over base: default +0.233, keep-scale +0.227, scale-invariant +0.193.

