# PCA-8 E50 method compare (35 evaluation tasks)

Frozen SmolVLA. Default retrieval encoder is `pca8` from the existing 40-task Last-H PCA-8 fit (125,386 windows). No PCA or compressor retraining. Nested same-task E50 (seed 0), replan 20, steer 25, weight 1.0, cosine-adaptive exponent.

- **default**: intention top-3. Reused from `pca8_e50_remaining.md` / holdout PCA-8 n50. Not re-run.
- **top-1**: cosine top-1 instead of top-3 intention. No published PCA-8 nested-E50 top-1 on holdout-10, so this arm runs all 35.
- **t≤0.1 off**: intention top-3 with gamma=0 at t≤0.1. Holdout-10 reused from `holdout10_intention_t01.md`. Remaining-25 is new.

| Task | Split | Tier | Base A20 | Default k3 | Top-1 | Δ top-1 | t≤0.1 off | Δ t01 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `hand-insert-v3` | remaining | medium | 27/100 | 48/100 | 47/100 | -1 | 41/100 | -7 |
| `plate-slide-v3` | holdout-reuse | medium | 100/100 | 100/100 | 100/100 | +0 | 100/100 | +0 |
| `stick-push-v3` | remaining | medium | 26/100 | 37/100 | 30/100 | -7 | 18/100 | -19 |
| `sweep-into-v3` | holdout-reuse | medium | 29/100 | 52/100 | 53/100 | +1 | 49/100 | -3 |
| `drawer-open-v3` | holdout-reuse | medium | 85/100 | 87/100 | 92/100 | +5 | 93/100 | +6 |
| `bin-picking-v3` | remaining | medium | 63/100 | 75/100 | 72/100 | -3 | 73/100 | -2 |
| `coffee-push-v3` | remaining | medium | 67/100 | 82/100 | 75/100 | -7 | 81/100 | -1 |
| `disassemble-v3` | holdout-reuse | medium | 46/100 | 72/100 | 75/100 | +3 | 69/100 | -3 |
| `push-v3` | remaining | medium | 72/100 | 65/100 | 62/100 | -3 | 66/100 | +1 |
| `sweep-v3` | remaining | medium | 73/100 | 87/100 | 79/100 | -8 | 84/100 | -3 |
| `window-open-v3` | remaining | medium | 83/100 | 81/100 | 82/100 | +1 | 79/100 | -2 |
| `assembly-v3` | remaining | medium | 44/100 | 72/100 | 76/100 | +4 | 63/100 | -9 |
| `door-lock-v3` | remaining | medium | 57/100 | 55/100 | 57/100 | +2 | 49/100 | -6 |
| `reach-wall-v3` | remaining | medium | 82/100 | 75/100 | 79/100 | +4 | 77/100 | +2 |
| `push-back-v3` | remaining | medium | 26/100 | 44/100 | 38/100 | -6 | 46/100 | +2 |
| `push-wall-v3` | holdout-reuse | medium | 79/100 | 91/100 | 70/100 | -21 | 88/100 | -3 |
| `box-close-v3` | remaining | hard | 51/100 | 47/100 | 55/100 | +8 | 45/100 | -2 |
| `handle-pull-v3` | holdout-reuse | hard | 7/100 | 59/100 | 63/100 | +4 | 49/100 | -10 |
| `peg-insert-side-v3` | remaining | hard | 48/100 | 27/100 | 25/100 | -2 | 30/100 | +3 |
| `stick-pull-v3` | remaining | hard | 18/100 | 46/100 | 53/100 | +7 | 28/100 | -18 |
| `basketball-v3` | remaining | hard | 21/100 | 31/100 | 22/100 | -9 | 30/100 | -1 |
| `dial-turn-v3` | holdout-reuse | hard | 33/100 | 27/100 | 20/100 | -7 | 27/100 | +0 |
| `faucet-close-v3` | remaining | hard | 90/100 | 100/100 | 99/100 | -1 | 100/100 | +0 |
| `hammer-v3` | holdout-reuse | hard | 66/100 | 75/100 | 71/100 | -4 | 65/100 | -10 |
| `shelf-place-v3` | remaining | hard | 29/100 | 20/100 | 16/100 | -4 | 19/100 | -1 |
| `coffee-pull-v3` | remaining | hard | 30/100 | 35/100 | 38/100 | +3 | 36/100 | +1 |
| `peg-unplug-side-v3` | remaining | hard | 64/100 | 81/100 | 81/100 | +0 | 76/100 | -5 |
| `pick-place-wall-v3` | remaining | hard | 22/100 | 50/100 | 38/100 | -12 | 37/100 | -13 |
| `plate-slide-back-v3` | holdout-reuse | hard | 92/100 | 100/100 | 100/100 | +0 | 99/100 | -1 |
| `handle-pull-side-v3` | remaining | very_hard | 4/100 | 21/100 | 33/100 | +12 | 12/100 | -9 |
| `pick-out-of-hole-v3` | remaining | very_hard | 4/100 | 81/100 | 68/100 | -13 | 49/100 | -32 |
| `soccer-v3` | remaining | very_hard | 3/100 | 18/100 | 26/100 | +8 | 13/100 | -5 |
| `lever-pull-v3` | remaining | very_hard | 10/100 | 3/100 | 9/100 | +6 | 15/100 | +12 |
| `pick-place-v3` | remaining | very_hard | 24/100 | 35/100 | 35/100 | +0 | 43/100 | +8 |
| `reach-v3` | holdout-reuse | very_hard | 44/100 | 27/100 | 28/100 | +1 | 39/100 | +12 |

Macro over the remaining 25 evaluation tasks: Base A20 0.415, Default k3 0.526, Top-1 0.518, t≤0.1 off 0.484.
Macro over the holdout-10 (reused where published): Base A20 0.581, Default k3 0.690, Top-1 0.672, t≤0.1 off 0.678.
Macro over the all 35 evaluation tasks: Base A20 0.463, Default k3 0.573, Top-1 0.562, t≤0.1 off 0.539.

Gaps are successes versus default (variant − default) on 100 online_eval episodes.

