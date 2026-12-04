# Expert versus autonomous memory

Autonomous memories are the first five normalized commands of each unsteered VLA replan that ended before termination. Expert memories are the published target-only bank. Both are retrieved with the frozen SmolVLA and the frozen cross-task EMA compressor, K3 (cosine top-3, then five-step direction agreement), prefix 5, memory weight 0.5, and replan 20. Evaluation is `online_eval[0:30]` for every arm. Subset seeds 0, 1, and 2 are drawn independently inside each source. Closed-loop acquisition has not started.

Gains are percentage points. Δ_expert is expert minus the unsteered VLA, Δ_auto is autonomous minus the unsteered VLA, and G is autonomous minus expert. A task macro is the unweighted mean of per-task rates. Each task rate is the mean across its available subset seeds. Easy tasks are not in these averages.

## Unavailable memory sizes

| Task | Tier | Autonomous episodes | Expert episodes | Unavailable |
|---|---|---:|---:|---|
| `hand-insert-v3` | medium | 0 | 50 | N=1: the audited unsteered dataset has no episodes for this diagnostic task; collection is separate and those episodes are not inserted into this comparison, N=5: the audited unsteered dataset has no episodes for this diagnostic task; collection is separate and those episodes are not inserted into this comparison |
| `plate-slide-v3` | medium | 0 | 50 | N=1: the audited unsteered dataset has no episodes for this diagnostic task; collection is separate and those episodes are not inserted into this comparison, N=5: the audited unsteered dataset has no episodes for this diagnostic task; collection is separate and those episodes are not inserted into this comparison |
| `stick-push-v3` | medium | 0 | 50 | N=1: the audited unsteered dataset has no episodes for this diagnostic task; collection is separate and those episodes are not inserted into this comparison, N=5: the audited unsteered dataset has no episodes for this diagnostic task; collection is separate and those episodes are not inserted into this comparison |
| `sweep-into-v3` | medium | 0 | 50 | N=1: the audited unsteered dataset has no episodes for this diagnostic task; collection is separate and those episodes are not inserted into this comparison, N=5: the audited unsteered dataset has no episodes for this diagnostic task; collection is separate and those episodes are not inserted into this comparison |
| `coffee-push-v3` | medium | 0 | 50 | N=1: the audited unsteered dataset has no episodes for this diagnostic task; collection is separate and those episodes are not inserted into this comparison, N=5: the audited unsteered dataset has no episodes for this diagnostic task; collection is separate and those episodes are not inserted into this comparison |
| `assembly-v3` | medium | 0 | 50 | N=1: the audited unsteered dataset has no episodes for this diagnostic task; collection is separate and those episodes are not inserted into this comparison, N=5: the audited unsteered dataset has no episodes for this diagnostic task; collection is separate and those episodes are not inserted into this comparison |
| `peg-insert-side-v3` | hard | 0 | 50 | N=1: the audited unsteered dataset has no episodes for this diagnostic task; collection is separate and those episodes are not inserted into this comparison, N=5: the audited unsteered dataset has no episodes for this diagnostic task; collection is separate and those episodes are not inserted into this comparison |
| `pick-place-wall-v3` | hard | 0 | 50 | N=1: the audited unsteered dataset has no episodes for this diagnostic task; collection is separate and those episodes are not inserted into this comparison, N=5: the audited unsteered dataset has no episodes for this diagnostic task; collection is separate and those episodes are not inserted into this comparison |
| `handle-pull-side-v3` | very_hard | 0 | 50 | N=1: autonomous pool has 0 successful episodes, N=5: autonomous pool has 0 successful episodes |
| `pick-out-of-hole-v3` | very_hard | 0 | 50 | N=1: autonomous pool has 0 successful episodes, N=5: autonomous pool has 0 successful episodes |
| `button-press-topdown-v3` | easy | 20 | 0 | N=1: expert bank has no easy-task episodes, N=5: expert bank has no easy-task episodes |
| `button-press-topdown-wall-v3` | easy | 20 | 0 | N=1: expert bank has no easy-task episodes, N=5: expert bank has no easy-task episodes |
| `button-press-v3` | easy | 20 | 0 | N=1: expert bank has no easy-task episodes, N=5: expert bank has no easy-task episodes |
| `button-press-wall-v3` | easy | 20 | 0 | N=1: expert bank has no easy-task episodes, N=5: expert bank has no easy-task episodes |
| `coffee-button-v3` | easy | 20 | 0 | N=1: expert bank has no easy-task episodes, N=5: expert bank has no easy-task episodes |
| `door-close-v3` | easy | 20 | 0 | N=1: expert bank has no easy-task episodes, N=5: expert bank has no easy-task episodes |
| `door-open-v3` | easy | 18 | 0 | N=1: expert bank has no easy-task episodes, N=5: expert bank has no easy-task episodes |
| `door-unlock-v3` | easy | 19 | 0 | N=1: expert bank has no easy-task episodes, N=5: expert bank has no easy-task episodes |
| `drawer-close-v3` | easy | 20 | 0 | N=1: expert bank has no easy-task episodes, N=5: expert bank has no easy-task episodes |
| `faucet-open-v3` | easy | 18 | 0 | N=1: expert bank has no easy-task episodes, N=5: expert bank has no easy-task episodes |
| `handle-press-side-v3` | easy | 20 | 0 | N=1: expert bank has no easy-task episodes, N=5: expert bank has no easy-task episodes |
| `handle-press-v3` | easy | 20 | 0 | N=1: expert bank has no easy-task episodes, N=5: expert bank has no easy-task episodes |
| `plate-slide-back-side-v3` | easy | 20 | 0 | N=1: expert bank has no easy-task episodes, N=5: expert bank has no easy-task episodes |
| `plate-slide-side-v3` | easy | 20 | 0 | N=1: expert bank has no easy-task episodes, N=5: expert bank has no easy-task episodes |
| `window-close-v3` | easy | 20 | 0 | N=1: expert bank has no easy-task episodes, N=5: expert bank has no easy-task episodes |

Sizes that are missing while a smaller memory is still evaluated:

| Task | Tier | Autonomous episodes | Expert episodes | Unavailable |
|---|---|---:|---:|---|
| `handle-pull-v3` | hard | 2 | 50 | N=5: autonomous pool has 2 successful episodes |
| `basketball-v3` | hard | 4 | 50 | N=5: autonomous pool has 4 successful episodes |
| `soccer-v3` | very_hard | 1 | 50 | N=5: autonomous pool has 1 successful episode |
| `lever-pull-v3` | very_hard | 3 | 50 | N=5: autonomous pool has 3 successful episodes |

## Memory quality and trajectory statistics

Pool statistics use every successful autonomous episode and every published expert episode of that task. Commands are the five-step prefix the steerer reads. Saturation is the fraction of normalized components with absolute value above 2. Direction changes count sign flips of the xyz step-to-step delta inside a window. Embedding distance is the mean cosine distance over at most 64 embeddings.

| Tier | Source | Tasks | Episodes | Windows / episode | Length | Prefix L2 | Saturation | Abs step | Direction changes | Gripper flips | Embedding distance |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| medium | autonomous | 10 | 13.4 | 6.2 | 119.3 | 1.553 | 0.030 | 0.081 | 4.71 | 0.03 | 0.005 |
| medium | expert | 10 | 50.0 | 20.6 | 96.1 | 1.597 | 0.031 | 0.061 | 0.31 | 0.03 | 0.008 |
| hard | autonomous | 11 | 10.0 | 5.5 | 104.8 | 1.391 | 0.025 | 0.074 | 4.65 | 0.04 | 0.001 |
| hard | expert | 11 | 50.0 | 18.8 | 88.7 | 1.461 | 0.025 | 0.071 | 0.48 | 0.03 | 0.001 |
| very_hard | autonomous | 4 | 3.8 | 5.4 | 102.8 | 0.892 | 0.000 | 0.047 | 4.64 | 0.01 | 0.000 |
| very_hard | expert | 4 | 50.0 | 12.6 | 64.1 | 0.914 | 0.001 | 0.029 | 0.36 | 0.03 | 0.000 |
| easy | autonomous | 15 | 19.7 | 3.2 | 58.9 | 2.332 | 0.080 | 0.088 | 4.36 | 0.01 | 0.025 |
| easy | expert | 0 | — | — | — | — | — | — | — | — | — |

### Per-task memory pools

| Task | Tier | Source | Episodes | Windows | Mean length | Prefix L2 | Embedding distance |
|---|---|---|---:|---:|---:|---:|---:|
| `drawer-open-v3` | medium | expert | 50 | 939 | 88.8 | 2.017 | 0.001 |
| `drawer-open-v3` | medium | autonomous | 19 | 123 | 124.7 | 1.924 | 0.001 |
| `bin-picking-v3` | medium | expert | 50 | 1360 | 122.3 | 1.382 | 0.002 |
| `bin-picking-v3` | medium | autonomous | 16 | 109 | 128.4 | 1.454 | 0.002 |
| `disassemble-v3` | medium | expert | 50 | 1582 | 140.0 | 0.730 | 0.000 |
| `disassemble-v3` | medium | autonomous | 6 | 67 | 221.7 | 0.700 | 0.000 |
| `push-v3` | medium | expert | 50 | 600 | 61.3 | 0.643 | 0.000 |
| `push-v3` | medium | autonomous | 10 | 33 | 63.9 | 0.622 | 0.000 |
| `sweep-v3` | medium | expert | 50 | 900 | 85.4 | 3.019 | 0.050 |
| `sweep-v3` | medium | autonomous | 15 | 77 | 94.4 | 2.568 | 0.033 |
| `window-open-v3` | medium | expert | 50 | 900 | 85.9 | 1.842 | 0.003 |
| `window-open-v3` | medium | autonomous | 20 | 106 | 98.6 | 1.984 | 0.003 |
| `door-lock-v3` | medium | expert | 50 | 855 | 81.5 | 2.441 | 0.003 |
| `door-lock-v3` | medium | autonomous | 10 | 131 | 255.3 | 2.262 | 0.002 |
| `reach-wall-v3` | medium | expert | 50 | 395 | 45.4 | 0.972 | 0.000 |
| `reach-wall-v3` | medium | autonomous | 14 | 37 | 50.9 | 0.984 | 0.000 |
| `push-back-v3` | medium | expert | 50 | 1938 | 168.7 | 0.750 | 0.000 |
| `push-back-v3` | medium | autonomous | 7 | 29 | 76.0 | 0.906 | 0.001 |
| `push-wall-v3` | medium | expert | 50 | 856 | 81.9 | 2.170 | 0.017 |
| `push-wall-v3` | medium | autonomous | 17 | 73 | 79.0 | 2.122 | 0.010 |
| `hand-insert-v3` | medium | expert | 50 | 559 | 58.2 | 0.592 | 0.000 |
| `hand-insert-v3` | medium | autonomous | 0 | — | — | — | — |
| `plate-slide-v3` | medium | expert | 50 | 469 | 50.8 | 2.132 | 0.001 |
| `plate-slide-v3` | medium | autonomous | 0 | — | — | — | — |
| `stick-push-v3` | medium | expert | 50 | 755 | 73.8 | 1.001 | 0.001 |
| `stick-push-v3` | medium | autonomous | 0 | — | — | — | — |
| `sweep-into-v3` | medium | expert | 50 | 515 | 54.6 | 1.832 | 0.002 |
| `sweep-into-v3` | medium | autonomous | 0 | — | — | — | — |
| `coffee-push-v3` | medium | expert | 50 | 517 | 54.7 | 1.542 | 0.001 |
| `coffee-push-v3` | medium | autonomous | 0 | — | — | — | — |
| `assembly-v3` | medium | expert | 50 | 950 | 89.7 | 0.562 | 0.000 |
| `assembly-v3` | medium | autonomous | 0 | — | — | — | — |
| `box-close-v3` | hard | expert | 50 | 1215 | 110.7 | 1.173 | 0.001 |
| `box-close-v3` | hard | autonomous | 9 | 75 | 160.1 | 1.126 | 0.001 |
| `handle-pull-v3` | hard | expert | 50 | 1141 | 104.9 | 2.461 | 0.003 |
| `handle-pull-v3` | hard | autonomous | 2 | 10 | 97.0 | 1.359 | 0.001 |
| `stick-pull-v3` | hard | expert | 50 | 1383 | 124.2 | 1.309 | 0.002 |
| `stick-pull-v3` | hard | autonomous | 8 | 41 | 97.9 | 1.730 | 0.002 |
| `basketball-v3` | hard | expert | 50 | 1019 | 94.8 | 1.405 | 0.002 |
| `basketball-v3` | hard | autonomous | 4 | 22 | 107.2 | 1.653 | 0.002 |
| `dial-turn-v3` | hard | expert | 50 | 722 | 71.4 | 0.947 | 0.000 |
| `dial-turn-v3` | hard | autonomous | 6 | 38 | 122.8 | 0.918 | 0.000 |
| `faucet-close-v3` | hard | expert | 50 | 634 | 64.5 | 1.666 | 0.002 |
| `faucet-close-v3` | hard | autonomous | 20 | 73 | 66.1 | 1.858 | 0.002 |
| `hammer-v3` | hard | expert | 50 | 656 | 66.1 | 0.791 | 0.000 |
| `hammer-v3` | hard | autonomous | 10 | 55 | 102.8 | 0.694 | 0.000 |
| `shelf-place-v3` | hard | expert | 50 | 963 | 90.7 | 1.735 | 0.003 |
| `shelf-place-v3` | hard | autonomous | 6 | 29 | 89.7 | 1.387 | 0.002 |
| `coffee-pull-v3` | hard | expert | 50 | 821 | 79.5 | 1.548 | 0.001 |
| `coffee-pull-v3` | hard | autonomous | 12 | 49 | 79.5 | 1.556 | 0.001 |
| `peg-unplug-side-v3` | hard | expert | 50 | 1215 | 110.5 | 1.035 | 0.001 |
| `peg-unplug-side-v3` | hard | autonomous | 14 | 109 | 146.5 | 1.080 | 0.001 |
| `plate-slide-back-v3` | hard | expert | 50 | 564 | 58.9 | 1.995 | 0.000 |
| `plate-slide-back-v3` | hard | autonomous | 19 | 86 | 83.1 | 1.940 | 0.001 |
| `peg-insert-side-v3` | hard | expert | 50 | 1300 | 117.6 | 1.551 | 0.002 |
| `peg-insert-side-v3` | hard | autonomous | 0 | — | — | — | — |
| `pick-place-wall-v3` | hard | expert | 50 | 906 | 85.9 | 1.607 | 0.004 |
| `pick-place-wall-v3` | hard | autonomous | 0 | — | — | — | — |
| `soccer-v3` | very_hard | expert | 50 | 785 | 76.2 | 1.060 | 0.000 |
| `soccer-v3` | very_hard | autonomous | 1 | 11 | 215.0 | 0.993 | 0.000 |
| `lever-pull-v3` | very_hard | expert | 50 | 821 | 79.4 | 1.182 | 0.000 |
| `lever-pull-v3` | very_hard | autonomous | 3 | 12 | 74.7 | 1.257 | 0.000 |
| `pick-place-v3` | very_hard | expert | 50 | 492 | 52.9 | 0.830 | 0.001 |
| `pick-place-v3` | very_hard | autonomous | 5 | 18 | 69.8 | 0.754 | 0.001 |
| `reach-v3` | very_hard | expert | 50 | 430 | 47.9 | 0.586 | 0.000 |
| `reach-v3` | very_hard | autonomous | 6 | 18 | 51.7 | 0.565 | 0.000 |
| `handle-pull-side-v3` | very_hard | expert | 50 | 831 | 79.9 | 3.260 | 0.025 |
| `handle-pull-side-v3` | very_hard | autonomous | 0 | — | — | — | — |
| `pick-out-of-hole-v3` | very_hard | expert | 50 | 1273 | 115.3 | 1.026 | 0.001 |
| `pick-out-of-hole-v3` | very_hard | autonomous | 0 | — | — | — | — |
| `button-press-topdown-v3` | easy | expert | 0 | — | — | — | — |
| `button-press-topdown-v3` | easy | autonomous | 20 | 73 | 68.8 | 2.994 | 0.110 |
| `button-press-topdown-wall-v3` | easy | expert | 0 | — | — | — | — |
| `button-press-topdown-wall-v3` | easy | autonomous | 20 | 65 | 59.5 | 3.338 | 0.059 |
| `button-press-v3` | easy | expert | 0 | — | — | — | — |
| `button-press-v3` | easy | autonomous | 20 | 63 | 61.2 | 2.115 | 0.004 |
| `button-press-wall-v3` | easy | expert | 0 | — | — | — | — |
| `button-press-wall-v3` | easy | autonomous | 20 | 72 | 67.4 | 1.306 | 0.002 |
| `coffee-button-v3` | easy | expert | 0 | — | — | — | — |
| `coffee-button-v3` | easy | autonomous | 20 | 40 | 34.0 | 2.158 | 0.001 |
| `door-close-v3` | easy | expert | 0 | — | — | — | — |
| `door-close-v3` | easy | autonomous | 20 | 69 | 62.9 | 4.711 | 0.121 |
| `door-open-v3` | easy | expert | 0 | — | — | — | — |
| `door-open-v3` | easy | autonomous | 18 | 77 | 83.1 | 1.999 | 0.003 |
| `door-unlock-v3` | easy | expert | 0 | — | — | — | — |
| `door-unlock-v3` | easy | autonomous | 19 | 47 | 47.9 | 1.319 | 0.001 |
| `drawer-close-v3` | easy | expert | 0 | — | — | — | — |
| `drawer-close-v3` | easy | autonomous | 20 | 80 | 81.5 | 1.786 | 0.004 |
| `faucet-open-v3` | easy | expert | 0 | — | — | — | — |
| `faucet-open-v3` | easy | autonomous | 18 | 55 | 58.9 | 1.883 | 0.002 |
| `handle-press-side-v3` | easy | expert | 0 | — | — | — | — |
| `handle-press-side-v3` | easy | autonomous | 20 | 48 | 42.8 | 3.469 | 0.042 |
| `handle-press-v3` | easy | expert | 0 | — | — | — | — |
| `handle-press-v3` | easy | autonomous | 20 | 37 | 30.9 | 3.320 | 0.009 |
| `plate-slide-back-side-v3` | easy | expert | 0 | — | — | — | — |
| `plate-slide-back-side-v3` | easy | autonomous | 20 | 56 | 48.8 | 1.027 | 0.000 |
| `plate-slide-side-v3` | easy | expert | 0 | — | — | — | — |
| `plate-slide-side-v3` | easy | autonomous | 20 | 60 | 49.9 | 1.359 | 0.001 |
| `window-close-v3` | easy | expert | 0 | — | — | — | — |
| `window-close-v3` | easy | autonomous | 20 | 92 | 86.7 | 2.197 | 0.008 |

## Episode-matched success

| Task | Tier | Subsets | Baseline | Expert N=1 | Auto N=1 | Δ_expert | Δ_auto | G | Expert N=5 | Auto N=5 | Δ_expert | Δ_auto | G |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `drawer-open-v3` | medium | 3 | 46.7% | 86.7% ± 3.3% | 87.8% ± 3.8% | +40.0 pp | +41.1 pp | +1.1 pp | 87.8% ± 7.7% | 87.8% ± 5.1% | +41.1 pp | +41.1 pp | +0.0 pp |
| `bin-picking-v3` | medium | 3 | 40.0% | 66.7% ± 3.3% | 57.8% ± 18.4% | +26.7 pp | +17.8 pp | -8.9 pp | 66.7% ± 10.0% | 67.8% ± 1.9% | +26.7 pp | +27.8 pp | +1.1 pp |
| `disassemble-v3` | medium | 3 | 56.7% | 64.4% ± 1.9% | 52.2% ± 3.8% | +7.8 pp | -4.4 pp | -12.2 pp | 65.6% ± 6.9% | 64.4% ± 1.9% | +8.9 pp | +7.8 pp | -1.1 pp |
| `push-v3` | medium | 3 | 66.7% | 75.6% ± 1.9% | 68.9% ± 10.2% | +8.9 pp | +2.2 pp | -6.7 pp | 83.3% ± 3.3% | 82.2% ± 1.9% | +16.7 pp | +15.6 pp | -1.1 pp |
| `sweep-v3` | medium | 3 | 53.3% | 61.1% ± 11.7% | 43.3% ± 3.3% | +7.8 pp | -10.0 pp | -17.8 pp | 61.1% ± 1.9% | 70.0% ± 6.7% | +7.8 pp | +16.7 pp | +8.9 pp |
| `window-open-v3` | medium | 3 | 33.3% | 73.3% ± 0.0% | 74.4% ± 1.9% | +40.0 pp | +41.1 pp | +1.1 pp | 73.3% ± 0.0% | 73.3% ± 0.0% | +40.0 pp | +40.0 pp | +0.0 pp |
| `door-lock-v3` | medium | 3 | 63.3% | 55.6% ± 15.0% | 62.2% ± 3.8% | -7.8 pp | -1.1 pp | +6.7 pp | 57.8% ± 10.2% | 55.6% ± 10.2% | -5.6 pp | -7.8 pp | -2.2 pp |
| `reach-wall-v3` | medium | 3 | 66.7% | 83.3% ± 6.7% | 84.4% ± 3.8% | +16.7 pp | +17.8 pp | +1.1 pp | 81.1% ± 1.9% | 78.9% ± 1.9% | +14.4 pp | +12.2 pp | -2.2 pp |
| `push-back-v3` | medium | 3 | 43.3% | 35.6% ± 3.8% | 28.9% ± 1.9% | -7.8 pp | -14.4 pp | -6.7 pp | 36.7% ± 3.3% | 34.4% ± 5.1% | -6.7 pp | -8.9 pp | -2.2 pp |
| `push-wall-v3` | medium | 3 | 76.7% | 81.1% ± 8.4% | 71.1% ± 11.7% | +4.4 pp | -5.6 pp | -10.0 pp | 85.6% ± 3.8% | 87.8% ± 3.8% | +8.9 pp | +11.1 pp | +2.2 pp |
| **medium** |  | 10 at N=1, 10 at N=5 |  | 68.3% | 63.1% | +13.7 pp | +8.4 pp | -5.2 pp | 69.9% | 70.2% | +15.2 pp | +15.6 pp | +0.3 pp |
| `box-close-v3` | hard | 3 | 40.0% | 51.1% ± 5.1% | 51.1% ± 7.7% | +11.1 pp | +11.1 pp | +0.0 pp | 63.3% ± 3.3% | 53.3% ± 5.8% | +23.3 pp | +13.3 pp | -10.0 pp |
| `handle-pull-v3` | hard | 2 | 10.0% | 3.3% ± 4.7% | 0.0% ± 0.0% | -6.7 pp | -10.0 pp | -3.3 pp | unavailable | unavailable | unavailable | unavailable | unavailable |
| `stick-pull-v3` | hard | 3 | 0.0% | 15.6% ± 1.9% | 10.0% ± 3.3% | +15.6 pp | +10.0 pp | -5.6 pp | 26.7% ± 0.0% | 11.1% ± 5.1% | +26.7 pp | +11.1 pp | -15.6 pp |
| `basketball-v3` | hard | 3 | 10.0% | 18.9% ± 17.1% | 36.7% ± 17.3% | +8.9 pp | +26.7 pp | +17.8 pp | unavailable | unavailable | unavailable | unavailable | unavailable |
| `dial-turn-v3` | hard | 3 | 0.0% | 22.2% ± 1.9% | 23.3% ± 0.0% | +22.2 pp | +23.3 pp | +1.1 pp | 20.0% ± 3.3% | 16.7% ± 5.8% | +20.0 pp | +16.7 pp | -3.3 pp |
| `faucet-close-v3` | hard | 3 | 20.0% | 98.9% ± 1.9% | 96.7% ± 5.8% | +78.9 pp | +76.7 pp | -2.2 pp | 100.0% ± 0.0% | 98.9% ± 1.9% | +80.0 pp | +78.9 pp | -1.1 pp |
| `hammer-v3` | hard | 3 | 50.0% | 45.6% ± 10.2% | 44.4% ± 12.6% | -4.4 pp | -5.6 pp | -1.1 pp | 57.8% ± 1.9% | 58.9% ± 1.9% | +7.8 pp | +8.9 pp | +1.1 pp |
| `shelf-place-v3` | hard | 3 | 26.7% | 13.3% ± 3.3% | 12.2% ± 7.7% | -13.3 pp | -14.4 pp | -1.1 pp | 20.0% ± 13.3% | 25.6% ± 1.9% | -6.7 pp | -1.1 pp | +5.6 pp |
| `coffee-pull-v3` | hard | 3 | 20.0% | 23.3% ± 3.3% | 22.2% ± 1.9% | +3.3 pp | +2.2 pp | -1.1 pp | 22.2% ± 3.8% | 17.8% ± 1.9% | +2.2 pp | -2.2 pp | -4.4 pp |
| `peg-unplug-side-v3` | hard | 3 | 33.3% | 53.3% ± 12.0% | 54.4% ± 1.9% | +20.0 pp | +21.1 pp | +1.1 pp | 58.9% ± 1.9% | 57.8% ± 5.1% | +25.6 pp | +24.4 pp | -1.1 pp |
| `plate-slide-back-v3` | hard | 3 | 20.0% | 85.6% ± 5.1% | 96.7% ± 3.3% | +65.6 pp | +76.7 pp | +11.1 pp | 97.8% ± 1.9% | 97.8% ± 1.9% | +77.8 pp | +77.8 pp | +0.0 pp |
| **hard** |  | 11 at N=1, 9 at N=5 |  | 39.2% | 40.7% | +18.3 pp | +19.8 pp | +1.5 pp | 51.9% | 48.6% | +28.5 pp | +25.3 pp | -3.2 pp |
| `soccer-v3` | very_hard | 1 | 3.3% | 3.3% | 20.0% | +0.0 pp | +16.7 pp | +16.7 pp | unavailable | unavailable | unavailable | unavailable | unavailable |
| `lever-pull-v3` | very_hard | 3 | 0.0% | 10.0% ± 5.8% | 11.1% ± 3.8% | +10.0 pp | +11.1 pp | +1.1 pp | unavailable | unavailable | unavailable | unavailable | unavailable |
| `pick-place-v3` | very_hard | 3 | 10.0% | 56.7% ± 3.3% | 43.3% ± 5.8% | +46.7 pp | +33.3 pp | -13.3 pp | 36.7% ± 5.8% | 34.4% ± 1.9% | +26.7 pp | +24.4 pp | -2.2 pp |
| `reach-v3` | very_hard | 3 | 36.7% | 40.0% ± 6.7% | 41.1% ± 1.9% | +3.3 pp | +4.4 pp | +1.1 pp | 43.3% ± 6.7% | 42.2% ± 1.9% | +6.7 pp | +5.6 pp | -1.1 pp |
| **very_hard** |  | 4 at N=1, 2 at N=5 |  | 27.5% | 28.9% | +15.0 pp | +16.4 pp | +1.4 pp | 40.0% | 38.3% | +16.7 pp | +15.0 pp | -1.7 pp |
| **medium+hard+very hard** |  | 25 at N=1, 21 at N=5 |  | 49.0% | 47.8% | +15.9 pp | +14.7 pp | -1.2 pp | 59.3% | 57.9% | +21.1 pp | +19.7 pp | -1.4 pp |

## Window-matched success

Each side is subsampled with a fixed temporal stride to the smaller window count of that subset. When the counts are already equal, the episode-matched rollout is reused.

| Task | Tier | Subsets | Baseline | Expert N=1 | Auto N=1 | Δ_expert | Δ_auto | G | Expert N=5 | Auto N=5 | Δ_expert | Δ_auto | G |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `drawer-open-v3` | medium | 3 | 46.7% | 83.3% ± 6.7% | 87.8% ± 3.8% | +36.7 pp | +41.1 pp | +4.4 pp | 91.1% ± 5.1% | 87.8% ± 5.1% | +44.4 pp | +41.1 pp | -3.3 pp |
| `bin-picking-v3` | medium | 3 | 40.0% | 55.6% ± 6.9% | 57.8% ± 18.4% | +15.6 pp | +17.8 pp | +2.2 pp | 66.7% ± 0.0% | 67.8% ± 1.9% | +26.7 pp | +27.8 pp | +1.1 pp |
| `disassemble-v3` | medium | 3 | 56.7% | 43.3% ± 17.6% | 52.2% ± 3.8% | -13.3 pp | -4.4 pp | +8.9 pp | 64.4% ± 3.8% | 64.4% ± 1.9% | +7.8 pp | +7.8 pp | +0.0 pp |
| `push-v3` | medium | 3 | 66.7% | 63.3% ± 6.7% | 68.9% ± 10.2% | -3.3 pp | +2.2 pp | +5.6 pp | 75.6% ± 5.1% | 82.2% ± 1.9% | +8.9 pp | +15.6 pp | +6.7 pp |
| `sweep-v3` | medium | 3 | 53.3% | 42.2% ± 28.0% | 43.3% ± 3.3% | -11.1 pp | -10.0 pp | +1.1 pp | 65.6% ± 5.1% | 70.0% ± 6.7% | +12.2 pp | +16.7 pp | +4.4 pp |
| `window-open-v3` | medium | 3 | 33.3% | 75.6% ± 1.9% | 74.4% ± 1.9% | +42.2 pp | +41.1 pp | -1.1 pp | 72.2% ± 1.9% | 73.3% ± 0.0% | +38.9 pp | +40.0 pp | +1.1 pp |
| `door-lock-v3` | medium | 3 | 63.3% | 53.3% ± 3.3% | 62.2% ± 3.8% | -10.0 pp | -1.1 pp | +8.9 pp | 62.2% ± 1.9% | 55.6% ± 10.2% | -1.1 pp | -7.8 pp | -6.7 pp |
| `reach-wall-v3` | medium | 3 | 66.7% | 75.6% ± 17.1% | 84.4% ± 3.8% | +8.9 pp | +17.8 pp | +8.9 pp | 84.4% ± 5.1% | 78.9% ± 1.9% | +17.8 pp | +12.2 pp | -5.6 pp |
| `push-back-v3` | medium | 3 | 43.3% | 31.1% ± 15.0% | 28.9% ± 1.9% | -12.2 pp | -14.4 pp | -2.2 pp | 31.1% ± 8.4% | 34.4% ± 5.1% | -12.2 pp | -8.9 pp | +3.3 pp |
| `push-wall-v3` | medium | 3 | 76.7% | 62.2% ± 15.4% | 71.1% ± 11.7% | -14.4 pp | -5.6 pp | +8.9 pp | 86.7% ± 3.3% | 87.8% ± 3.8% | +10.0 pp | +11.1 pp | +1.1 pp |
| **medium** |  | 10 at N=1, 10 at N=5 |  | 58.6% | 63.1% | +3.9 pp | +8.4 pp | +4.6 pp | 70.0% | 70.2% | +15.3 pp | +15.6 pp | +0.2 pp |
| `box-close-v3` | hard | 3 | 40.0% | 53.3% ± 5.8% | 51.1% ± 7.7% | +13.3 pp | +11.1 pp | -2.2 pp | 61.1% ± 10.2% | 53.3% ± 5.8% | +21.1 pp | +13.3 pp | -7.8 pp |
| `handle-pull-v3` | hard | 2 | 10.0% | 1.7% ± 2.4% | 0.0% ± 0.0% | -8.3 pp | -10.0 pp | -1.7 pp | unavailable | unavailable | unavailable | unavailable | unavailable |
| `stick-pull-v3` | hard | 3 | 0.0% | 18.9% ± 9.6% | 10.0% ± 3.3% | +18.9 pp | +10.0 pp | -8.9 pp | 17.8% ± 7.7% | 11.1% ± 5.1% | +17.8 pp | +11.1 pp | -6.7 pp |
| `basketball-v3` | hard | 3 | 10.0% | 15.6% ± 10.2% | 36.7% ± 17.3% | +5.6 pp | +26.7 pp | +21.1 pp | unavailable | unavailable | unavailable | unavailable | unavailable |
| `dial-turn-v3` | hard | 3 | 0.0% | 22.2% ± 1.9% | 23.3% ± 0.0% | +22.2 pp | +23.3 pp | +1.1 pp | 18.9% ± 1.9% | 16.7% ± 5.8% | +18.9 pp | +16.7 pp | -2.2 pp |
| `faucet-close-v3` | hard | 3 | 20.0% | 95.6% ± 7.7% | 96.7% ± 5.8% | +75.6 pp | +76.7 pp | +1.1 pp | 98.9% ± 1.9% | 98.9% ± 1.9% | +78.9 pp | +78.9 pp | +0.0 pp |
| `hammer-v3` | hard | 3 | 50.0% | 44.4% ± 6.9% | 45.6% ± 13.5% | -5.6 pp | -4.4 pp | +1.1 pp | 54.4% ± 1.9% | 58.9% ± 1.9% | +4.4 pp | +8.9 pp | +4.4 pp |
| `shelf-place-v3` | hard | 3 | 26.7% | 8.9% ± 8.4% | 12.2% ± 7.7% | -17.8 pp | -14.4 pp | +3.3 pp | 13.3% ± 8.8% | 25.6% ± 1.9% | -13.3 pp | -1.1 pp | +12.2 pp |
| `coffee-pull-v3` | hard | 3 | 20.0% | 21.1% ± 6.9% | 22.2% ± 1.9% | +1.1 pp | +2.2 pp | +1.1 pp | 25.6% ± 5.1% | 17.8% ± 1.9% | +5.6 pp | -2.2 pp | -7.8 pp |
| `peg-unplug-side-v3` | hard | 3 | 33.3% | 60.0% ± 8.8% | 54.4% ± 1.9% | +26.7 pp | +21.1 pp | -5.6 pp | 56.7% ± 5.8% | 57.8% ± 5.1% | +23.3 pp | +24.4 pp | +1.1 pp |
| `plate-slide-back-v3` | hard | 3 | 20.0% | 94.4% ± 3.8% | 96.7% ± 3.3% | +74.4 pp | +76.7 pp | +2.2 pp | 93.3% ± 3.3% | 97.8% ± 1.9% | +73.3 pp | +77.8 pp | +4.4 pp |
| **hard** |  | 11 at N=1, 9 at N=5 |  | 39.6% | 40.8% | +18.7 pp | +19.9 pp | +1.2 pp | 48.9% | 48.6% | +25.6 pp | +25.3 pp | -0.2 pp |
| `soccer-v3` | very_hard | 1 | 3.3% | 3.3% | 20.0% | +0.0 pp | +16.7 pp | +16.7 pp | unavailable | unavailable | unavailable | unavailable | unavailable |
| `lever-pull-v3` | very_hard | 3 | 0.0% | 8.9% ± 1.9% | 11.1% ± 3.8% | +8.9 pp | +11.1 pp | +2.2 pp | unavailable | unavailable | unavailable | unavailable | unavailable |
| `pick-place-v3` | very_hard | 3 | 10.0% | 35.6% ± 1.9% | 43.3% ± 5.8% | +25.6 pp | +33.3 pp | +7.8 pp | 44.4% ± 5.1% | 34.4% ± 1.9% | +34.4 pp | +24.4 pp | -10.0 pp |
| `reach-v3` | very_hard | 3 | 36.7% | 40.0% ± 3.3% | 41.1% ± 1.9% | +3.3 pp | +4.4 pp | +1.1 pp | 41.1% ± 9.6% | 42.2% ± 1.9% | +4.4 pp | +5.6 pp | +1.1 pp |
| **very_hard** |  | 4 at N=1, 2 at N=5 |  | 21.9% | 28.9% | +9.4 pp | +16.4 pp | +6.9 pp | 42.8% | 38.3% | +19.4 pp | +15.0 pp | -4.4 pp |
| **medium+hard+very hard** |  | 25 at N=1, 21 at N=5 |  | 44.4% | 47.8% | +11.3 pp | +14.8 pp | +3.4 pp | 58.4% | 57.9% | +20.1 pp | +19.7 pp | -0.4 pp |

## Acquisition-seed variability

The spread is the sample standard deviation of success across subset seeds. A pool of one episode has no independent second seed. Environment seeds of the source episodes are stored in the bank metadata and are not this spread.

| Task | Tier | Size | Subsets | Expert std | Autonomous std | Note |
|---|---|---:|---:|---:|---:|---|
| `drawer-open-v3` | medium | 1 | 3 | 3.3 pp | 3.8 pp | 3 independently permuted subsets |
| `drawer-open-v3` | medium | 5 | 3 | 7.7 pp | 5.1 pp | 3 independently permuted subsets |
| `bin-picking-v3` | medium | 1 | 3 | 3.3 pp | 18.4 pp | 3 independently permuted subsets |
| `bin-picking-v3` | medium | 5 | 3 | 10.0 pp | 1.9 pp | 3 independently permuted subsets |
| `disassemble-v3` | medium | 1 | 3 | 1.9 pp | 3.8 pp | 3 independently permuted subsets |
| `disassemble-v3` | medium | 5 | 3 | 6.9 pp | 1.9 pp | 3 independently permuted subsets |
| `push-v3` | medium | 1 | 3 | 1.9 pp | 10.2 pp | 3 independently permuted subsets |
| `push-v3` | medium | 5 | 3 | 3.3 pp | 1.9 pp | 3 independently permuted subsets |
| `sweep-v3` | medium | 1 | 3 | 11.7 pp | 3.3 pp | 3 independently permuted subsets |
| `sweep-v3` | medium | 5 | 3 | 1.9 pp | 6.7 pp | 3 independently permuted subsets |
| `window-open-v3` | medium | 1 | 3 | 0.0 pp | 1.9 pp | 3 independently permuted subsets |
| `window-open-v3` | medium | 5 | 3 | 0.0 pp | 0.0 pp | 3 independently permuted subsets |
| `door-lock-v3` | medium | 1 | 3 | 15.0 pp | 3.8 pp | 3 independently permuted subsets |
| `door-lock-v3` | medium | 5 | 3 | 10.2 pp | 10.2 pp | 3 independently permuted subsets |
| `reach-wall-v3` | medium | 1 | 3 | 6.7 pp | 3.8 pp | 3 independently permuted subsets |
| `reach-wall-v3` | medium | 5 | 3 | 1.9 pp | 1.9 pp | 3 independently permuted subsets |
| `push-back-v3` | medium | 1 | 3 | 3.8 pp | 1.9 pp | 3 independently permuted subsets |
| `push-back-v3` | medium | 5 | 3 | 3.3 pp | 5.1 pp | 3 independently permuted subsets |
| `push-wall-v3` | medium | 1 | 3 | 8.4 pp | 11.7 pp | 3 independently permuted subsets |
| `push-wall-v3` | medium | 5 | 3 | 3.8 pp | 3.8 pp | 3 independently permuted subsets |
| `box-close-v3` | hard | 1 | 3 | 5.1 pp | 7.7 pp | 3 independently permuted subsets |
| `box-close-v3` | hard | 5 | 3 | 3.3 pp | 5.8 pp | 3 independently permuted subsets |
| `handle-pull-v3` | hard | 1 | 2 | 4.7 pp | 0.0 pp | 2 of 3 subsets; the pool has 2 episodes |
| `handle-pull-v3` | hard | 5 | 0 | — | — | autonomous pool has 2 successful episodes |
| `stick-pull-v3` | hard | 1 | 3 | 1.9 pp | 3.3 pp | 3 independently permuted subsets |
| `stick-pull-v3` | hard | 5 | 3 | 0.0 pp | 5.1 pp | 3 independently permuted subsets |
| `basketball-v3` | hard | 1 | 3 | 17.1 pp | 17.3 pp | 3 independently permuted subsets |
| `basketball-v3` | hard | 5 | 0 | — | — | autonomous pool has 4 successful episodes |
| `dial-turn-v3` | hard | 1 | 3 | 1.9 pp | 0.0 pp | 3 independently permuted subsets |
| `dial-turn-v3` | hard | 5 | 3 | 3.3 pp | 5.8 pp | 3 independently permuted subsets |
| `faucet-close-v3` | hard | 1 | 3 | 1.9 pp | 5.8 pp | 3 independently permuted subsets |
| `faucet-close-v3` | hard | 5 | 3 | 0.0 pp | 1.9 pp | 3 independently permuted subsets |
| `hammer-v3` | hard | 1 | 3 | 10.2 pp | 12.6 pp | 3 independently permuted subsets |
| `hammer-v3` | hard | 5 | 3 | 1.9 pp | 1.9 pp | 3 independently permuted subsets |
| `shelf-place-v3` | hard | 1 | 3 | 3.3 pp | 7.7 pp | 3 independently permuted subsets |
| `shelf-place-v3` | hard | 5 | 3 | 13.3 pp | 1.9 pp | 3 independently permuted subsets |
| `coffee-pull-v3` | hard | 1 | 3 | 3.3 pp | 1.9 pp | 3 independently permuted subsets |
| `coffee-pull-v3` | hard | 5 | 3 | 3.8 pp | 1.9 pp | 3 independently permuted subsets |
| `peg-unplug-side-v3` | hard | 1 | 3 | 12.0 pp | 1.9 pp | 3 independently permuted subsets |
| `peg-unplug-side-v3` | hard | 5 | 3 | 1.9 pp | 5.1 pp | 3 independently permuted subsets |
| `plate-slide-back-v3` | hard | 1 | 3 | 5.1 pp | 3.3 pp | 3 independently permuted subsets |
| `plate-slide-back-v3` | hard | 5 | 3 | 1.9 pp | 1.9 pp | 3 independently permuted subsets |
| `soccer-v3` | very_hard | 1 | 1 | — | — | one successful episode, so every subset seed would select that same episode |
| `soccer-v3` | very_hard | 5 | 0 | — | — | autonomous pool has 1 successful episode |
| `lever-pull-v3` | very_hard | 1 | 3 | 5.8 pp | 3.8 pp | 3 independently permuted subsets |
| `lever-pull-v3` | very_hard | 5 | 0 | — | — | autonomous pool has 3 successful episodes |
| `pick-place-v3` | very_hard | 1 | 3 | 3.3 pp | 5.8 pp | 3 independently permuted subsets |
| `pick-place-v3` | very_hard | 5 | 3 | 5.8 pp | 1.9 pp | 3 independently permuted subsets |
| `reach-v3` | very_hard | 1 | 3 | 6.7 pp | 1.9 pp | 3 independently permuted subsets |
| `reach-v3` | very_hard | 5 | 3 | 6.7 pp | 1.9 pp | 3 independently permuted subsets |

## Rescued and lost baseline episodes

Rescued means the unsteered episode failed and the steered episode succeeded. Lost means the opposite. Counts are the mean across complete subset seeds, out of 30 evaluation episodes.

| Task | Size | Match | Source | Rescued | Lost |
|---|---:|---|---|---:|---:|
| `drawer-open-v3` | 1 | episode | expert | 12.0 | 0.0 |
| `drawer-open-v3` | 1 | episode | autonomous | 12.3 | 0.0 |
| `drawer-open-v3` | 1 | window | expert | 11.0 | 0.0 |
| `drawer-open-v3` | 1 | window | autonomous | 12.3 | 0.0 |
| `drawer-open-v3` | 5 | episode | expert | 12.3 | 0.0 |
| `drawer-open-v3` | 5 | episode | autonomous | 12.7 | 0.3 |
| `drawer-open-v3` | 5 | window | expert | 13.3 | 0.0 |
| `drawer-open-v3` | 5 | window | autonomous | 12.7 | 0.3 |
| `bin-picking-v3` | 1 | episode | expert | 10.0 | 2.0 |
| `bin-picking-v3` | 1 | episode | autonomous | 8.7 | 3.3 |
| `bin-picking-v3` | 1 | window | expert | 7.7 | 3.0 |
| `bin-picking-v3` | 1 | window | autonomous | 8.7 | 3.3 |
| `bin-picking-v3` | 5 | episode | expert | 10.3 | 2.3 |
| `bin-picking-v3` | 5 | episode | autonomous | 10.3 | 2.0 |
| `bin-picking-v3` | 5 | window | expert | 10.3 | 2.3 |
| `bin-picking-v3` | 5 | window | autonomous | 10.3 | 2.0 |
| `disassemble-v3` | 1 | episode | expert | 8.3 | 6.0 |
| `disassemble-v3` | 1 | episode | autonomous | 5.7 | 7.0 |
| `disassemble-v3` | 1 | window | expert | 4.7 | 8.7 |
| `disassemble-v3` | 1 | window | autonomous | 5.7 | 7.0 |
| `disassemble-v3` | 5 | episode | expert | 8.0 | 5.3 |
| `disassemble-v3` | 5 | episode | autonomous | 8.3 | 6.0 |
| `disassemble-v3` | 5 | window | expert | 7.7 | 5.3 |
| `disassemble-v3` | 5 | window | autonomous | 8.3 | 6.0 |
| `push-v3` | 1 | episode | expert | 5.0 | 2.3 |
| `push-v3` | 1 | episode | autonomous | 5.7 | 5.0 |
| `push-v3` | 1 | window | expert | 5.0 | 6.0 |
| `push-v3` | 1 | window | autonomous | 5.7 | 5.0 |
| `push-v3` | 5 | episode | expert | 5.7 | 0.7 |
| `push-v3` | 5 | episode | autonomous | 6.0 | 1.3 |
| `push-v3` | 5 | window | expert | 4.3 | 1.7 |
| `push-v3` | 5 | window | autonomous | 6.0 | 1.3 |
| `sweep-v3` | 1 | episode | expert | 7.0 | 4.7 |
| `sweep-v3` | 1 | episode | autonomous | 5.0 | 8.0 |
| `sweep-v3` | 1 | window | expert | 4.0 | 7.3 |
| `sweep-v3` | 1 | window | autonomous | 5.0 | 8.0 |
| `sweep-v3` | 5 | episode | expert | 4.7 | 2.3 |
| `sweep-v3` | 5 | episode | autonomous | 7.3 | 2.3 |
| `sweep-v3` | 5 | window | expert | 5.0 | 1.3 |
| `sweep-v3` | 5 | window | autonomous | 7.3 | 2.3 |
| `window-open-v3` | 1 | episode | expert | 12.0 | 0.0 |
| `window-open-v3` | 1 | episode | autonomous | 12.3 | 0.0 |
| `window-open-v3` | 1 | window | expert | 12.7 | 0.0 |
| `window-open-v3` | 1 | window | autonomous | 12.3 | 0.0 |
| `window-open-v3` | 5 | episode | expert | 12.0 | 0.0 |
| `window-open-v3` | 5 | episode | autonomous | 12.0 | 0.0 |
| `window-open-v3` | 5 | window | expert | 11.7 | 0.0 |
| `window-open-v3` | 5 | window | autonomous | 12.0 | 0.0 |
| `door-lock-v3` | 1 | episode | expert | 5.0 | 7.3 |
| `door-lock-v3` | 1 | episode | autonomous | 5.7 | 6.0 |
| `door-lock-v3` | 1 | window | expert | 6.0 | 9.0 |
| `door-lock-v3` | 1 | window | autonomous | 5.3 | 5.7 |
| `door-lock-v3` | 5 | episode | expert | 5.7 | 7.3 |
| `door-lock-v3` | 5 | episode | autonomous | 5.7 | 8.0 |
| `door-lock-v3` | 5 | window | expert | 6.0 | 6.3 |
| `door-lock-v3` | 5 | window | autonomous | 5.7 | 8.0 |
| `reach-wall-v3` | 1 | episode | expert | 6.0 | 1.0 |
| `reach-wall-v3` | 1 | episode | autonomous | 6.3 | 1.0 |
| `reach-wall-v3` | 1 | window | expert | 6.7 | 4.0 |
| `reach-wall-v3` | 1 | window | autonomous | 6.3 | 1.0 |
| `reach-wall-v3` | 5 | episode | expert | 5.3 | 1.0 |
| `reach-wall-v3` | 5 | episode | autonomous | 4.7 | 1.0 |
| `reach-wall-v3` | 5 | window | expert | 6.0 | 0.7 |
| `reach-wall-v3` | 5 | window | autonomous | 4.7 | 1.0 |
| `push-back-v3` | 1 | episode | expert | 3.3 | 5.7 |
| `push-back-v3` | 1 | episode | autonomous | 1.7 | 6.0 |
| `push-back-v3` | 1 | window | expert | 3.3 | 7.0 |
| `push-back-v3` | 1 | window | autonomous | 1.7 | 6.0 |
| `push-back-v3` | 5 | episode | expert | 2.7 | 4.7 |
| `push-back-v3` | 5 | episode | autonomous | 2.7 | 5.3 |
| `push-back-v3` | 5 | window | expert | 2.7 | 6.3 |
| `push-back-v3` | 5 | window | autonomous | 2.7 | 5.3 |
| `push-wall-v3` | 1 | episode | expert | 3.3 | 2.0 |
| `push-wall-v3` | 1 | episode | autonomous | 3.3 | 5.0 |
| `push-wall-v3` | 1 | window | expert | 2.0 | 6.3 |
| `push-wall-v3` | 1 | window | autonomous | 3.3 | 5.0 |
| `push-wall-v3` | 5 | episode | expert | 3.3 | 0.7 |
| `push-wall-v3` | 5 | episode | autonomous | 4.3 | 1.0 |
| `push-wall-v3` | 5 | window | expert | 4.0 | 1.0 |
| `push-wall-v3` | 5 | window | autonomous | 4.3 | 1.0 |
| `box-close-v3` | 1 | episode | expert | 6.7 | 3.3 |
| `box-close-v3` | 1 | episode | autonomous | 5.7 | 2.3 |
| `box-close-v3` | 1 | window | expert | 7.0 | 3.0 |
| `box-close-v3` | 1 | window | autonomous | 5.7 | 2.3 |
| `box-close-v3` | 5 | episode | expert | 9.3 | 2.3 |
| `box-close-v3` | 5 | episode | autonomous | 6.3 | 2.3 |
| `box-close-v3` | 5 | window | expert | 8.3 | 2.0 |
| `box-close-v3` | 5 | window | autonomous | 6.3 | 2.3 |
| `handle-pull-v3` | 1 | episode | expert | 1.0 | 3.0 |
| `handle-pull-v3` | 1 | episode | autonomous | 0.0 | 3.0 |
| `handle-pull-v3` | 1 | window | expert | 0.0 | 2.5 |
| `handle-pull-v3` | 1 | window | autonomous | 0.0 | 3.0 |
| `stick-pull-v3` | 1 | episode | expert | 4.7 | 0.0 |
| `stick-pull-v3` | 1 | episode | autonomous | 3.0 | 0.0 |
| `stick-pull-v3` | 1 | window | expert | 5.7 | 0.0 |
| `stick-pull-v3` | 1 | window | autonomous | 3.0 | 0.0 |
| `stick-pull-v3` | 5 | episode | expert | 8.0 | 0.0 |
| `stick-pull-v3` | 5 | episode | autonomous | 3.3 | 0.0 |
| `stick-pull-v3` | 5 | window | expert | 5.3 | 0.0 |
| `stick-pull-v3` | 5 | window | autonomous | 3.3 | 0.0 |
| `basketball-v3` | 1 | episode | expert | 5.7 | 3.0 |
| `basketball-v3` | 1 | episode | autonomous | 9.3 | 1.3 |
| `basketball-v3` | 1 | window | expert | 4.7 | 3.0 |
| `basketball-v3` | 1 | window | autonomous | 9.3 | 1.3 |
| `dial-turn-v3` | 1 | episode | expert | 6.7 | 0.0 |
| `dial-turn-v3` | 1 | episode | autonomous | 7.0 | 0.0 |
| `dial-turn-v3` | 1 | window | expert | 6.7 | 0.0 |
| `dial-turn-v3` | 1 | window | autonomous | 7.0 | 0.0 |
| `dial-turn-v3` | 5 | episode | expert | 6.0 | 0.0 |
| `dial-turn-v3` | 5 | episode | autonomous | 5.0 | 0.0 |
| `dial-turn-v3` | 5 | window | expert | 5.7 | 0.0 |
| `dial-turn-v3` | 5 | window | autonomous | 5.0 | 0.0 |
| `faucet-close-v3` | 1 | episode | expert | 23.7 | 0.0 |
| `faucet-close-v3` | 1 | episode | autonomous | 23.0 | 0.0 |
| `faucet-close-v3` | 1 | window | expert | 22.7 | 0.0 |
| `faucet-close-v3` | 1 | window | autonomous | 23.0 | 0.0 |
| `faucet-close-v3` | 5 | episode | expert | 24.0 | 0.0 |
| `faucet-close-v3` | 5 | episode | autonomous | 23.7 | 0.0 |
| `faucet-close-v3` | 5 | window | expert | 23.7 | 0.0 |
| `faucet-close-v3` | 5 | window | autonomous | 23.7 | 0.0 |
| `hammer-v3` | 1 | episode | expert | 2.3 | 3.7 |
| `hammer-v3` | 1 | episode | autonomous | 3.0 | 4.7 |
| `hammer-v3` | 1 | window | expert | 2.3 | 4.0 |
| `hammer-v3` | 1 | window | autonomous | 3.0 | 4.3 |
| `hammer-v3` | 5 | episode | expert | 4.3 | 2.0 |
| `hammer-v3` | 5 | episode | autonomous | 4.3 | 1.7 |
| `hammer-v3` | 5 | window | expert | 4.0 | 2.7 |
| `hammer-v3` | 5 | window | autonomous | 4.3 | 1.7 |
| `shelf-place-v3` | 1 | episode | expert | 2.3 | 6.3 |
| `shelf-place-v3` | 1 | episode | autonomous | 2.3 | 6.7 |
| `shelf-place-v3` | 1 | window | expert | 2.0 | 7.3 |
| `shelf-place-v3` | 1 | window | autonomous | 2.3 | 6.7 |
| `shelf-place-v3` | 5 | episode | expert | 2.3 | 4.3 |
| `shelf-place-v3` | 5 | episode | autonomous | 2.7 | 3.0 |
| `shelf-place-v3` | 5 | window | expert | 2.0 | 6.0 |
| `shelf-place-v3` | 5 | window | autonomous | 2.7 | 3.0 |
| `coffee-pull-v3` | 1 | episode | expert | 3.3 | 2.3 |
| `coffee-pull-v3` | 1 | episode | autonomous | 3.7 | 3.0 |
| `coffee-pull-v3` | 1 | window | expert | 3.0 | 2.7 |
| `coffee-pull-v3` | 1 | window | autonomous | 3.7 | 3.0 |
| `coffee-pull-v3` | 5 | episode | expert | 3.7 | 3.0 |
| `coffee-pull-v3` | 5 | episode | autonomous | 2.3 | 3.0 |
| `coffee-pull-v3` | 5 | window | expert | 3.7 | 2.0 |
| `coffee-pull-v3` | 5 | window | autonomous | 2.3 | 3.0 |
| `peg-unplug-side-v3` | 1 | episode | expert | 7.3 | 1.3 |
| `peg-unplug-side-v3` | 1 | episode | autonomous | 8.0 | 1.7 |
| `peg-unplug-side-v3` | 1 | window | expert | 8.7 | 0.7 |
| `peg-unplug-side-v3` | 1 | window | autonomous | 8.0 | 1.7 |
| `peg-unplug-side-v3` | 5 | episode | expert | 8.7 | 1.0 |
| `peg-unplug-side-v3` | 5 | episode | autonomous | 8.3 | 1.0 |
| `peg-unplug-side-v3` | 5 | window | expert | 8.7 | 1.7 |
| `peg-unplug-side-v3` | 5 | window | autonomous | 8.3 | 1.0 |
| `plate-slide-back-v3` | 1 | episode | expert | 19.7 | 0.0 |
| `plate-slide-back-v3` | 1 | episode | autonomous | 23.0 | 0.0 |
| `plate-slide-back-v3` | 1 | window | expert | 22.3 | 0.0 |
| `plate-slide-back-v3` | 1 | window | autonomous | 23.0 | 0.0 |
| `plate-slide-back-v3` | 5 | episode | expert | 23.3 | 0.0 |
| `plate-slide-back-v3` | 5 | episode | autonomous | 23.3 | 0.0 |
| `plate-slide-back-v3` | 5 | window | expert | 22.0 | 0.0 |
| `plate-slide-back-v3` | 5 | window | autonomous | 23.3 | 0.0 |
| `soccer-v3` | 1 | episode | expert | 1.0 | 1.0 |
| `soccer-v3` | 1 | episode | autonomous | 6.0 | 1.0 |
| `soccer-v3` | 1 | window | expert | 1.0 | 1.0 |
| `soccer-v3` | 1 | window | autonomous | 6.0 | 1.0 |
| `lever-pull-v3` | 1 | episode | expert | 3.0 | 0.0 |
| `lever-pull-v3` | 1 | episode | autonomous | 3.3 | 0.0 |
| `lever-pull-v3` | 1 | window | expert | 2.7 | 0.0 |
| `lever-pull-v3` | 1 | window | autonomous | 3.3 | 0.0 |
| `pick-place-v3` | 1 | episode | expert | 14.3 | 0.3 |
| `pick-place-v3` | 1 | episode | autonomous | 10.0 | 0.0 |
| `pick-place-v3` | 1 | window | expert | 8.3 | 0.7 |
| `pick-place-v3` | 1 | window | autonomous | 10.0 | 0.0 |
| `pick-place-v3` | 5 | episode | expert | 9.0 | 1.0 |
| `pick-place-v3` | 5 | episode | autonomous | 9.3 | 2.0 |
| `pick-place-v3` | 5 | window | expert | 11.0 | 0.7 |
| `pick-place-v3` | 5 | window | autonomous | 9.3 | 2.0 |
| `reach-v3` | 1 | episode | expert | 2.3 | 1.3 |
| `reach-v3` | 1 | episode | autonomous | 2.3 | 1.0 |
| `reach-v3` | 1 | window | expert | 2.3 | 1.3 |
| `reach-v3` | 1 | window | autonomous | 2.3 | 1.0 |
| `reach-v3` | 5 | episode | expert | 2.3 | 0.3 |
| `reach-v3` | 5 | episode | autonomous | 2.7 | 1.0 |
| `reach-v3` | 5 | window | expert | 2.3 | 1.0 |
| `reach-v3` | 5 | window | autonomous | 2.7 | 1.0 |

## Easy tasks

These fifteen tasks are the compressor-only tier. Their autonomous successes are in the bank, with provenance, but they are not averaged with medium, hard, or very hard. The published expert bank has none of their episodes, so expert versus autonomous success is unavailable. No easy-task steering was run for this comparison.

| Task | Autonomous successes | Expert episodes |
|---|---:|---:|
| `button-press-topdown-v3` | 20 | 0 |
| `button-press-topdown-wall-v3` | 20 | 0 |
| `button-press-v3` | 20 | 0 |
| `button-press-wall-v3` | 20 | 0 |
| `coffee-button-v3` | 20 | 0 |
| `door-close-v3` | 20 | 0 |
| `door-open-v3` | 18 | 0 |
| `door-unlock-v3` | 19 | 0 |
| `drawer-close-v3` | 20 | 0 |
| `faucet-open-v3` | 18 | 0 |
| `handle-press-side-v3` | 20 | 0 |
| `handle-press-v3` | 20 | 0 |
| `plate-slide-back-side-v3` | 20 | 0 |
| `plate-slide-side-v3` | 20 | 0 |
| `window-close-v3` | 20 | 0 |

## Diagnostic collection

Unsteered rollouts for the eight diagnostic tasks. A task stops at 20 successes or 100 attempts. These episodes are not in the comparison bank.

| Task | Attempts | Successes | Failures | Attempts to 1 | Attempts to 5 | Attempts to 20 | Wall seconds | Stopped |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `stick-push-v3` | 79 | 20 | 59 | 1 | 16 | 79 | 397 | 20 successes |
| `sweep-into-v3` | 49 | 20 | 29 | 7 | 16 | 49 | 207 | 20 successes |
| `hand-insert-v3` | 70 | 20 | 50 | 7 | 21 | 70 | 337 | 20 successes |
| `pick-place-wall-v3` | 100 | 19 | 81 | 1 | 15 | — | 527 | 100 attempts |
| `coffee-push-v3` | 29 | 20 | 9 | 1 | 9 | 29 | 73 | 20 successes |
| `assembly-v3` | 63 | 20 | 43 | 1 | 10 | 63 | 275 | 20 successes |
| `plate-slide-v3` | 20 | 20 | 0 | 1 | 5 | 20 | 16 | 20 successes |
| `peg-insert-side-v3` | 39 | 20 | 19 | 2 | 9 | 39 | 142 | 20 successes |

Large-scale closed-loop acquisition is waiting on this static comparison. Diagnostic rollouts are unsteered collection only and are not written into the comparison bank.
