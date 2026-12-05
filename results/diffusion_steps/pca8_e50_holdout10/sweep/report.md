# PCA-8 E50 reduced-step sweep

Frozen SmolVLA. Memory arm is nested seed-0 target-task E50 with PCA-8 intention top-3, not the learned Last-H compressor and not the shared M50 bank. Starting commit `006d21550b5d9f4925bacd3c1ef718cd2940fe4b`. The Last-H pilot in `results/diffusion_steps/pilot/` is unchanged.

The paired interaction intervals do not sit above zero, so this sweep does not support a claim that memory improves tolerance to step reduction. No acceptable loss was prespecified, so a point estimate near the ten-step rate is not noninferiority.

| Flow evaluations | Base success | Memory success | Base p50 / p95 (ms) | Memory p50 / p95 (ms) |
|---:|---:|---:|---:|---:|
| 4 | 61.8% | 71.7% | 60.0 / 73.9 | 62.3 / 75.9 |
| 6 | 58.8% | 70.4% | 78.1 / 92.2 | 80.4 / 94.2 |
| 8 | 60.2% | 69.9% | 95.9 / 110.0 | 98.6 / 112.9 |
| 10 | 59.0% | 68.7% | 113.6 / 127.5 | 116.9 / 131.0 |

| Contrast | Estimate (pp) | 95% CI (pp) |
|---|---:|---:|
| memory_minus_base @ 10 | 9.7 | 6.6 to 12.9 |
| memory_minus_base @ 8 | 9.7 | 6.9 to 12.7 |
| memory_vs_memory10 @ 8 | 1.2 | -0.5 to 2.9 |
| base_vs_base10 @ 8 | 1.2 | -0.6 to 3.0 |
| memory_vs_base10 @ 8 | 10.9 | 8.0 to 13.8 |
| interaction @ 8 | -0.0 | -2.4 to 2.6 |
| memory_minus_base @ 6 | 11.6 | 8.7 to 14.7 |
| memory_vs_memory10 @ 6 | 1.7 | 0.1 to 3.4 |
| base_vs_base10 @ 6 | -0.2 | -2.1 to 1.6 |
| memory_vs_base10 @ 6 | 11.4 | 8.6 to 14.4 |
| interaction @ 6 | 1.9 | -0.6 to 4.4 |
| memory_minus_base @ 4 | 9.9 | 7.2 to 12.7 |
| memory_vs_memory10 @ 4 | 3.0 | 1.1 to 4.9 |
| base_vs_base10 @ 4 | 2.8 | 0.7 to 4.9 |
| memory_vs_base10 @ 4 | 12.7 | 9.7 to 15.8 |
| interaction @ 4 | 0.2 | -2.6 to 2.9 |

## Fresh ten-step controls versus published rows

Published holdout macros are base 58.1% and PCA-8 E50 69.0%. Mismatches count episodes whose success bit differs from that published jsonl.

| Task | Base mismatches | PCA-8 mismatches |
|---|---:|---:|
| `dial-turn-v3` | 5 | 7 |
| `disassemble-v3` | 7 | 13 |
| `drawer-open-v3` | 10 | 7 |
| `hammer-v3` | 6 | 1 |
| `handle-pull-v3` | 6 | 9 |
| `plate-slide-back-v3` | 4 | 0 |
| `plate-slide-v3` | 0 | 0 |
| `push-wall-v3` | 0 | 2 |
| `reach-v3` | 3 | 3 |
| `sweep-into-v3` | 6 | 9 |
