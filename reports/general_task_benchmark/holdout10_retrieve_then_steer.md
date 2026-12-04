# Holdout Retrieve-then-Steer (PCA-8, fixed guidance)

**RtS-adapted (PCA-8, fixed guidance).** Nested seed-0 target-task E50, PCA-8 keys, frozen SmolVLA, replan 20. Ours is the existing intention_k3 velocity-steering PCA-8 run. RtS uses cosine top-10, DTW drop 0.5, elite softmax τ=0.05, and intermediate initialization at t0=0.6. This is not a reproduction of the published online VLAC system.

Adaptations: SmolVLA instead of π0.5; PCA-8 instead of the original retrieval features; no similarity threshold or phase filter; paper's best reported fixed t0 instead of confidence-adaptive initialization; fixed expert memory instead of online success memory.

| Task | Base A20 | Ours PCA-8 | RtS PCA-8 | Ours − RtS |
|---|---:|---:|---:|---:|
| `dial-turn-v3` | 33/100 | 27/100 | 34/100 | -0.070 |
| `disassemble-v3` | 46/100 | 72/100 | 70/100 | +0.020 |
| `drawer-open-v3` | 85/100 | 87/100 | 88/100 | -0.010 |
| `hammer-v3` | 66/100 | 75/100 | 62/100 | +0.130 |
| `handle-pull-v3` | 7/100 | 59/100 | 23/100 | +0.360 |
| `plate-slide-back-v3` | 92/100 | 100/100 | 100/100 | +0.000 |
| `plate-slide-v3` | 100/100 | 100/100 | 100/100 | +0.000 |
| `push-wall-v3` | 79/100 | 91/100 | 85/100 | +0.060 |
| `reach-v3` | 44/100 | 27/100 | 44/100 | -0.170 |
| `sweep-into-v3` | 29/100 | 52/100 | 46/100 | +0.060 |

Macro: base 0.581, ours PCA-8 0.690, RtS PCA-8 0.652, ours − RtS +0.038.
Paired n=1000: ours rescues 129, loses 91.

| Method | Success | Retrieval latency | Planning latency | Flow evaluations / replan |
|---|---:|---:|---:|---:|
| Ours PCA-8 | 0.690 | 0.0003s | 0.1166s | 10 plus intention first-step |
| RtS PCA-8 | 0.652 | 0.0079s | 0.0873s | 6.00 |

Do not read this as a comparison against the complete published RtS framework.

