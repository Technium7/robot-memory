# Paired SmolVLA denoising sweep

Completed 1600 of 1600 planned rollouts.
Success is the task-macro mean over the episode IDs available in every planned condition.
The 95% percentile bootstrap keeps tasks fixed and resamples paired episodes within each task.
Comparisons are exploratory. No noninferiority margin was specified.
Latency percentiles pool steady-state replans from the common episode slice. Arms can visit different observations and contribute different numbers of replans.
Environment step time includes any observation rendering performed by the simulator.

| Steps and arm | Paired episodes | Success (%) | Steady-state samples | Latency p50 / p95 (ms) | Denoiser p50 / p95 (ms) | Retrieval p50 / p95 (ms) | Mean reset + step time (s) | Mean episode wall time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 10:base | 200 | 33.5 | 3654 | 335.0 / 427.2 | 272.1 / 355.2 | 0.0 / 0.0 | 0.1 + 13.1 | 26.3 |
| 10:last_h | 200 | 52.5 | 2909 | 338.5 / 434.0 | 269.9 / 355.2 | 2.2 / 5.7 | 0.1 + 10.4 | 20.9 |
| 8:base | 200 | 34.0 | 3621 | 280.0 / 361.2 | 214.0 / 287.3 | 0.0 / 0.0 | 0.1 + 13.0 | 24.9 |
| 8:last_h | 200 | 52.5 | 2905 | 289.7 / 370.7 | 217.6 / 291.5 | 2.2 / 5.8 | 0.1 + 10.4 | 20.1 |
| 6:base | 200 | 33.0 | 3646 | 236.4 / 304.4 | 164.6 / 224.1 | 0.0 / 0.0 | 0.1 + 13.1 | 24.4 |
| 6:last_h | 200 | 54.5 | 2840 | 246.8 / 316.6 | 169.3 / 228.7 | 3.2 / 6.4 | 0.1 + 10.2 | 19.2 |
| 4:base | 200 | 36.5 | 3512 | 188.1 / 254.4 | 110.8 / 157.5 | 0.0 / 0.0 | 0.1 + 12.6 | 22.6 |
| 4:last_h | 200 | 54.5 | 2818 | 197.8 / 263.2 | 113.5 / 159.5 | 4.3 / 7.7 | 0.1 + 10.1 | 18.3 |

| Tier | Tasks with pairs / planned | Paired / planned episode IDs |
|---|---:|---:|
| hard | 3 / 3 | 75 / 75 |
| medium | 2 / 2 | 50 / 50 |
| very_hard | 3 / 3 | 75 / 75 |

| Task | Tier | Common / planned |
|---|---|---:|
| assembly-v3 | medium | 25 / 25 |
| push-wall-v3 | medium | 25 / 25 |
| dial-turn-v3 | hard | 25 / 25 |
| basketball-v3 | hard | 25 / 25 |
| handle-pull-v3 | hard | 25 / 25 |
| lever-pull-v3 | very_hard | 25 / 25 |
| pick-out-of-hole-v3 | very_hard | 25 / 25 |
| reach-v3 | very_hard | 25 / 25 |

| Steps and contrast | Change (pp) | 95% CI (pp) | p50 latency / Base(10) |
|---|---:|---:|---:|
| 4:base_step_cost | +3.0 | [-1.5, +7.5] | — |
| 4:memory_step_cost | +2.0 | [-1.5, +5.5] | — |
| 4:memory_gain | +18.0 | [+11.5, +24.0] | — |
| 4:practical_tradeoff | +21.0 | [+14.5, +27.5] | 0.59× |
| 4:sensitivity_interaction | -1.0 | [-6.5, +4.5] | — |
| 6:base_step_cost | -0.5 | [-4.5, +3.0] | — |
| 6:memory_step_cost | +2.0 | [-0.5, +5.0] | — |
| 6:memory_gain | +21.5 | [+14.5, +28.0] | — |
| 6:practical_tradeoff | +21.0 | [+14.0, +27.5] | 0.74× |
| 6:sensitivity_interaction | +2.5 | [-2.0, +7.0] | — |
| 8:base_step_cost | +0.5 | [-3.5, +4.5] | — |
| 8:memory_step_cost | -0.0 | [-2.5, +2.5] | — |
| 8:memory_gain | +18.5 | [+12.0, +25.0] | — |
| 8:practical_tradeoff | +19.0 | [+12.5, +25.5] | 0.86× |
| 8:sensitivity_interaction | -0.5 | [-5.5, +4.0] | — |

4:base had the lowest measured median latency on the paired slice.

The complete pilot projects roughly 171.7 hours for 28,000 rollouts. Task mix and trajectory lengths can change the actual runtime.
The estimate is 175.7 hours including 4.0 hours of projected worker overhead.

Recorded 0 condition failures across invocations. 0 remain unresolved.
Per-task contrasts, missing episode IDs, and smoke discrepancies are in analysis.json.
