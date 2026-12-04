# Paired SmolVLA denoising sweep

Completed 36 of 36 planned rollouts.
Success is the task-macro mean over the episode IDs available in every planned condition.
The 95% percentile bootstrap keeps tasks fixed and resamples paired episodes within each task.
Comparisons are exploratory. No noninferiority margin was specified.
Latency percentiles pool steady-state replans from the common episode slice. Arms can visit different observations and contribute different numbers of replans.
Environment step time includes any observation rendering performed by the simulator.

| Steps and arm | Paired episodes | Success (%) | Steady-state samples | Latency p50 / p95 (ms) | Denoiser p50 / p95 (ms) | Retrieval p50 / p95 (ms) | Mean reset + step time (s) | Mean episode wall time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 10:base | 6 | 50.0 | 86 | 341.6 / 422.5 | 272.9 / 356.7 | 0.0 / 0.0 | 0.5 + 10.3 | 22.8 |
| 10:last_h | 6 | 50.0 | 84 | 351.8 / 453.3 | 280.7 / 348.8 | 4.2 / 8.3 | 0.4 + 10.0 | 22.4 |
| 4:base | 6 | 50.0 | 87 | 204.8 / 267.9 | 121.8 / 168.8 | 0.0 / 0.0 | 0.5 + 11.1 | 22.1 |
| 4:last_h | 6 | 50.0 | 84 | 203.0 / 276.3 | 115.6 / 171.1 | 4.4 / 10.3 | 0.5 + 10.2 | 20.4 |
| 1:base | 6 | 0.0 | 144 | 117.5 / 170.9 | 31.8 / 46.9 | 0.0 / 0.0 | 0.5 + 17.3 | 31.7 |
| 1:last_h | 6 | 33.3 | 104 | 125.3 / 177.0 | 32.1 / 45.8 | 4.5 / 10.2 | 0.5 + 12.3 | 23.0 |

| Tier | Tasks with pairs / planned | Paired / planned episode IDs |
|---|---:|---:|
| hard | 1 / 1 | 3 / 3 |
| medium | 1 / 1 | 3 / 3 |

| Task | Tier | Common / planned |
|---|---|---:|
| assembly-v3 | medium | 3 / 3 |
| dial-turn-v3 | hard | 3 / 3 |

| Steps and contrast | Change (pp) | 95% CI (pp) | p50 latency / Base(10) |
|---|---:|---:|---:|
| 1:base_step_cost | -50.0 | [-83.3, -16.7] | — |
| 1:memory_step_cost | -16.7 | [-50.0, +0.0] | — |
| 1:memory_gain | +33.3 | [+0.0, +50.0] | — |
| 1:practical_tradeoff | -16.7 | [-50.0, +0.0] | 0.37× |
| 1:sensitivity_interaction | +33.3 | [-33.3, +83.3] | — |
| 4:base_step_cost | +0.0 | [+0.0, +0.0] | — |
| 4:memory_step_cost | +0.0 | [+0.0, +0.0] | — |
| 4:memory_gain | +0.0 | [-33.3, +33.3] | — |
| 4:practical_tradeoff | +0.0 | [-33.3, +33.3] | 0.59× |
| 4:sensitivity_interaction | +0.0 | [+0.0, +0.0] | — |

1:base had the lowest measured median latency on the paired slice.

Smoke protocol audit **PASS**. 6 fully paired first replans. There were 0 noise mismatches and 3 published-row discrepancies among 12 10-step comparisons. Review historical outcome and length discrepancies before the pilot.

Recorded 0 condition failures across invocations. 0 remain unresolved.
Per-task contrasts, missing episode IDs, and smoke discrepancies are in analysis.json.
