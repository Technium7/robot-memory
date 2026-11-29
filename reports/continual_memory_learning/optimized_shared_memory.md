# Optimized shared memory

Seed 0, eight diagnostic tasks, `online_eval[0:30]`. Target-only and shared conditions use the same nested target episodes. The shared bank adds the published successful episodes from the other 34 tasks. K3, adaptive 10%, and the 0.05 similarity band are the development-screen selections. K50 is the published top-50 reference and is not repeated.

Steering stays prefix 5, memory weight 0.5, replan 20, and one selected memory. Adaptive 10% is capped at 50, so on the full prior bank its shortlist can match K50 even though it is much smaller on a one-episode target bank.

Unsteered macro success: 48.8%.

## Target-only

| Method | N=1 | N=5 | N=20 | N=50 |
|---|---:|---:|---:|---:|
| K3 | 60.0% | 56.2% | 59.2% | 60.0% |
| KA_0p1 | 55.0% | 58.3% | 59.6% | 57.9% |
| KS_0p05 | 57.9% | 59.2% | 57.5% | 56.2% |
| K50 | 44.6% | 47.5% | 57.1% | 58.3% |

## Shared memory

| Method | N=1 | N=5 | N=20 | N=50 |
|---|---:|---:|---:|---:|
| K3 | 54.2% | 55.4% | 60.4% | 60.4% |
| KA_0p1 | 56.7% | 57.1% | 57.5% | 57.9% |
| KS_0p05 | 57.1% | 59.2% | 57.5% | 56.2% |
| K50 | 53.8% | 59.2% | 57.1% | 56.7% |

## Previous-task contribution

Each entry is shared success minus the matched target-only success. Positive means the other-task memories help.

| Method | N=1 | N=5 | N=20 | N=50 |
|---|---:|---:|---:|---:|
| K3 | -5.8% | -0.8% | +1.2% | +0.4% |
| KA_0p1 | +1.7% | -1.3% | -2.1% | +0.0% |
| KS_0p05 | -0.8% | +0.0% | +0.0% | +0.0% |
| K50 | +9.2% | +11.7% | +0.0% | -1.7% |

## Target-memory gain over the unsteered policy

| Method | N=1 | N=5 | N=20 | N=50 |
|---|---:|---:|---:|---:|
| K3 | +11.2% | +7.5% | +10.4% | +11.2% |
| KA_0p1 | +6.3% | +9.6% | +10.8% | +9.2% |
| KS_0p05 | +9.2% | +10.4% | +8.7% | +7.5% |
| K50 | -4.2% | -1.3% | +8.3% | +9.6% |

The gain from adding target episodes to a prior-only bank is not in this screen. That comparison needs the same retrieval rule on the prior-only bank.

Stage B multi-seed, additional tasks, prior-budget scaling, and sequential acquisition have not been started.
