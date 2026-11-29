# Small-bank retrieval

The fixed top-50 shortlist was built for a large cross-task bank. On a target-only bank of one or a few episodes it can contain most of the eligible windows, so five-step direction reranking can override the learned prefix. This screen tests that account on the eight diagnostic tasks.

Target-only memory, acquisition seed 0, `online_eval[0:30]`. The same 30 development episodes are used for every shortlist. `online_eval[30:60]` is the earlier cross-task validation split. `online_eval[60:100]` stays unused. K50 is the published bounded-intention target-only run and is not repeated. K1 uses cosine top-1 with the same prefix of 5 and memory weight 0.5 as the reranked shortlists.

The historical EMA reference is separate: cosine top-1, full-chunk steering, memory weight 1, and the cosine-scaled exponent. Replan stays 20. It changes retrieval and steering together.

A cell is a result only when all eight tasks have 30 episodes. A dash is an unfinished cell, not a success rate.

## Fixed shortlists

| Method | N=1 | N=5 | N=20 |
|---|---:|---:|---:|
| K1 | 53.3% | 52.9% | 59.2% |
| K3 | 60.0% | 56.2% | 59.2% |
| K5 | 47.5% | 56.2% | 56.7% |
| K10 | 45.0% | 57.9% | 57.5% |
| K20 | 44.6% | 52.9% | 57.1% |
| K50 | 44.6% | 47.5% | 57.1% |

## Pick-place-wall and hand-insert

| Method | Task | N | Episodes | Success | Shortlist | Fraction of bank | Prefix rank | Cosine gap | Direction |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| K1 | `pick-place-wall-v3` | 1 | 30 | 73.3% | 1.0 | 5.6% | 1.00 | 0.000 | 0.349 |
| K1 | `pick-place-wall-v3` | 5 | 30 | 56.7% | 1.0 | 1.1% | 1.00 | 0.000 | 0.303 |
| K1 | `pick-place-wall-v3` | 20 | 30 | 73.3% | 1.0 | 0.3% | 1.00 | 0.000 | 0.628 |
| K1 | `hand-insert-v3` | 1 | 30 | 33.3% | 1.0 | 10.0% | 1.00 | 0.000 | 0.432 |
| K1 | `hand-insert-v3` | 5 | 30 | 40.0% | 1.0 | 1.8% | 1.00 | 0.000 | 0.452 |
| K1 | `hand-insert-v3` | 20 | 30 | 46.7% | 1.0 | 0.5% | 1.00 | 0.000 | 0.459 |
| K3 | `pick-place-wall-v3` | 1 | 30 | 80.0% | 3.0 | 16.7% | 2.05 | 0.020 | 0.507 |
| K3 | `pick-place-wall-v3` | 5 | 30 | 56.7% | 3.0 | 3.2% | 2.10 | 0.005 | 0.433 |
| K3 | `pick-place-wall-v3` | 20 | 30 | 63.3% | 3.0 | 0.8% | 1.66 | 0.002 | 0.670 |
| K3 | `hand-insert-v3` | 1 | 30 | 46.7% | 3.0 | 30.0% | 2.13 | 0.021 | 0.730 |
| K3 | `hand-insert-v3` | 5 | 30 | 40.0% | 3.0 | 5.4% | 2.16 | 0.003 | 0.468 |
| K3 | `hand-insert-v3` | 20 | 30 | 50.0% | 3.0 | 1.4% | 2.15 | 0.003 | 0.526 |
| K5 | `pick-place-wall-v3` | 1 | 30 | 6.7% | 5.0 | 27.8% | 3.55 | 0.070 | 0.558 |
| K5 | `pick-place-wall-v3` | 5 | 30 | 60.0% | 5.0 | 5.3% | 3.02 | 0.008 | 0.512 |
| K5 | `pick-place-wall-v3` | 20 | 30 | 63.3% | 5.0 | 1.4% | 2.42 | 0.004 | 0.697 |
| K5 | `hand-insert-v3` | 1 | 30 | 50.0% | 5.0 | 50.0% | 2.82 | 0.033 | 0.824 |
| K5 | `hand-insert-v3` | 5 | 30 | 46.7% | 5.0 | 8.9% | 3.45 | 0.006 | 0.500 |
| K5 | `hand-insert-v3` | 20 | 30 | 43.3% | 5.0 | 2.3% | 3.31 | 0.004 | 0.527 |
| K10 | `pick-place-wall-v3` | 1 | 30 | 10.0% | 10.0 | 55.6% | 7.98 | 0.226 | 0.690 |
| K10 | `pick-place-wall-v3` | 5 | 30 | 60.0% | 10.0 | 10.6% | 5.76 | 0.016 | 0.522 |
| K10 | `pick-place-wall-v3` | 20 | 30 | 60.0% | 10.0 | 2.8% | 4.20 | 0.006 | 0.689 |
| K10 | `hand-insert-v3` | 1 | 30 | 26.7% | 10.0 | 100.0% | 5.93 | 0.065 | 0.890 |
| K10 | `hand-insert-v3` | 5 | 30 | 53.3% | 10.0 | 17.9% | 8.31 | 0.020 | 0.564 |
| K10 | `hand-insert-v3` | 20 | 30 | 43.3% | 10.0 | 4.5% | 5.10 | 0.006 | 0.544 |
| K20 | `pick-place-wall-v3` | 1 | 30 | 10.0% | 18.0 | 100.0% | 8.62 | 0.251 | 0.726 |
| K20 | `pick-place-wall-v3` | 5 | 30 | 20.0% | 20.0 | 21.3% | 15.02 | 0.056 | 0.608 |
| K20 | `pick-place-wall-v3` | 20 | 30 | 63.3% | 20.0 | 5.6% | 8.93 | 0.011 | 0.723 |
| K20 | `hand-insert-v3` | 1 | 30 | 26.7% | 10.0 | 100.0% | 5.87 | 0.063 | 0.892 |
| K20 | `hand-insert-v3` | 5 | 30 | 60.0% | 20.0 | 35.7% | 15.09 | 0.040 | 0.764 |
| K20 | `hand-insert-v3` | 20 | 30 | 46.7% | 20.0 | 9.0% | 14.12 | 0.014 | 0.596 |
| K50 | `pick-place-wall-v3` | 1 | 30 | 10.0% | 18.0 | 100.0% | 8.68 | 0.255 | 0.701 |
| K50 | `pick-place-wall-v3` | 5 | 30 | 13.3% | 50.0 | 53.2% | 34.75 | 0.170 | 0.737 |
| K50 | `pick-place-wall-v3` | 20 | 30 | 56.7% | 50.0 | 14.1% | 17.51 | 0.019 | 0.730 |
| K50 | `hand-insert-v3` | 1 | 30 | 26.7% | 10.0 | 100.0% | 5.78 | 0.064 | 0.886 |
| K50 | `hand-insert-v3` | 5 | 30 | 20.0% | 50.0 | 89.3% | 31.69 | 0.071 | 0.930 |
| K50 | `hand-insert-v3` | 20 | 30 | 53.3% | 50.0 | 22.5% | 36.11 | 0.033 | 0.730 |

Prefix rank is the selected memory's place in the cosine order. Rank 1 is the best prefix match. Cosine gap is the best prefix cosine minus the selected cosine. A large gap at a high shortlist fraction means direction reranking overrode the prefix.

## Retrieval diagnostics

Means are over replans in completed cells only.

| Method | N | Eligible windows | Shortlist | Fraction | Prefix rank | Selected cosine | Cosine gap | Direction | Disagreement | Switching | Retrieval ms | Planning ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K1 | 1 | 17.2 | 1.0 | 8.3% | 1.00 | 0.916 | 0.000 | 0.482 | 0.000 | 0.0% | 0.41 | 118.6 |
| K1 | 5 | 86.4 | 1.0 | 2.0% | 1.00 | 0.934 | 0.000 | 0.476 | 0.000 | 44.8% | 0.41 | 118.5 |
| K1 | 20 | 313.8 | 1.0 | 0.5% | 1.00 | 0.943 | 0.000 | 0.509 | 0.000 | 68.8% | 0.45 | 118.1 |
| K3 | 1 | 17.0 | 3.0 | 25.0% | 2.04 | 0.897 | 0.023 | 0.696 | 12.087 | 0.0% | 0.44 | 119.4 |
| K3 | 5 | 84.1 | 3.0 | 5.9% | 1.86 | 0.931 | 0.004 | 0.611 | 14.291 | 52.2% | 0.45 | 120.0 |
| K3 | 20 | 316.9 | 3.0 | 1.4% | 1.87 | 0.943 | 0.003 | 0.605 | 13.467 | 70.8% | 0.50 | 119.9 |
| K5 | 1 | 17.3 | 5.0 | 41.7% | 2.97 | 0.868 | 0.047 | 0.736 | 30.563 | 0.0% | 0.45 | 118.6 |
| K5 | 5 | 85.4 | 5.0 | 9.8% | 2.76 | 0.929 | 0.008 | 0.655 | 19.466 | 53.7% | 0.47 | 119.0 |
| K5 | 20 | 314.5 | 5.0 | 2.4% | 2.72 | 0.937 | 0.005 | 0.620 | 17.143 | 70.4% | 0.52 | 118.8 |
| K10 | 1 | 16.8 | 10.0 | 83.3% | 5.12 | 0.821 | 0.094 | 0.813 | 38.484 | 0.0% | 0.45 | 118.4 |
| K10 | 5 | 84.3 | 10.0 | 19.6% | 5.97 | 0.911 | 0.022 | 0.701 | 25.017 | 56.1% | 0.47 | 118.7 |
| K10 | 20 | 311.8 | 10.0 | 4.7% | 4.84 | 0.936 | 0.008 | 0.682 | 20.026 | 74.2% | 0.52 | 118.8 |
| K20 | 1 | 16.7 | 14.9 | 100.0% | 6.28 | 0.805 | 0.108 | 0.825 | 55.742 | 0.0% | 0.46 | 118.8 |
| K20 | 5 | 84.5 | 20.0 | 39.2% | 11.92 | 0.892 | 0.042 | 0.767 | 36.168 | 59.4% | 0.48 | 118.7 |
| K20 | 20 | 311.1 | 20.0 | 9.5% | 11.33 | 0.926 | 0.015 | 0.726 | 24.158 | 78.1% | 0.54 | 119.3 |
| K50 | 1 | 16.7 | 16.7 | 100.0% | 6.91 | 0.796 | 0.116 | 0.823 | — | 0.0% | 0.49 | 119.0 |
| K50 | 5 | 82.7 | 49.9 | 98.0% | 25.32 | 0.839 | 0.099 | 0.848 | — | 60.6% | 0.65 | 120.0 |
| K50 | 20 | 310.1 | 50.0 | 23.7% | 28.46 | 0.908 | 0.033 | 0.801 | — | 78.3% | 0.71 | 119.8 |

## Historical full-chunk EMA

This row is not a controlled shortlist comparison. Steering width and weight change with the retriever.

| Method | N=1 | N=5 | N=20 |
|---|---:|---:|---:|
| original_ema | 27.5% | 47.9% | 57.5% |

Stage B, the prior-budget matrix, and sequential acquisition have not been started. The retrieval configuration for those runs stays unfrozen until this screen finishes.
