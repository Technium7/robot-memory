# Oracle candidate coverage

Memory-held-out expert windows from the shared 50-episode bank, two windows per episode.
The candidate set is the current cross-task EMA compressor, with the same mean centering used at retrieval.
The selected memory minimizes five-step DTW inside that set. The global column is the minimum over every other task.
Normalized recovery is `(d_top1 - d_oracle@M) / (d_top1 - d_global)`. A zero denominator is counted separately and is not divided.
A near-oracle candidate is within 0.02 absolute DTW or 10% of the global distance, whichever allowance is larger.
Signal reranking below uses the expert prefix as a privileged stand-in for the VLA intention. It is an upper bound, not an online result.
Standardizers and the calibrated weights are fit on the first 80% of bank episodes per task. The signal table is the remaining episodes.

Global oracle DTW, macro across tasks: 0.210.
Cosine rank of that oracle memory: mean 3093.7, quantiles 34.9 / 518.5 / 6648.2.

| M | DTW | Per-step L2 | XYZ displacement | Direction | Gripper | Physical XYZ (m) | Recovery | Exact recall | Tie recall | Near oracle |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.665 | 0.673 | 3.111 | 0.655 | 0.064 | 0.0360 | 0.014 | 0.004 | 0.014 | 0.045 |
| 3 | 0.540 | 0.549 | 2.505 | 0.729 | 0.059 | 0.0316 | 0.231 | 0.008 | 0.028 | 0.096 |
| 5 | 0.502 | 0.510 | 2.305 | 0.747 | 0.060 | 0.0301 | 0.293 | 0.014 | 0.036 | 0.115 |
| 10 | 0.459 | 0.468 | 2.086 | 0.788 | 0.061 | 0.0272 | 0.395 | 0.034 | 0.058 | 0.164 |
| 20 | 0.421 | 0.433 | 1.921 | 0.817 | 0.060 | 0.0252 | 0.508 | 0.065 | 0.089 | 0.241 |
| 50 | 0.374 | 0.393 | 1.736 | 0.847 | 0.054 | 0.0226 | 0.638 | 0.143 | 0.166 | 0.362 |
| 100 | 0.328 | 0.351 | 1.554 | 0.879 | 0.046 | 0.0206 | 0.731 | 0.236 | 0.261 | 0.450 |

## Per-task DTW

| Task | M=1 | M=3 | M=5 | M=10 | M=20 | M=50 | M=100 | Global |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stick-push-v3 | 0.412 | 0.278 | 0.260 | 0.240 | 0.227 | 0.209 | 0.190 | 0.108 |
| sweep-into-v3 | 1.071 | 0.973 | 0.934 | 0.810 | 0.755 | 0.690 | 0.619 | 0.435 |
| hand-insert-v3 | 0.322 | 0.277 | 0.264 | 0.235 | 0.187 | 0.131 | 0.110 | 0.068 |
| pick-place-wall-v3 | 0.333 | 0.228 | 0.209 | 0.188 | 0.165 | 0.148 | 0.135 | 0.106 |
| coffee-push-v3 | 0.447 | 0.358 | 0.334 | 0.300 | 0.273 | 0.255 | 0.247 | 0.207 |
| assembly-v3 | 0.465 | 0.452 | 0.450 | 0.443 | 0.428 | 0.391 | 0.333 | 0.143 |
| plate-slide-v3 | 0.213 | 0.208 | 0.207 | 0.199 | 0.191 | 0.185 | 0.183 | 0.135 |
| peg-insert-side-v3 | 2.055 | 1.547 | 1.356 | 1.259 | 1.139 | 0.987 | 0.810 | 0.478 |

## Privileged signal reranking inside the top 20

| Signal | Held-out recovery | Held-out DTW |
|---|---:|---:|
| cosine | 0.019 | 0.670 |
| direction | -0.128 | 0.552 |
| l2 | 0.469 | 0.459 |
| cosine_direction | 0.045 | 0.561 |
| cosine_l2 | 0.137 | 0.544 |
| cosine_direction_displacement | 0.285 | 0.501 |
| calibrated | 0.321 | 0.484 |

Calibrated weights from the training episodes: `{"l2": 2.0, "direction": 2.0, "displacement": 1.0}`.
Calibration recovery of those weights: 0.385.

## Reading

The global five-step DTW is 0.210, the same macro as the published cross-task oracle at this horizon. The cosine top-1 is at 0.665. That gap is the retrieval error this measurement is about.

The exact oracle memory is usually far down the list. Its cosine rank has median 519 and 90th percentile 6648. Exact recall is 6.5% at 20 candidates, 14.3% at 50, and 23.6% at 100. A near match, within 0.02 DTW or 10% of the oracle distance, is present for 24.1% of queries at 20 candidates and 36.2% at 50.

The best candidate in the shortlist still closes part of the distance gap, because several memories can be closer than the top-1 without being the unique oracle. Recovery is 0.51 at 20, 0.64 at 50, and 0.73 at 100. The corresponding DTW values are 0.421, 0.374, and 0.328, against 0.210 for the global oracle. Top-50 retrieval therefore remains well above the oracle distance. On this evidence the current compressor's shortlist is not a sufficient candidate generator, and a better key is justified. The online restricted-oracle screen is still required, because a partial distance improvement can raise success before the distance itself matches the oracle.

Privileged reranking, where the query action is the expert prefix rather than the VLA intention, shows that time-aligned L2 inside the top 20 reaches DTW 0.459. Direction alone reaches 0.552. The unit-weight combinations do not beat L2. Weights chosen on the calibration episodes to maximize recovery do not beat L2 on the held-out episodes either, so the online intention screen should treat five-step L2 as the strongest non-oracle signal and should not trust the fitted weight vector until it wins on a split that did not choose it.

These bank measurements do not say whether steering with the restricted oracle raises success.

