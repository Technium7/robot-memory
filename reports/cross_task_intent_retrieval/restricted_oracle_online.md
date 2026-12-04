# Restricted oracle and intention retrieval

Development screen: eight tasks, the existing 30 `online_eval` episodes, replan 20, steering prefix 5. The frozen SmolVLA is unchanged. Every new arm uses the task base rate as a fixed exponent, `clip(r, 0.05, 4)`, with no dependence on retrieval cosine. B and OG are the published unsteered and five-step global-oracle runs on the same seeds.

| Arm | Macro | Bootstrap 95% | Rescued | Lost | McNemar p | Mean steps | Episodes |
|---|---:|---:|---:|---:|---:|---:|---:|
| B | 50.4% | 45.0%–55.8% | 0 | 0 | 1 | 288 | 240 |
| R1 | 41.2% | 36.7%–46.2% | 30 | 52 | 0.0198 | 321 | 240 |
| R3 | 45.0% | 40.4%–50.4% | 36 | 49 | 0.193 | 306 | 240 |
| O3 | 41.2% | 36.7%–45.8% | 32 | 54 | 0.023 | 324 | 240 |
| O10 | 47.1% | 42.5%–51.7% | 41 | 49 | 0.461 | 300 | 240 |
| O20 | 49.2% | 44.6%–53.8% | 45 | 48 | 0.836 | 290 | 240 |
| O50 | 54.2% | 50.0%–58.3% | 51 | 42 | 0.407 | 268 | 240 |
| OG | 75.0% | 70.0%–80.4% | 67 | 8 | 1.01e-12 | 186 | 240 |
| P | 49.6% | 44.2%–55.0% | 2 | 4 | 0.688 | 291 | 240 |
| I1 | 54.2% | 48.3%–60.0% | 38 | 29 | 0.328 | 270 | 240 |
| I2 | 50.8% | 45.4%–56.7% | 35 | 34 | 1 | 284 | 240 |
| I3 | 45.4% | 40.4%–50.8% | 32 | 44 | 0.207 | 306 | 240 |
| I4 | 49.6% | 44.2%–54.6% | 45 | 47 | 0.917 | 288 | 240 |
| I5 | 51.2% | 45.8%–56.7% | 45 | 43 | 0.915 | 281 | 240 |
| S_I1_25 | 54.6% | 48.8%–60.4% | 18 | 8 | 0.0755 | 272 | 240 |
| S_I1_50 | 56.2% | 50.4%–62.5% | 27 | 13 | 0.0385 | 263 | 240 |
| S_I1_75 | 56.2% | 50.8%–62.1% | 33 | 19 | 0.0704 | 263 | 240 |
| S_OG_50 | 67.5% | 62.1%–72.9% | 47 | 6 | 5.81e-09 | 216 | 240 |

## Per task

| Task | B | R1 | R3 | O3 | O10 | O20 | O50 | OG |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stick-push-v3 | 9/30 | 3/30 | 11/30 | 4/30 | 10/30 | 13/30 | 22/30 | 22/30 |
| sweep-into-v3 | 6/30 | 13/30 | 16/30 | 9/30 | 12/30 | 12/30 | 11/30 | 15/30 |
| hand-insert-v3 | 11/30 | 20/30 | 18/30 | 19/30 | 21/30 | 21/30 | 22/30 | 25/30 |
| pick-place-wall-v3 | 10/30 | 11/30 | 14/30 | 20/30 | 23/30 | 26/30 | 28/30 | 26/30 |
| coffee-push-v3 | 22/30 | 16/30 | 19/30 | 17/30 | 17/30 | 16/30 | 17/30 | 22/30 |
| assembly-v3 | 18/30 | 2/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/30 | 21/30 |
| plate-slide-v3 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 |
| peg-insert-side-v3 | 15/30 | 4/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/30 | 19/30 |

### Intention reranking

Candidate set size is 50. I1 is direction, I2 is five-step L2, I3 adds cosine to L2, I4 is a score-softmax blend of the three best L2 candidates, and I5 is that blend with abstention. P is the corrected unsteered probe.

| Task | B | P | I1 | I2 | I3 | I4 | I5 | O50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stick-push-v3 | 9/30 | 10/30 | 12/30 | 11/30 | 5/30 | 11/30 | 10/30 | 22/30 |
| sweep-into-v3 | 6/30 | 6/30 | 12/30 | 12/30 | 11/30 | 15/30 | 15/30 | 11/30 |
| hand-insert-v3 | 11/30 | 10/30 | 17/30 | 18/30 | 19/30 | 20/30 | 21/30 | 22/30 |
| pick-place-wall-v3 | 10/30 | 10/30 | 18/30 | 18/30 | 18/30 | 22/30 | 22/30 | 28/30 |
| coffee-push-v3 | 22/30 | 21/30 | 18/30 | 18/30 | 18/30 | 15/30 | 16/30 | 17/30 |
| assembly-v3 | 18/30 | 18/30 | 12/30 | 8/30 | 3/30 | 1/30 | 2/30 | 0/30 |
| plate-slide-v3 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 |
| peg-insert-side-v3 | 15/30 | 14/30 | 11/30 | 7/30 | 5/30 | 5/30 | 7/30 | 0/30 |

## Retrieval on the executed replans

Each episode contributes the mean of its replans, so a long failure does not outvote a short success. Distance is five-step DTW on the live expert prefix at the replan state, not on demonstration windows. Recovery is `(d_top1 - d_selected) / d_top1` against the compressor's top-1 inside that same shortlist. It is not the offline recovery against the global oracle.

| Arm | Episodes | DTW | Top-1 DTW | Recovery | Selected rank | Expert rejected |
|---|---:|---:|---:|---:|---:|---:|
| R1 | 240 | — | — | — | — | 0/3894 |
| R3 | 240 | — | — | — | — | 0/3712 |
| O3 | 240 | 2.090 | 2.164 | 0.072 | 1.7 | 0/3924 |
| O10 | 240 | 1.955 | 2.069 | 0.129 | 4.2 | 0/3642 |
| O20 | 240 | 1.893 | 2.033 | 0.167 | 7.9 | 0/3536 |
| O50 | 240 | 1.769 | 1.924 | 0.206 | 19.0 | 0/3275 |

## Motion smoothness

Values are unweighted means of episode-level summaries.

| Arm | RMS Δa | RMS Δ²a | Replan boundary | Mask boundary | Direction reversals | RMS accel | RMS jerk | Path length |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B | 0.285 | 0.428 | 0.492 | — | 0.029 | 6.435 | 334.782 | 0.882 |
| OG | 0.324 | 0.470 | 0.609 | 0.368 | 0.035 | 7.491 | 375.695 | 0.821 |
| R1 | 0.319 | 0.469 | 0.676 | 0.283 | 0.045 | 6.937 | 381.177 | 1.054 |
| R3 | 0.348 | 0.506 | 0.845 | 0.516 | 0.042 | 7.661 | 415.627 | 1.104 |
| O3 | 0.356 | 0.515 | 0.889 | 0.561 | 0.046 | 7.394 | 377.094 | 1.131 |
| O10 | 0.354 | 0.510 | 0.855 | 0.541 | 0.044 | 7.448 | 379.251 | 1.105 |
| O20 | 0.349 | 0.505 | 0.829 | 0.527 | 0.042 | 7.399 | 369.795 | 1.080 |
| O50 | 0.347 | 0.502 | 0.802 | 0.528 | 0.041 | 7.452 | 371.269 | 1.035 |

## Phase I decision

Oracle selection inside the top 50 does not approach the global oracle. The eight-task macro is 54.2% against 50.4% unsteered and 75.0% global oracle. The paired test against the unsteered run is not a positive transfer result.

The shortlist is task-dependent. On stick-push the top-50 oracle matches the global oracle at 22/30, and on pick-place-wall the top-20 oracle already matches it at 26/30. Hand-insert's realistic top-1 reaches 20/30 against a global oracle of 25/30. Assembly and peg-insert-side stay at 0/30 inside every shortlist through 50, while the global oracle reaches 21/30 and 19/30 and the unsteered policy reaches 18/30 and 15/30. Coffee-push's global oracle only ties the unsteered policy, and every restricted shortlist loses successes.

Candidate generation is the blocker on the tasks that miss the oracle (assembly-v3, peg-insert-side-v3). Reranking can matter where the shortlist already contains a successful memory, which is why the intention screen uses a 50-candidate set. It cannot create the assembly or peg memories that the cosine list never proposes.


