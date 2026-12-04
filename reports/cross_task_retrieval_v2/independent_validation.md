# Independent validation

Fresh `online_eval[30:60]`, thirty episodes per diagnostic task, 240 episodes in total. These episodes were not used to choose the method. Episodes `[60:100]` remain unused. The task exponent is the fixed calibration value. Memory weight is the only steering change between arms.

`P` is the unsteered policy. `S_R1_50` is visual top-1 at memory weight 0.5. `I1` is top-50 direction reranking at weight 1.0. `S_I1_50` is the same reranking at weight 0.5, the development result of 56.2%. `S_OG_50` and `OG` are the global action-distance oracle at weights 0.5 and 1.0. Paired counts use `P` on the same seeds. The interval is a 2,000-draw task bootstrap.

| Method | Weight | Success | 95% interval | Rescued | Lost | McNemar p | Mean steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 0 | 48.8% | 43.3–54.2% | 0 | 0 |  | 294 |
| Top-1 | 0.5 | 51.7% | 46.3–57.1% | 30 | 23 | 0.410 | 279 |
| Direction top-50 | 1.0 | 52.5% | 46.7–58.3% | 33 | 24 | 0.289 | 278 |
| Direction top-50 | 0.5 | 57.1% | 51.3–62.9% | 29 | 9 | 0.00166 | 258 |
| Global oracle | 0.5 | 63.8% | 58.3–69.2% | 42 | 6 | 1.0e-7 | 231 |
| Global oracle | 1.0 | 71.3% | 66.3–76.3% | 71 | 17 | 5.2e-9 | 203 |

Direction reranking at weight 0.5 remains ahead of the matched baseline. The development screen was 56.2% against a 50.4% baseline, with 27 rescues, 13 losses, and p = 0.0385. On this slice the baseline is 48.8% and the same method is 57.1%, with fewer losses. The gain is not an artifact of the episodes used to select it.

The oracle gap remains. Full-weight global search reaches 71.3%, 14.2 points above the best realistic arm. Half weight leaves the oracle at 63.8%.

Plate-slide succeeds on all 30 episodes for every arm, so it adds no discordant pairs.

| Task | Base | Top-1 0.5 | Direction 1.0 | Direction 0.5 | Oracle 0.5 | Oracle 1.0 |
|---|---:|---:|---:|---:|---:|---:|
| stick-push | 9 | 8 | 13 | 10 | 11 | 19 |
| sweep-into | 9 | 14 | 14 | 15 | 12 | 14 |
| hand-insert | 12 | 25 | 17 | 20 | 21 | 28 |
| pick-place-wall | 5 | 10 | 12 | 7 | 17 | 22 |
| coffee-push | 21 | 19 | 18 | 22 | 26 | 27 |
| assembly | 14 | 9 | 10 | 17 | 19 | 23 |
| plate-slide | 30 | 30 | 30 | 30 | 30 | 30 |
| peg-insert-side | 17 | 9 | 12 | 16 | 17 | 8 |

Assembly is above its own baseline at direction weight 0.5 (17/30 versus 14/30) and rises further with the oracle. Peg-insert does not: direction weight 0.5 is 16/30 against a baseline of 17/30, and the full-weight global oracle falls to 8/30. Minimizing expert-action distance at full weight loses peg successes on this slice. Half-weight oracle stays at 17/30.

## Smoothness and latency

Smoothness values are macro-averages of episode summaries. The base arm does not apply a steering mask, so its mask-boundary entry is empty. Its planning time includes scripted-expert labels and, on the first four episodes of each task, extra full denoising. The other arms do not. Retrieval time is the comparable cost.

| Arm | RMS Δa | RMS Δ²a | Replan boundary | Mask boundary | Direction reversals | RMS accel | RMS jerk | Path length | Planning ms | Retrieval ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 0.285 | 0.431 | 0.497 |  | 0.030 | 6.33 | 331 | 0.870 | 177 | 0.1 |
| Top-1 0.5 | 0.298 | 0.442 | 0.578 | 0.182 | 0.034 | 6.73 | 357 | 0.934 | 122 | 4.6 |
| Direction 1.0 | 0.287 | 0.423 | 0.531 | 0.210 | 0.031 | 6.63 | 352 | 0.893 | 125 | 4.9 |
| Direction 0.5 | 0.280 | 0.414 | 0.480 | 0.162 | 0.027 | 6.79 | 362 | 0.855 | 125 | 4.9 |
| Oracle 0.5 | 0.300 | 0.442 | 0.551 | 0.257 | 0.033 | 6.96 | 358 | 0.833 | 140 | 22.1 |
| Oracle 1.0 | 0.330 | 0.481 | 0.642 | 0.380 | 0.037 | 7.56 | 374 | 0.941 | 140 | 22.2 |

Direction weight 0.5 is the smoothest realistic arm on the first-order action difference, the replan boundary, and direction reversals. Full-weight oracle steering is the roughest. Visual retrieval adds about 5 ms. Searching the full bank adds about 22 ms.
