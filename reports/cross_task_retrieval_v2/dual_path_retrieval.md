# Retrieval v2 offline coverage

Expert windows, two per memory episode. The action path ranks stored five-step displacements by the expert prefix itself, so it is a ceiling for a perfect intention. DTW is the normalized five-step distance on the four normalized command channels, the same definition as the online restricted oracle.

## Action units

On 2000 stored prefixes, the fraction of XYZ commands outside [-1, 1] before clipping is 0.1849. Clipping and renormalizing them changes five-step DTW by mean 0.299616 and max 2.348155. The two DTW implementations differ by at most 0.000e+00. The 99th percentile absolute XYZ command is 4.293.

Both offline and online retrieval compare these pre-clip normalized commands. Clipping is an environment execution step, and the round-trip above shows that post-clip distances are not interchangeable with the DTW used for retrieval. A larger live-state DTW is therefore not evidence that the two DTW codes use different units.

Mean recovery is unstable when the visual top-1 is already near the oracle: the ratio denominator is tiny, and an incompatible action candidate produces a large negative value. The median is the recovery number to read. Plate-slide is the main source of those outliers.

| Method | DTW | Median recovery | Exact recall | Near oracle | Unique | Overlap |
|---|---:|---:|---:|---:|---:|---:|
| visual_50 | 0.374 | 0.758 | 0.142 | 0.362 |  |  |
| visual_100 | 0.328 | 0.847 | 0.236 | 0.450 |  |  |
| visual_200 | 0.295 | 0.921 | 0.355 | 0.529 |  |  |
| visual_500 | 0.262 | 1.000 | 0.471 | 0.624 |  |  |
| visual_1000 | 0.240 | 1.000 | 0.609 | 0.765 |  |  |
| visual_2000 | 0.227 | 1.000 | 0.675 | 0.844 |  |  |
| visual_5000 | 0.218 | 1.000 | 0.806 | 0.955 |  |  |
| action_50 | 0.520 | 0.750 | 0.297 | 0.409 |  |  |
| action_100 | 0.457 | 0.912 | 0.366 | 0.495 |  |  |
| union_25_25 | 0.304 | 0.862 | 0.256 | 0.482 | 49.7 | 0.006 |
| union_50_50 | 0.277 | 0.974 | 0.371 | 0.600 | 99.1 | 0.009 |
| union_50_100 | 0.265 | 0.993 | 0.426 | 0.652 | 148.1 | 0.014 |
| union_100_100 | 0.251 | 1.000 | 0.480 | 0.703 | 196.8 | 0.018 |

Global oracle DTW: 0.210. Visual top-50 matches the previous centered-EMA coverage (DTW 0.374, mean recovery 0.638, near-oracle 0.362).

The action and visual sets barely overlap. A 25+25 union stays near 50 distinct candidates and has lower DTW than visual top-50. A 50+50 union stays near 100 distinct candidates and has lower DTW than visual top-200. On these expert windows the action path adds memories the visual shortlist does not contain.

Action-only retrieval is not a replacement. It is worse than visual top-50 on 415 of 800 queries. Plate-slide prefers the action candidate on 0 of 100 windows: the visual top-1 is already close to the oracle, and a direction match pulls in a large incompatible motion. Assembly prefers the action candidate on 72 of 100 windows. Visual top-50 is near the oracle on 0 of those assembly windows.

## Per-task five-step DTW

| Task | Median rank | Visual 50 | Action 50 | Union 50+50 | Visual 200 | Global |
|---|---:|---:|---:|---:|---:|---:|
| stick-push-v3 | 122 | 0.209 | 0.242 | 0.172 | 0.149 | 0.108 |
| sweep-into-v3 | 3052 | 0.690 | 0.932 | 0.542 | 0.592 | 0.435 |
| hand-insert-v3 | 196 | 0.131 | 0.164 | 0.083 | 0.091 | 0.068 |
| pick-place-wall-v3 | 386 | 0.148 | 0.173 | 0.134 | 0.127 | 0.106 |
| coffee-push-v3 | 343 | 0.255 | 0.518 | 0.228 | 0.239 | 0.207 |
| assembly-v3 | 2292 | 0.391 | 0.269 | 0.172 | 0.282 | 0.143 |
| plate-slide-v3 | 5441 | 0.185 | 0.940 | 0.185 | 0.182 | 0.135 |
| peg-insert-side-v3 | 140 | 0.987 | 0.925 | 0.700 | 0.696 | 0.478 |

