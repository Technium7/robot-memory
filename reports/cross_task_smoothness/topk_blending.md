# Top-3 action blending

Top-3 uniform and cosine-weighted blends use one denoising pass. The steering exponent stays the top-1 cosine, so a change in success is not a change in steering strength. Temperature starts at 0.05. Consensus drops candidates whose net command-space displacement has cosine below 0.5 with the top candidate, then renormalizes the remaining softmax weights. A stationary candidate is left out rather than treated as compatible.

| Arm | Macro | Bootstrap 95% | Rescued | Lost | McNemar p | Mean steps |
|---|---:|---:|---:|---:|---:|---:|
| B20 | 50.4% | 45.0%–55.8% | — | — | — | 288 |
| A5 | 40.4% | 35.8%–45.4% | 28 | 52 | 0.00968 | 325 |
| A8 | 46.2% | 41.2%–51.7% | 36 | 46 | 0.32 | 301 |
| A9 | 46.2% | 41.2%–51.7% | 33 | 43 | 0.302 | 301 |
| A10 | — | — | — | — | — | — |
| A11 | — | — | — | — | — | — |

| Task | B20 | A5 | A8 | A9 |
|---|---:|---:|---:|---:|
| assembly-v3 | 18/30 | 1/30 | 3/30 | 3/30 |
| coffee-push-v3 | 22/30 | 15/30 | 17/30 | 16/30 |
| hand-insert-v3 | 11/30 | 20/30 | 18/30 | 18/30 |
| peg-insert-side-v3 | 15/30 | 5/30 | 5/30 | 6/30 |
| pick-place-wall-v3 | 10/30 | 11/30 | 13/30 | 13/30 |
| plate-slide-v3 | 30/30 | 30/30 | 30/30 | 30/30 |
| stick-push-v3 | 9/30 | 2/30 | 11/30 | 11/30 |
| sweep-into-v3 | 6/30 | 13/30 | 14/30 | 14/30 |

| Arm | Variance | Effective candidates | Rejected | Task switch | Episode switch | Index Jaccard | Plan change |
|---|---:|---:|---:|---:|---:|---:|---:|
| A5 | 0 | 1 | 0 | 0.4357 | 0.7335 | 0.2125 | 0.7413 |
| A8 | 0.5037 | 3 | 0 | 0.4702 | 0.7484 | 0.1949 | 0.7364 |
| A9 | 0.5032 | 2.993 | 0 | 0.4744 | 0.7571 | 0.189 | 0.737 |
