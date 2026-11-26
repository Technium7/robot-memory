# Shorter steering prefixes

Replanning every 20 steps with a 10-step prefix steers half of the executed positions. The replan-50 result that beat the frozen VLA steered only a fifth of them. This comparison keeps the original exponent, `p = clip(r / top-1 cosine)`, and changes only the prefix.

| Arm | Macro | Bootstrap 95% | Rescued | Lost | McNemar p | Mean steps |
|---|---:|---:|---:|---:|---:|---:|
| B20 | 50.4% | 45.0%–55.8% | — | — | — | 288 |
| A3 | 36.3% | 31.2%–41.2% | 24 | 58 | 0.000222 | 342 |
| A5 | 40.4% | 35.8%–45.4% | 28 | 52 | 0.00968 | 325 |
| A6 | 45.8% | 40.8%–50.8% | 32 | 43 | 0.248 | 303 |
| A7 | — | — | — | — | — | — |

| Task | B20 | A3 | A5 | A6 |
|---|---:|---:|---:|---:|
| assembly-v3 | 18/30 | 7/30 | 1/30 | 2/30 |
| coffee-push-v3 | 22/30 | 11/30 | 15/30 | 19/30 |
| hand-insert-v3 | 11/30 | 14/30 | 20/30 | 19/30 |
| peg-insert-side-v3 | 15/30 | 0/30 | 5/30 | 6/30 |
| pick-place-wall-v3 | 10/30 | 9/30 | 11/30 | 15/30 |
| plate-slide-v3 | 30/30 | 30/30 | 30/30 | 30/30 |
| stick-push-v3 | 9/30 | 3/30 | 2/30 | 6/30 |
| sweep-into-v3 | 6/30 | 13/30 | 13/30 | 13/30 |
