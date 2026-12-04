# Oracle retrieval at a 20-step replan

The oracle chooses a stored cross-task chunk from the live simulator state and steers toward that chunk. It does not execute the expert. Its exponent is `clip(r / 1)`, the historical schedule. Realistic retrieval uses `clip(r / top-1 cosine)`. `A5b` repeats the 5-step top-1 arm with the oracle's exponent so retrieval quality is not confounded with steering strength.

| Arm | Macro | Bootstrap 95% | Rescued | Lost | McNemar p | Mean steps |
|---|---:|---:|---:|---:|---:|---:|
| B20 | 50.4% | 45.0%–55.8% | — | — | — | 288 |
| A3 | 36.3% | 31.2%–41.2% | 24 | 58 | 0.000222 | 342 |
| A5 | 40.4% | 35.8%–45.4% | 28 | 52 | 0.00968 | 325 |
| A5b | — | — | — | — | — | — |
| O1 | 75.0% | 70.0%–80.4% | 67 | 8 | 1.01e-12 | 186 |
| O2 | 68.3% | 63.7%–73.3% | 64 | 21 | 3.28e-06 | 211 |

| Task | B20 | A3 | A5 | O1 | O2 |
|---|---:|---:|---:|---:|---:|
| assembly-v3 | 18/30 | 7/30 | 1/30 | 21/30 | 23/30 |
| coffee-push-v3 | 22/30 | 11/30 | 15/30 | 22/30 | 24/30 |
| hand-insert-v3 | 11/30 | 14/30 | 20/30 | 25/30 | 26/30 |
| peg-insert-side-v3 | 15/30 | 0/30 | 5/30 | 19/30 | 7/30 |
| pick-place-wall-v3 | 10/30 | 9/30 | 11/30 | 26/30 | 29/30 |
| plate-slide-v3 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 |
| stick-push-v3 | 9/30 | 3/30 | 2/30 | 22/30 | 10/30 |
| sweep-into-v3 | 6/30 | 13/30 | 13/30 | 15/30 | 15/30 |

| Arm | Mean top-1 cosine | Mean exponent |
|---|---:|---:|
| A3 | 0.9457 | 0.5031 |
| A5 | 0.9446 | 0.5121 |
| A9 | 0.9449 | 0.5065 |
| O1 | — | 0.4978 |
| O2 | — | 0.4843 |
