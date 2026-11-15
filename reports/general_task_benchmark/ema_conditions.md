# EMA compressor conditions

EMA-centered compressor, top-1 retrieval, flow weight 1.
Default exponent: `p = clip(r / beta, 0.05, 2)` with `r` the published base success rate and `beta` the retrieval cosine.
Constant strength: `gamma(t) = t^0.5` on the shared 50-episode bank.
Other-task and same-task memories are filters of that 50-episode bank.
The 300-episode bank pools the first 300 stored episodes of every evaluation task.

| Task | Base | Default m50 | t^0.5 | Other tasks | Same task | Default m300 |
|---|---:|---:|---:|---:|---:|---:|
| hand-insert | 15 | 33/100 | 40/100 | 31/100 | 32/100 | 53/100 |
| plate-slide | 47 | 94/100 | 93/100 | 50/100 | 96/100 | 96/100 |
| stick-push | 8 | 94/100 | 19/100 | 30/100 | 94/100 | 98/100 |
| sweep-into | 39 | 64/100 | 64/100 | 25/100 | 66/100 | 91/100 |
| drawer-open | 54 | 68/100 | 66/100 | 17/100 | 66/100 | 61/100 |
| bin-picking | 53 | 76/100 | 71/100 | 0/100 | 76/100 | 90/100 |
| coffee-push | 56 | 80/100 | 86/100 | 2/100 | 79/100 | 83/100 |
| disassemble | 61 | 88/100 | 89/100 | 0/100 | 88/100 | 90/100 |
| push | 58 | 61/100 | 59/100 | 27/100 | 54/100 | 59/100 |
| sweep | 63 | 92/100 | 92/100 | 9/100 | 92/100 | 94/100 |
| window-open | 46 | 47/100 | 48/100 | 43/100 | 47/100 | 48/100 |
| assembly | 34 | 62/100 | 66/100 | 0/100 | 63/100 | 69/100 |
| door-lock | 60 | 84/100 | 80/100 | 9/100 | 85/100 | 80/100 |
| reach-wall | 61 | 61/100 | 62/100 | 49/100 | 62/100 | 61/100 |
| push-back | 49 | 57/100 | 59/100 | 3/100 | 55/100 | 54/100 |
| push-wall | 78 | 83/100 | 83/100 | 58/100 | 83/100 | 93/100 |
| box-close | 44 | 52/100 | 52/100 | 1/100 | 49/100 | 59/100 |
| handle-pull | 9 | 34/100 | 20/100 | 0/100 | 32/100 | 55/100 |
| peg-insert-side | 37 | 35/100 | 33/100 | 0/100 | 34/100 | 48/100 |
| stick-pull | 6 | 52/100 | 26/100 | 0/100 | 51/100 | 84/100 |
| basketball | 11 | 26/100 | 34/100 | 0/100 | 26/100 | 68/100 |
| dial-turn | 3 | 16/100 | 19/100 | 4/100 | 17/100 | 16/100 |
| faucet-close | 28 | 93/100 | 90/100 | 11/100 | 94/100 | 98/100 |
| hammer | 47 | 67/100 | 65/100 | 6/100 | 66/100 | 79/100 |
| shelf-place | 21 | 26/100 | 21/100 | 7/100 | 27/100 | 46/100 |
| coffee-pull | 35 | 55/100 | 57/100 | 2/100 | 54/100 | 55/100 |
| peg-unplug-side | 42 | 72/100 | 69/100 | 29/100 | 71/100 | 77/100 |
| pick-place-wall | 12 | 62/100 | 39/100 | 14/100 | 58/100 | 52/100 |
| plate-slide-back | 13 | 94/100 | 83/100 | 0/100 | 95/100 | 98/100 |
| handle-pull-side | 0 | 38/100 | 2/100 | 0/100 | 40/100 | 52/100 |
| pick-out-of-hole | 14 | 19/100 | 38/100 | 0/100 | 18/100 | 19/100 |
| soccer | 2 | 29/100 | 21/100 | 0/100 | 26/100 | 34/100 |
| lever-pull | 4 | 8/100 | 11/100 | 0/100 | 9/100 | 13/100 |
| pick-place | 4 | 18/100 | 14/100 | 4/100 | 20/100 | 31/100 |
| reach | 29 | 17/100 | 20/100 | 24/100 | 16/100 | 23/100 |

- default m50 macro: 0.56
- t^0.5 m50 macro: 0.51
- other tasks m50 macro: 0.13
- same task m50 macro: 0.55
- default m300 macro: 0.64
