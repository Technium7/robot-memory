# Exponent probe on the calibration scenes

Each of the 35 evaluation tasks was steered at half its prescribed exponent, at that exponent, and at double it. The scenes are the calibration set: 20 Meta-World resets with 3 noise seeds, 60 episodes. The base column is the unsteered rollout on those same episodes. The 100 held-out test scenes were not used, and the published exponents were not changed.

Half the prescribed exponent is the best of the three probes on 22 tasks and ties the prescribed value on faucet-close. The prescribed exponent is best on its own for peg-insert, reach-wall, and push-wall. Double is best on 8 tasks. Counting a tie as half a win, the shares are 22.5, 4, and 8.5.

| Base-rate band | Tasks | p | Base | Half | Prescribed | Double |
|---|---:|---|---:|---:|---:|---:|
| low | 12 | 0.033–0.233 | 0.118 | 0.464 | 0.368 | 0.240 |
| middle | 12 | 0.283–0.533 | 0.408 | 0.635 | 0.608 | 0.586 |
| high | 11 | 0.567–0.817 | 0.692 | 0.774 | 0.741 | 0.733 |

Rates are macro means, one task one vote. Below p = 0.25, half is well ahead of double. Pick-out-of-hole is the exception in that band: double reaches 34/60, half 22/60. Reach is the other exception: every probe is below its unsteered 14/60, and the least-bad probe is double at 8/60.

Across the middle and high bands the three probes sit close together, and half still has the highest mean. The current curve, which climbs from about 0.33 toward 2.3 as p increases, is stronger than these scenes support. A smaller exponent is the better default, including for tasks whose base rate is already high.

32 of 35 tasks beat their unsteered calibration rate at one or more probes. The three that do not are reach-v3, push-v3, and reach-wall-v3.

| Task | Base p | Base | Half | Prescribed | Double | Best |
|---|---:|---:|---:|---:|---:|---|
| `dial-turn-v3` | 0.033 | 2/60 | 17/60 | 14/60 | 5/60 | half |
| `handle-pull-side-v3` | 0.033 | 2/60 | 25/60 | 15/60 | 6/60 | half |
| `handle-pull-v3` | 0.050 | 3/60 | 25/60 | 10/60 | 3/60 | half |
| `lever-pull-v3` | 0.050 | 3/60 | 14/60 | 7/60 | 8/60 | half |
| `soccer-v3` | 0.050 | 3/60 | 17/60 | 10/60 | 4/60 | half |
| `pick-out-of-hole-v3` | 0.067 | 4/60 | 22/60 | 27/60 | 34/60 | double |
| `basketball-v3` | 0.083 | 5/60 | 36/60 | 35/60 | 13/60 | half |
| `shelf-place-v3` | 0.167 | 10/60 | 34/60 | 30/60 | 18/60 | half |
| `plate-slide-back-v3` | 0.200 | 12/60 | 60/60 | 56/60 | 47/60 | half |
| `pick-place-v3` | 0.217 | 13/60 | 29/60 | 19/60 | 10/60 | half |
| `reach-v3` | 0.233 | 14/60 | 4/60 | 7/60 | 8/60 | double |
| `stick-pull-v3` | 0.233 | 14/60 | 51/60 | 35/60 | 17/60 | half |
| `peg-insert-side-v3` | 0.283 | 17/60 | 32/60 | 34/60 | 30/60 | prescribed |
| `faucet-close-v3` | 0.317 | 19/60 | 60/60 | 60/60 | 52/60 | half, prescribed |
| `push-back-v3` | 0.333 | 20/60 | 27/60 | 29/60 | 33/60 | double |
| `pick-place-wall-v3` | 0.350 | 21/60 | 33/60 | 32/60 | 25/60 | half |
| `box-close-v3` | 0.383 | 23/60 | 39/60 | 36/60 | 38/60 | half |
| `hand-insert-v3` | 0.383 | 23/60 | 33/60 | 35/60 | 36/60 | double |
| `peg-unplug-side-v3` | 0.383 | 23/60 | 52/60 | 49/60 | 38/60 | half |
| `drawer-open-v3` | 0.400 | 24/60 | 29/60 | 27/60 | 27/60 | half |
| `window-open-v3` | 0.483 | 29/60 | 27/60 | 27/60 | 35/60 | double |
| `assembly-v3` | 0.517 | 31/60 | 39/60 | 43/60 | 46/60 | double |
| `coffee-pull-v3` | 0.533 | 32/60 | 38/60 | 33/60 | 32/60 | half |
| `hammer-v3` | 0.533 | 32/60 | 48/60 | 33/60 | 30/60 | half |
| `stick-push-v3` | 0.567 | 34/60 | 34/60 | 31/60 | 35/60 | double |
| `coffee-push-v3` | 0.617 | 37/60 | 56/60 | 52/60 | 47/60 | half |
| `push-v3` | 0.617 | 37/60 | 35/60 | 31/60 | 36/60 | double |
| `sweep-into-v3` | 0.617 | 37/60 | 49/60 | 44/60 | 46/60 | half |
| `reach-wall-v3` | 0.667 | 40/60 | 35/60 | 37/60 | 35/60 | prescribed |
| `door-lock-v3` | 0.683 | 41/60 | 50/60 | 49/60 | 48/60 | half |
| `sweep-v3` | 0.717 | 43/60 | 56/60 | 50/60 | 46/60 | half |
| `bin-picking-v3` | 0.733 | 44/60 | 46/60 | 47/60 | 47/60 | prescribed, double |
| `plate-slide-v3` | 0.783 | 47/60 | 50/60 | 49/60 | 46/60 | half |
| `push-wall-v3` | 0.800 | 48/60 | 49/60 | 50/60 | 49/60 | prescribed |
| `disassemble-v3` | 0.817 | 49/60 | 51/60 | 49/60 | 49/60 | half |
