# Current vs EMA-centered compressor

Shared bank: first 50 stored episodes from each of the 35 evaluation tasks.
Tasks: five highest / middle / lowest held-out base rates from the steering-strength study.
Schedules: default `steering_exponent(p_calibration)` and constant `t^0.5`.

## default

| Band | Task | Base | Current | EMA | Δ |
|---|---|---:|---:|---:|---:|
| best | push-wall | 78 | 79/100 | 82/100 | +3 |
| best | sweep | 63 | 86/100 | 86/100 | +0 |
| best | disassemble | 61 | 89/100 | 88/100 | -1 |
| best | reach-wall | 61 | 61/100 | 61/100 | +0 |
| best | door-lock | 60 | 75/100 | 73/100 | -2 |
| middle | sweep-into | 39 | 65/100 | 57/100 | -8 |
| middle | peg-insert-side | 37 | 38/100 | 36/100 | -2 |
| middle | coffee-pull | 35 | 45/100 | 51/100 | +6 |
| middle | assembly | 34 | 61/100 | 62/100 | +1 |
| middle | reach | 29 | 23/100 | 18/100 | -5 |
| worst | lever-pull | 4 | 12/100 | 9/100 | -3 |
| worst | pick-place | 4 | 19/100 | 23/100 | +4 |
| worst | dial-turn | 3 | 19/100 | 15/100 | -4 |
| worst | soccer | 2 | 25/100 | 29/100 | +4 |
| worst | handle-pull-side | 0 | 35/100 | 38/100 | +3 |

- best macro: current 0.78, EMA 0.78, Δ +0.00
- middle macro: current 0.46, EMA 0.45, Δ -0.02
- worst macro: current 0.22, EMA 0.23, Δ +0.01

## t^0.5

| Band | Task | Base | Current | EMA | Δ |
|---|---|---:|---:|---:|---:|
| best | push-wall | 78 | 85/100 | 83/100 | -2 |
| best | sweep | 63 | 91/100 | 92/100 | +1 |
| best | disassemble | 61 | 87/100 | 89/100 | +2 |
| best | reach-wall | 61 | 57/100 | 62/100 | +5 |
| best | door-lock | 60 | 76/100 | 80/100 | +4 |
| middle | sweep-into | 39 | 68/100 | 64/100 | -4 |
| middle | peg-insert-side | 37 | 37/100 | 33/100 | -4 |
| middle | coffee-pull | 35 | 46/100 | 57/100 | +11 |
| middle | assembly | 34 | 62/100 | 66/100 | +4 |
| middle | reach | 29 | 24/100 | 20/100 | -4 |
| worst | lever-pull | 4 | 10/100 | 11/100 | +1 |
| worst | pick-place | 4 | 16/100 | 14/100 | -2 |
| worst | dial-turn | 3 | 17/100 | 19/100 | +2 |
| worst | soccer | 2 | 14/100 | 21/100 | +7 |
| worst | handle-pull-side | 0 | 2/100 | 2/100 | +0 |

- best macro: current 0.79, EMA 0.81, Δ +0.02
- middle macro: current 0.47, EMA 0.48, Δ +0.01
- worst macro: current 0.12, EMA 0.13, Δ +0.02

