# Raw prefix versus EMA compressor with the evaluated task held out

Both arms retrieve top-1 from Xing's EMA shared bank (first 50 stored episodes of each of the 35 evaluation tasks)
with every memory of the evaluated task removed, so only other tasks' memories can steer. Test scenes are
`online_eval`, never stored in any bank. The exponent is Xing's `clip(r / b, 0.05, 2)` in both arms, with `r` the
published base success rate and `b` the EMA compressor's top-1 cosine, so steering strength matches and only the
retrieved chunk differs. Raw uses the L2-normalized 960-D pooled prefix (the compressor's input, uncentered).

Raw results are from `ema_conditions_raw/exclude_task_m50/` and may be partial: only episodes finished in both arms are
compared. `Compressor` is Xing's `ema_conditions/exclude_task_m50` on another GPU, so pairs are not bit-identical.
`Same task` is his same-task-only bank on the same episodes, for reference. `Borrowed from` is the share of
queries along the raw arm's rollouts whose top-1 came from each other task, for each key.

| Task | Base | Episodes | Compressor | Raw | Same task | Raw-only | Comp-only | McNemar p | Mean alpha | Keys agree | Borrowed from (raw key) | Borrowed from (compressor key) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| disassemble | 0.61 | 1 | 0.00 | 0.00 | 1.00 | 0 | 0 | 1.000 | 0.69 | 0% | assembly 50%, push-back 20% | assembly 90%, push-back 10% |
| push | 0.58 | 50 | 0.28 | 0.26 | 0.62 | 4 | 5 | 1.000 | 0.64 | 1% | push-back 34%, pick-place 19% | push-back 31%, disassemble 24% |
| coffee-push | 0.56 | 40 | 0.03 | 0.00 | 0.78 | 0 | 1 | 1.000 | 0.63 | 3% | coffee-pull 97%, peg-insert-side 2% | coffee-pull 82%, stick-pull 18% |
| push-back | 0.49 | 100 | 0.03 | 0.00 | 0.55 | 0 | 3 | 0.250 | 0.61 | 0% | sweep 39%, disassemble 18% | hand-insert 28%, push 24% |
| sweep-into | 0.39 | 100 | 0.25 | 0.56 | 0.66 | 38 | 7 | 0.000 | 0.48 | 15% | hand-insert 74%, stick-pull 16% | sweep 44%, push-back 24% |
| peg-insert-side | 0.37 | 70 | 0.00 | 0.00 | 0.36 | 0 | 0 | 1.000 | 0.47 | 3% | coffee-push 30%, basketball 14% | bin-picking 53%, basketball 37% |
| assembly | 0.34 | 54 | 0.00 | 0.00 | 0.69 | 0 | 0 | 1.000 | 0.35 | 38% | disassemble 100% | disassemble 100% |
| reach | 0.29 | 20 | 0.20 | 0.25 | 0.25 | 2 | 1 | 1.000 | 0.30 | 11% | reach-wall 79%, push 18% | reach-wall 98%, push 1% |
| faucet-close | 0.28 | 100 | 0.11 | 0.26 | 0.94 | 23 | 8 | 0.011 | 0.45 | 0% | push 64%, disassemble 23% | window-open 93%, box-close 5% |
| hand-insert | 0.15 | 100 | 0.31 | 0.16 | 0.32 | 9 | 24 | 0.014 | 0.17 | 1% | sweep 43%, sweep-into 39% | push-back 55%, push 37% |
| pick-out-of-hole | 0.14 | 100 | 0.00 | 0.00 | 0.18 | 0 | 0 | 1.000 | 0.19 | 0% | reach 41%, reach-wall 18% | reach 49%, reach-wall 15% |
| pick-place-wall | 0.12 | 100 | 0.14 | 0.29 | 0.58 | 24 | 9 | 0.014 | 0.14 | 0% | reach-wall 36%, pick-place 30% | pick-place 42%, push-wall 26% |
| basketball | 0.11 | 100 | 0.00 | 0.00 | 0.26 | 0 | 0 | 1.000 | 0.15 | 2% | peg-insert-side 68%, coffee-push 6% | peg-insert-side 90%, peg-unplug-side 6% |
| handle-pull | 0.09 | 100 | 0.00 | 0.00 | 0.32 | 0 | 0 | 1.000 | 0.13 | 0% | sweep 39%, door-lock 33% | door-lock 49%, push-back 22% |
| stick-push | 0.08 | 100 | 0.30 | 0.50 | 0.94 | 36 | 16 | 0.008 | 0.09 | 2% | stick-pull 98%, peg-insert-side 1% | stick-pull 93%, sweep 6% |
| stick-pull | 0.06 | 90 | 0.00 | 0.03 | 0.51 | 3 | 0 | 0.250 | 0.08 | 3% | stick-push 77%, push-back 9% | stick-push 93%, sweep 5% |
| lever-pull | 0.04 | 100 | 0.00 | 0.02 | 0.09 | 2 | 0 | 0.500 | 0.06 | 0% | stick-pull 24%, stick-push 18% | soccer 42%, shelf-place 33% |
| dial-turn | 0.03 | 100 | 0.04 | 0.04 | 0.17 | 3 | 3 | 1.000 | 0.05 | 0% | disassemble 26%, pick-place 23% | disassemble 74%, push-back 14% |
| soccer | 0.02 | 100 | 0.00 | 0.04 | 0.26 | 4 | 0 | 0.125 | 0.05 | 0% | dial-turn 72%, peg-insert-side 6% | window-open 70%, lever-pull 16% |
| handle-pull-side | 0.00 | 100 | 0.00 | 0.00 | 0.40 | 0 | 0 | 1.000 | 0.05 | 1% | push-wall 73%, sweep 16% | push-wall 60%, sweep 20% |

Over 20 tasks (1625 paired episodes), each task weighted equally:

| | Base | Compressor | Raw | Same task |
|---|---:|---:|---:|---:|
| Macro success | 0.237 | 0.084 | 0.121 | 0.493 |
| Tasks below base | | 15 | 13 | |

Raw-only wins 148, compressor-only wins 77, pooled McNemar p = 2.55e-06 (treats episodes as independent, so optimistic).

Tasks not yet run for raw: plate-slide, drawer-open, bin-picking, sweep, window-open, door-lock, reach-wall, push-wall, box-close, hammer, shelf-place, coffee-pull, peg-unplug-side, plate-slide-back, pick-place.
