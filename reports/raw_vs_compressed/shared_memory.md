# Raw prefix versus compressor on the shared 50 x 35 bank

Same 21 tasks, bank, seeds, and exponent rule as Xing's `shared_memory_m50` run (`scripts/eval_shared_memory.py`).
The bank is the first 50 stored episodes of each of the 35 evaluation tasks (1,750 episodes), with no task filter.
At every replanning step both keys are computed from the same observation. The exponent always comes from
`steering_exponent(p_calibration, compressor top-1 cosine)`, so the arms share alpha and differ only in which chunk steers.

Both arms were run on this machine. `Xing` is his published compressed run on another GPU, for reference only:
a rerun of the compressed arm matches it closely but not bit for bit, so it is not the paired comparison.

`Same task (steering pick)` is the share of steering retrievals from the task being solved, averaged per episode, as Xing's
`fraction_same_task`. `Same task, comp key` and `raw key` pool every query from both arms' rollouts, with both keys scored
at each query. `Keys agree` is the share of queries where both keys pick the same bank row (same episode in brackets).

| Task | Group | p | Episodes | Xing | Compressed | Raw | Raw − comp | Raw-only | Comp-only | McNemar p | Same task (steering pick): Xing / comp / raw | Same task, comp key | Same task, raw key | Keys agree | Mean alpha (comp / raw arm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| dial-turn-v3 | low | 0.03 | 100 | 17 | 19 | 23 | +4 | 10 | 6 | 0.454 | 96% / 97% / 98% | 95% | 98% | 21% (31%) | 0.150 / 0.150 |
| handle-pull-side-v3 | low | 0.03 | 100 | 27 | 27 | 20 | -7 | 10 | 17 | 0.248 | 92% / 92% / 100% | 87% | 99% | 16% (19%) | 0.150 / 0.150 |
| handle-pull-v3 | low | 0.05 | 100 | 31 | 35 | 44 | +9 | 23 | 14 | 0.188 | 87% / 87% / 92% | 82% | 90% | 22% (27%) | 0.150 / 0.150 |
| lever-pull-v3 | low | 0.05 | 100 | 11 | 10 | 11 | +1 | 3 | 2 | 1.000 | 42% / 41% / 96% | 32% | 95% | 9% (11%) | 0.150 / 0.150 |
| soccer-v3 | low | 0.05 | 100 | 26 | 26 | 23 | -3 | 9 | 12 | 0.664 | 100% / 99% / 100% | 99% | 100% | 10% (13%) | 0.150 / 0.150 |
| pick-out-of-hole-v3 | low | 0.07 | 100 | 54 | 59 | 42 | -17 | 20 | 37 | 0.033 | 82% / 83% / 95% | 73% | 95% | 13% (16%) | 0.150 / 0.150 |
| basketball-v3 | low | 0.08 | 100 | 30 | 28 | 28 | +0 | 7 | 7 | 1.000 | 61% / 60% / 100% | 50% | 97% | 11% (14%) | 0.150 / 0.150 |
| push-back-v3 | medium | 0.33 | 100 | 47 | 45 | 42 | -3 | 14 | 17 | 0.720 | 96% / 95% / 95% | 91% | 95% | 20% (30%) | 0.294 / 0.297 |
| pick-place-wall-v3 | medium | 0.35 | 100 | 42 | 41 | 45 | +4 | 14 | 10 | 0.541 | 67% / 66% / 84% | 49% | 76% | 16% (18%) | 0.332 / 0.327 |
| box-close-v3 | medium | 0.38 | 100 | 54 | 53 | 57 | +4 | 11 | 7 | 0.481 | 82% / 83% / 99% | 72% | 99% | 11% (19%) | 0.370 / 0.369 |
| hand-insert-v3 | medium | 0.38 | 100 | 36 | 38 | 38 | +0 | 9 | 9 | 1.000 | 82% / 85% / 98% | 77% | 98% | 15% (15%) | 0.371 / 0.374 |
| peg-unplug-side-v3 | medium | 0.38 | 100 | 61 | 64 | 77 | +13 | 17 | 4 | 0.007 | 84% / 85% / 92% | 72% | 85% | 19% (24%) | 0.364 / 0.362 |
| drawer-open-v3 | medium | 0.40 | 100 | 68 | 71 | 72 | +1 | 3 | 2 | 1.000 | 79% / 82% / 88% | 56% | 72% | 26% (26%) | 0.401 / 0.414 |
| window-open-v3 | medium | 0.48 | 100 | 53 | 54 | 51 | -3 | 5 | 8 | 0.581 | 91% / 92% / 92% | 87% | 90% | 20% (39%) | 0.542 / 0.545 |
| reach-wall-v3 | high | 0.67 | 100 | 61 | 62 | 64 | +2 | 3 | 1 | 0.625 | 91% / 90% / 100% | 79% | 100% | 19% (21%) | 0.909 / 0.907 |
| door-lock-v3 | high | 0.68 | 100 | 74 | 76 | 77 | +1 | 11 | 10 | 1.000 | 94% / 94% / 100% | 86% | 100% | 27% (28%) | 0.967 / 0.973 |
| sweep-v3 | high | 0.72 | 100 | 85 | 83 | 88 | +5 | 8 | 3 | 0.227 | 88% / 85% / 98% | 61% | 93% | 24% (25%) | 1.065 / 1.063 |
| bin-picking-v3 | high | 0.73 | 100 | 66 | 67 | 65 | -2 | 7 | 9 | 0.804 | 89% / 90% / 100% | 79% | 100% | 23% (27%) | 1.104 / 1.102 |
| plate-slide-v3 | high | 0.78 | 100 | 75 | 74 | 74 | +0 | 0 | 0 | 1.000 | 56% / 57% / 100% | 41% | 100% | 15% (15%) | 1.308 / 1.308 |
| push-wall-v3 | high | 0.80 | 100 | 81 | 81 | 80 | -1 | 4 | 5 | 1.000 | 84% / 84% / 96% | 57% | 82% | 21% (22%) | 1.282 / 1.272 |
| disassemble-v3 | high | 0.82 | 100 | 88 | 89 | 91 | +2 | 2 | 0 | 0.500 | 97% / 97% / 100% | 93% | 99% | 32% (39%) | 1.271 / 1.269 |

## By group

Each task has equal weight. Pooled McNemar treats episodes as independent, so read it as optimistic.

| Group | Tasks | Xing | Compressed | Raw | Raw-only | Comp-only | Pooled p | Same task (steering pick): Xing / comp / raw | Same task, comp key | Same task, raw key | Keys agree |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| low | 7 | 0.280 | 0.291 | 0.273 | 82 | 95 | 0.367 | 80% / 80% / 97% | 74% | 96% | 15% (19%) |
| medium | 7 | 0.516 | 0.523 | 0.546 | 73 | 57 | 0.188 | 83% / 84% / 93% | 72% | 88% | 18% (24%) |
| high | 7 | 0.757 | 0.760 | 0.770 | 35 | 28 | 0.45 | 86% / 85% / 99% | 71% | 96% | 23% (25%) |
| all | 21 | 0.518 | 0.525 | 0.530 | 190 | 180 | 0.64 | 83% / 83% / 96% | 72% | 93% | 18% (23%) |

## Where wrong-task retrievals come from

The two most common other tasks each key retrieved, as a share of all queries on that task.

| Task | Compressed key | Raw key |
|---|---|---|
| dial-turn-v3 | reach-wall 1%, stick-pull 1% | sweep 1%, stick-pull 1% |
| handle-pull-side-v3 | door-lock 6%, sweep 2% | sweep 1% |
| handle-pull-v3 | door-lock 6%, coffee-push 3% | door-lock 7%, sweep 3% |
| lever-pull-v3 | peg-unplug-side 19%, basketball 18% | door-lock 3%, push-back 1% |
| soccer-v3 | stick-pull 0%, box-close 0% | stick-pull 0%, hand-insert 0% |
| pick-out-of-hole-v3 | box-close 9%, handle-pull 4% | reach 1%, box-close 1% |
| basketball-v3 | peg-unplug-side 16%, peg-insert-side 9% | soccer 1%, peg-insert-side 1% |
| push-back-v3 | hand-insert 2%, soccer 2% | sweep 2%, disassemble 1% |
| pick-place-wall-v3 | reach-wall 19%, stick-pull 8% | reach-wall 19%, push-wall 4% |
| box-close-v3 | dial-turn 13%, push 10% | push-back 1%, pick-place-wall 0% |
| hand-insert-v3 | dial-turn 11%, push-back 5% | sweep 2%, push-back 1% |
| peg-unplug-side-v3 | pick-place 5%, peg-insert-side 4% | peg-insert-side 6%, sweep 5% |
| drawer-open-v3 | hammer 10%, basketball 8% | peg-insert-side 15%, coffee-push 11% |
| window-open-v3 | soccer 7%, stick-pull 2% | stick-pull 5%, sweep 4% |
| reach-wall-v3 | push-back 19%, reach 2% | none |
| door-lock-v3 | stick-pull 6%, handle-pull 4% | sweep 0% |
| sweep-v3 | stick-pull 21%, push-back 6% | stick-pull 4%, push-back 2% |
| bin-picking-v3 | peg-insert-side 8%, stick-pull 4% | sweep 0%, peg-insert-side 0% |
| plate-slide-v3 | push-back 50%, stick-pull 3% | none |
| push-wall-v3 | stick-pull 18%, sweep 7% | stick-pull 11%, pick-place-wall 3% |
| disassemble-v3 | assembly 4%, box-close 1% | sweep 0%, assembly 0% |

Missing or partial tasks: none.
