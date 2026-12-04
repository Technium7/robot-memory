# Few-shot memory scaling

The VLA and the cross-task EMA compressor stay frozen. Target-task memories are nested prefixes of one seeded order drawn from the published successful-episode bank. Size 0 on the target-only curve is the unsteered policy. Size 0 on the shared curve is the cross-task bank with the target removed.

Diagnostic tasks stay on `online_eval[0:30]`. `online_eval[30:100]` is unused. Additional tasks, locked before this screen, are `soccer-v3`, `door-lock-v3`, `hammer-v3`, `shelf-place-v3`, `handle-pull-side-v3`.

Predefined structural families, not transfer-selected: {`push-v3`, `push-wall-v3`, `push-back-v3`, `sweep-v3`, `sweep-into-v3`, `stick-push-v3`, `stick-pull-v3`}, {`hand-insert-v3`, `peg-insert-side-v3`, `peg-unplug-side-v3`, `assembly-v3`, `disassemble-v3`, `pick-place-wall-v3`, `pick-place-v3`}, {`plate-slide-v3`, `plate-slide-back-v3`}, {`coffee-push-v3`, `coffee-pull-v3`}, {`handle-pull-v3`, `handle-pull-side-v3`}. Among the additional tasks, these have no predefined related source: `soccer-v3`, `door-lock-v3`, `hammer-v3`, `shelf-place-v3`.

Retrieval methods share replan 20. Bounded intention uses a visual shortlist of at most 50, five-step direction reranking, prefix 5, and memory weight 0.5. Short-prefix top-1 uses the same prefix and weight with cosine top-1. Original EMA is the historical full-chunk top-1 reference at weight 1 with the cosine-scaled exponent. A bank smaller than the shortlist uses every window. An empty bank is the unsteered policy.

Recorded protocol: 112 jobs, tasks stick-push-v3, sweep-into-v3, hand-insert-v3, pick-place-wall-v3, coffee-push-v3, assembly-v3, plate-slide-v3, peg-insert-side-v3, limit 30.

Completed evaluation episodes: 3360.

| Method | Condition | Task | N | Seed | Episodes | Success | Mean length | Current-task retrieval | Prior retrieval |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| bounded_intention | C | `assembly-v3` | 0 | 0 | 30 | 60.0% | 259.0 | 0.0% | 100.0% |
| bounded_intention | C | `coffee-push-v3` | 0 | 0 | 30 | 63.3% | 217.3 | 0.0% | 100.0% |
| bounded_intention | C | `hand-insert-v3` | 0 | 0 | 30 | 46.7% | 298.5 | 0.0% | 100.0% |
| bounded_intention | C | `peg-insert-side-v3` | 0 | 0 | 30 | 43.3% | 325.8 | 0.0% | 100.0% |
| bounded_intention | C | `pick-place-wall-v3` | 0 | 0 | 30 | 56.7% | 266.3 | 0.0% | 100.0% |
| bounded_intention | C | `plate-slide-v3` | 0 | 0 | 30 | 100.0% | 59.6 | 0.0% | 100.0% |
| bounded_intention | C | `stick-push-v3` | 0 | 0 | 30 | 40.0% | 333.7 | 0.0% | 100.0% |
| bounded_intention | C | `sweep-into-v3` | 0 | 0 | 30 | 26.7% | 396.7 | 0.0% | 100.0% |
| bounded_intention | T | `assembly-v3` | 1 | 0 | 30 | 60.0% | 258.5 | 100.0% | 0.0% |
| bounded_intention | T | `assembly-v3` | 3 | 0 | 30 | 63.3% | 245.5 | 100.0% | 0.0% |
| bounded_intention | T | `assembly-v3` | 5 | 0 | 30 | 63.3% | 245.8 | 100.0% | 0.0% |
| bounded_intention | T | `assembly-v3` | 10 | 0 | 30 | 60.0% | 259.2 | 100.0% | 0.0% |
| bounded_intention | T | `assembly-v3` | 20 | 0 | 30 | 63.3% | 245.5 | 100.0% | 0.0% |
| bounded_intention | T | `assembly-v3` | 50 | 0 | 30 | 66.7% | 232.4 | 100.0% | 0.0% |
| bounded_intention | T | `coffee-push-v3` | 1 | 0 | 30 | 60.0% | 235.4 | 100.0% | 0.0% |
| bounded_intention | T | `coffee-push-v3` | 3 | 0 | 30 | 63.3% | 218.5 | 100.0% | 0.0% |
| bounded_intention | T | `coffee-push-v3` | 5 | 0 | 30 | 66.7% | 204.5 | 100.0% | 0.0% |
| bounded_intention | T | `coffee-push-v3` | 10 | 0 | 30 | 66.7% | 202.8 | 100.0% | 0.0% |
| bounded_intention | T | `coffee-push-v3` | 20 | 0 | 30 | 70.0% | 188.0 | 100.0% | 0.0% |
| bounded_intention | T | `coffee-push-v3` | 50 | 0 | 30 | 73.3% | 173.5 | 100.0% | 0.0% |
| bounded_intention | T | `hand-insert-v3` | 1 | 0 | 30 | 26.7% | 384.1 | 100.0% | 0.0% |
| bounded_intention | T | `hand-insert-v3` | 3 | 0 | 30 | 26.7% | 384.4 | 100.0% | 0.0% |
| bounded_intention | T | `hand-insert-v3` | 5 | 0 | 30 | 20.0% | 413.3 | 100.0% | 0.0% |
| bounded_intention | T | `hand-insert-v3` | 10 | 0 | 30 | 30.0% | 370.1 | 100.0% | 0.0% |
| bounded_intention | T | `hand-insert-v3` | 20 | 0 | 30 | 53.3% | 270.5 | 100.0% | 0.0% |
| bounded_intention | T | `hand-insert-v3` | 50 | 0 | 30 | 50.0% | 284.6 | 100.0% | 0.0% |
| bounded_intention | T | `peg-insert-side-v3` | 1 | 0 | 30 | 36.7% | 351.2 | 100.0% | 0.0% |
| bounded_intention | T | `peg-insert-side-v3` | 3 | 0 | 30 | 46.7% | 309.3 | 100.0% | 0.0% |
| bounded_intention | T | `peg-insert-side-v3` | 5 | 0 | 30 | 50.0% | 305.2 | 100.0% | 0.0% |
| bounded_intention | T | `peg-insert-side-v3` | 10 | 0 | 30 | 36.7% | 352.0 | 100.0% | 0.0% |
| bounded_intention | T | `peg-insert-side-v3` | 20 | 0 | 30 | 43.3% | 326.7 | 100.0% | 0.0% |
| bounded_intention | T | `peg-insert-side-v3` | 50 | 0 | 30 | 43.3% | 323.2 | 100.0% | 0.0% |
| bounded_intention | T | `pick-place-wall-v3` | 1 | 0 | 30 | 10.0% | 457.9 | 100.0% | 0.0% |
| bounded_intention | T | `pick-place-wall-v3` | 3 | 0 | 30 | 13.3% | 444.2 | 100.0% | 0.0% |
| bounded_intention | T | `pick-place-wall-v3` | 5 | 0 | 30 | 13.3% | 444.1 | 100.0% | 0.0% |
| bounded_intention | T | `pick-place-wall-v3` | 10 | 0 | 30 | 16.7% | 430.0 | 100.0% | 0.0% |
| bounded_intention | T | `pick-place-wall-v3` | 20 | 0 | 30 | 56.7% | 268.9 | 100.0% | 0.0% |
| bounded_intention | T | `pick-place-wall-v3` | 50 | 0 | 30 | 63.3% | 239.0 | 100.0% | 0.0% |
| bounded_intention | T | `plate-slide-v3` | 1 | 0 | 30 | 100.0% | 58.6 | 100.0% | 0.0% |
| bounded_intention | T | `plate-slide-v3` | 3 | 0 | 30 | 100.0% | 58.5 | 100.0% | 0.0% |
| bounded_intention | T | `plate-slide-v3` | 5 | 0 | 30 | 100.0% | 58.5 | 100.0% | 0.0% |
| bounded_intention | T | `plate-slide-v3` | 10 | 0 | 30 | 100.0% | 58.5 | 100.0% | 0.0% |
| bounded_intention | T | `plate-slide-v3` | 20 | 0 | 30 | 100.0% | 58.5 | 100.0% | 0.0% |
| bounded_intention | T | `plate-slide-v3` | 50 | 0 | 30 | 100.0% | 58.5 | 100.0% | 0.0% |
| bounded_intention | T | `stick-push-v3` | 1 | 0 | 30 | 46.7% | 306.5 | 100.0% | 0.0% |
| bounded_intention | T | `stick-push-v3` | 3 | 0 | 30 | 40.0% | 334.0 | 100.0% | 0.0% |
| bounded_intention | T | `stick-push-v3` | 5 | 0 | 30 | 46.7% | 306.3 | 100.0% | 0.0% |
| bounded_intention | T | `stick-push-v3` | 10 | 0 | 30 | 50.0% | 292.3 | 100.0% | 0.0% |
| bounded_intention | T | `stick-push-v3` | 20 | 0 | 30 | 46.7% | 306.3 | 100.0% | 0.0% |
| bounded_intention | T | `stick-push-v3` | 50 | 0 | 30 | 46.7% | 306.1 | 100.0% | 0.0% |
| bounded_intention | T | `sweep-into-v3` | 1 | 0 | 30 | 16.7% | 432.2 | 100.0% | 0.0% |
| bounded_intention | T | `sweep-into-v3` | 3 | 0 | 30 | 30.0% | 376.4 | 100.0% | 0.0% |
| bounded_intention | T | `sweep-into-v3` | 5 | 0 | 30 | 20.0% | 414.2 | 100.0% | 0.0% |
| bounded_intention | T | `sweep-into-v3` | 10 | 0 | 30 | 23.3% | 399.6 | 100.0% | 0.0% |
| bounded_intention | T | `sweep-into-v3` | 20 | 0 | 30 | 23.3% | 398.9 | 100.0% | 0.0% |
| bounded_intention | T | `sweep-into-v3` | 50 | 0 | 30 | 23.3% | 405.5 | 100.0% | 0.0% |
| bounded_intention | TC | `assembly-v3` | 1 | 0 | 30 | 60.0% | 258.6 | 28.5% | 71.5% |
| bounded_intention | TC | `assembly-v3` | 3 | 0 | 30 | 60.0% | 258.9 | 27.7% | 72.3% |
| bounded_intention | TC | `assembly-v3` | 5 | 0 | 30 | 66.7% | 232.2 | 34.2% | 65.8% |
| bounded_intention | TC | `assembly-v3` | 10 | 0 | 30 | 60.0% | 259.1 | 33.4% | 66.6% |
| bounded_intention | TC | `assembly-v3` | 20 | 0 | 30 | 66.7% | 232.0 | 57.1% | 42.9% |
| bounded_intention | TC | `assembly-v3` | 50 | 0 | 30 | 66.7% | 232.4 | 57.2% | 42.8% |
| bounded_intention | TC | `coffee-push-v3` | 1 | 0 | 30 | 63.3% | 217.5 | 11.1% | 88.9% |
| bounded_intention | TC | `coffee-push-v3` | 3 | 0 | 30 | 70.0% | 189.9 | 19.2% | 80.8% |
| bounded_intention | TC | `coffee-push-v3` | 5 | 0 | 30 | 73.3% | 173.5 | 22.1% | 77.9% |
| bounded_intention | TC | `coffee-push-v3` | 10 | 0 | 30 | 73.3% | 174.7 | 23.8% | 76.2% |
| bounded_intention | TC | `coffee-push-v3` | 20 | 0 | 30 | 70.0% | 187.9 | 29.2% | 70.8% |
| bounded_intention | TC | `coffee-push-v3` | 50 | 0 | 30 | 73.3% | 173.5 | 41.0% | 59.0% |
| bounded_intention | TC | `hand-insert-v3` | 1 | 0 | 30 | 50.0% | 283.7 | 3.9% | 96.1% |
| bounded_intention | TC | `hand-insert-v3` | 3 | 0 | 30 | 50.0% | 283.7 | 7.8% | 92.2% |
| bounded_intention | TC | `hand-insert-v3` | 5 | 0 | 30 | 56.7% | 254.4 | 10.7% | 89.3% |
| bounded_intention | TC | `hand-insert-v3` | 10 | 0 | 30 | 53.3% | 269.1 | 15.3% | 84.7% |
| bounded_intention | TC | `hand-insert-v3` | 20 | 0 | 30 | 50.0% | 283.6 | 17.9% | 82.1% |
| bounded_intention | TC | `hand-insert-v3` | 50 | 0 | 30 | 46.7% | 298.3 | 38.8% | 61.2% |
| bounded_intention | TC | `peg-insert-side-v3` | 1 | 0 | 30 | 40.0% | 335.4 | 11.8% | 88.2% |
| bounded_intention | TC | `peg-insert-side-v3` | 3 | 0 | 30 | 46.7% | 309.8 | 33.1% | 66.9% |
| bounded_intention | TC | `peg-insert-side-v3` | 5 | 0 | 30 | 46.7% | 309.7 | 49.1% | 50.9% |
| bounded_intention | TC | `peg-insert-side-v3` | 10 | 0 | 30 | 50.0% | 295.5 | 58.7% | 41.3% |
| bounded_intention | TC | `peg-insert-side-v3` | 20 | 0 | 30 | 50.0% | 292.8 | 65.6% | 34.4% |
| bounded_intention | TC | `peg-insert-side-v3` | 50 | 0 | 30 | 53.3% | 280.8 | 80.7% | 19.3% |
| bounded_intention | TC | `pick-place-wall-v3` | 1 | 0 | 30 | 50.0% | 293.3 | 5.8% | 94.2% |
| bounded_intention | TC | `pick-place-wall-v3` | 3 | 0 | 30 | 56.7% | 266.3 | 10.1% | 89.9% |
| bounded_intention | TC | `pick-place-wall-v3` | 5 | 0 | 30 | 63.3% | 250.0 | 12.2% | 87.8% |
| bounded_intention | TC | `pick-place-wall-v3` | 10 | 0 | 30 | 60.0% | 263.4 | 17.9% | 82.1% |
| bounded_intention | TC | `pick-place-wall-v3` | 20 | 0 | 30 | 53.3% | 280.6 | 34.1% | 65.9% |
| bounded_intention | TC | `pick-place-wall-v3` | 50 | 0 | 30 | 50.0% | 293.3 | 38.3% | 61.7% |
| bounded_intention | TC | `plate-slide-v3` | 1 | 0 | 30 | 100.0% | 59.7 | 53.3% | 46.7% |
| bounded_intention | TC | `plate-slide-v3` | 3 | 0 | 30 | 100.0% | 59.6 | 61.5% | 38.5% |
| bounded_intention | TC | `plate-slide-v3` | 5 | 0 | 30 | 100.0% | 59.5 | 62.7% | 37.3% |
| bounded_intention | TC | `plate-slide-v3` | 10 | 0 | 30 | 100.0% | 59.6 | 62.9% | 37.1% |
| bounded_intention | TC | `plate-slide-v3` | 20 | 0 | 30 | 100.0% | 58.6 | 94.8% | 5.2% |
| bounded_intention | TC | `plate-slide-v3` | 50 | 0 | 30 | 100.0% | 58.5 | 93.8% | 6.2% |
| bounded_intention | TC | `stick-push-v3` | 1 | 0 | 30 | 43.3% | 320.2 | 8.0% | 92.0% |
| bounded_intention | TC | `stick-push-v3` | 3 | 0 | 30 | 43.3% | 320.2 | 8.4% | 91.6% |
| bounded_intention | TC | `stick-push-v3` | 5 | 0 | 30 | 46.7% | 306.2 | 10.5% | 89.5% |
| bounded_intention | TC | `stick-push-v3` | 10 | 0 | 30 | 40.0% | 334.1 | 11.8% | 88.2% |
| bounded_intention | TC | `stick-push-v3` | 20 | 0 | 30 | 46.7% | 306.7 | 19.4% | 80.6% |
| bounded_intention | TC | `stick-push-v3` | 50 | 0 | 30 | 46.7% | 306.0 | 27.4% | 72.6% |
| bounded_intention | TC | `sweep-into-v3` | 1 | 0 | 30 | 23.3% | 408.9 | 6.5% | 93.5% |
| bounded_intention | TC | `sweep-into-v3` | 3 | 0 | 30 | 20.0% | 418.6 | 14.9% | 85.1% |
| bounded_intention | TC | `sweep-into-v3` | 5 | 0 | 30 | 20.0% | 417.6 | 16.4% | 83.6% |
| bounded_intention | TC | `sweep-into-v3` | 10 | 0 | 30 | 20.0% | 413.8 | 20.1% | 79.9% |
| bounded_intention | TC | `sweep-into-v3` | 20 | 0 | 30 | 20.0% | 414.5 | 24.0% | 76.0% |
| bounded_intention | TC | `sweep-into-v3` | 50 | 0 | 30 | 16.7% | 435.2 | 24.0% | 76.0% |
| unsteered | B | `assembly-v3` | 0 | 0 | 30 | 50.0% | 299.3 | — | — |
| unsteered | B | `coffee-push-v3` | 0 | 0 | 30 | 73.3% | 174.9 | — | — |
| unsteered | B | `hand-insert-v3` | 0 | 0 | 30 | 36.7% | 341.9 | — | — |
| unsteered | B | `peg-insert-side-v3` | 0 | 0 | 30 | 46.7% | 309.1 | — | — |
| unsteered | B | `pick-place-wall-v3` | 0 | 0 | 30 | 33.3% | 362.6 | — | — |
| unsteered | B | `plate-slide-v3` | 0 | 0 | 30 | 100.0% | 59.5 | — | — |
| unsteered | B | `stick-push-v3` | 0 | 0 | 30 | 33.3% | 363.2 | — | — |
| unsteered | B | `sweep-into-v3` | 0 | 0 | 30 | 16.7% | 433.6 | — | — |

## Target memory against the unsteered policy

| Method | Task | N | Seed | Success | Baseline | Gain | Rescued | Lost |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| bounded_intention | `assembly-v3` | 1 | 0 | 60.0% | 50.0% | +10.0% | 4 | 1 |
| bounded_intention | `assembly-v3` | 3 | 0 | 63.3% | 50.0% | +13.3% | 5 | 1 |
| bounded_intention | `assembly-v3` | 5 | 0 | 63.3% | 50.0% | +13.3% | 4 | 0 |
| bounded_intention | `assembly-v3` | 10 | 0 | 60.0% | 50.0% | +10.0% | 3 | 0 |
| bounded_intention | `assembly-v3` | 20 | 0 | 63.3% | 50.0% | +13.3% | 5 | 1 |
| bounded_intention | `assembly-v3` | 50 | 0 | 66.7% | 50.0% | +16.7% | 5 | 0 |
| bounded_intention | `coffee-push-v3` | 1 | 0 | 60.0% | 73.3% | -13.3% | 1 | 5 |
| bounded_intention | `coffee-push-v3` | 3 | 0 | 63.3% | 73.3% | -10.0% | 0 | 3 |
| bounded_intention | `coffee-push-v3` | 5 | 0 | 66.7% | 73.3% | -6.7% | 1 | 3 |
| bounded_intention | `coffee-push-v3` | 10 | 0 | 66.7% | 73.3% | -6.7% | 0 | 2 |
| bounded_intention | `coffee-push-v3` | 20 | 0 | 70.0% | 73.3% | -3.3% | 0 | 1 |
| bounded_intention | `coffee-push-v3` | 50 | 0 | 73.3% | 73.3% | +0.0% | 1 | 1 |
| bounded_intention | `hand-insert-v3` | 1 | 0 | 26.7% | 36.7% | -10.0% | 3 | 6 |
| bounded_intention | `hand-insert-v3` | 3 | 0 | 26.7% | 36.7% | -10.0% | 3 | 6 |
| bounded_intention | `hand-insert-v3` | 5 | 0 | 20.0% | 36.7% | -16.7% | 2 | 7 |
| bounded_intention | `hand-insert-v3` | 10 | 0 | 30.0% | 36.7% | -6.7% | 3 | 5 |
| bounded_intention | `hand-insert-v3` | 20 | 0 | 53.3% | 36.7% | +16.7% | 7 | 2 |
| bounded_intention | `hand-insert-v3` | 50 | 0 | 50.0% | 36.7% | +13.3% | 6 | 2 |
| bounded_intention | `peg-insert-side-v3` | 1 | 0 | 36.7% | 46.7% | -10.0% | 1 | 4 |
| bounded_intention | `peg-insert-side-v3` | 3 | 0 | 46.7% | 46.7% | +0.0% | 2 | 2 |
| bounded_intention | `peg-insert-side-v3` | 5 | 0 | 50.0% | 46.7% | +3.3% | 3 | 2 |
| bounded_intention | `peg-insert-side-v3` | 10 | 0 | 36.7% | 46.7% | -10.0% | 2 | 5 |
| bounded_intention | `peg-insert-side-v3` | 20 | 0 | 43.3% | 46.7% | -3.3% | 2 | 3 |
| bounded_intention | `peg-insert-side-v3` | 50 | 0 | 43.3% | 46.7% | -3.3% | 1 | 2 |
| bounded_intention | `pick-place-wall-v3` | 1 | 0 | 10.0% | 33.3% | -23.3% | 0 | 7 |
| bounded_intention | `pick-place-wall-v3` | 3 | 0 | 13.3% | 33.3% | -20.0% | 0 | 6 |
| bounded_intention | `pick-place-wall-v3` | 5 | 0 | 13.3% | 33.3% | -20.0% | 0 | 6 |
| bounded_intention | `pick-place-wall-v3` | 10 | 0 | 16.7% | 33.3% | -16.7% | 1 | 6 |
| bounded_intention | `pick-place-wall-v3` | 20 | 0 | 56.7% | 33.3% | +23.3% | 7 | 0 |
| bounded_intention | `pick-place-wall-v3` | 50 | 0 | 63.3% | 33.3% | +30.0% | 9 | 0 |
| bounded_intention | `plate-slide-v3` | 1 | 0 | 100.0% | 100.0% | +0.0% | 0 | 0 |
| bounded_intention | `plate-slide-v3` | 3 | 0 | 100.0% | 100.0% | +0.0% | 0 | 0 |
| bounded_intention | `plate-slide-v3` | 5 | 0 | 100.0% | 100.0% | +0.0% | 0 | 0 |
| bounded_intention | `plate-slide-v3` | 10 | 0 | 100.0% | 100.0% | +0.0% | 0 | 0 |
| bounded_intention | `plate-slide-v3` | 20 | 0 | 100.0% | 100.0% | +0.0% | 0 | 0 |
| bounded_intention | `plate-slide-v3` | 50 | 0 | 100.0% | 100.0% | +0.0% | 0 | 0 |
| bounded_intention | `stick-push-v3` | 1 | 0 | 46.7% | 33.3% | +13.3% | 4 | 0 |
| bounded_intention | `stick-push-v3` | 3 | 0 | 40.0% | 33.3% | +6.7% | 4 | 2 |
| bounded_intention | `stick-push-v3` | 5 | 0 | 46.7% | 33.3% | +13.3% | 6 | 2 |
| bounded_intention | `stick-push-v3` | 10 | 0 | 50.0% | 33.3% | +16.7% | 6 | 1 |
| bounded_intention | `stick-push-v3` | 20 | 0 | 46.7% | 33.3% | +13.3% | 6 | 2 |
| bounded_intention | `stick-push-v3` | 50 | 0 | 46.7% | 33.3% | +13.3% | 6 | 2 |
| bounded_intention | `sweep-into-v3` | 1 | 0 | 16.7% | 16.7% | +0.0% | 4 | 4 |
| bounded_intention | `sweep-into-v3` | 3 | 0 | 30.0% | 16.7% | +13.3% | 6 | 2 |
| bounded_intention | `sweep-into-v3` | 5 | 0 | 20.0% | 16.7% | +3.3% | 4 | 3 |
| bounded_intention | `sweep-into-v3` | 10 | 0 | 23.3% | 16.7% | +6.7% | 3 | 1 |
| bounded_intention | `sweep-into-v3` | 20 | 0 | 23.3% | 16.7% | +6.7% | 3 | 1 |
| bounded_intention | `sweep-into-v3` | 50 | 0 | 23.3% | 16.7% | +6.7% | 3 | 1 |

Area under `assembly-v3` bounded_intention seed 0: 31.800. First N at 50% success: 0. Sustained: True.
Area under `coffee-push-v3` bounded_intention seed 0: 34.867. First N at 50% success: 0. Sustained: True.
Area under `hand-insert-v3` bounded_intention seed 0: 22.233. First N at 50% success: 20. Sustained: True.
Area under `peg-insert-side-v3` bounded_intention seed 0: 21.383. First N at 50% success: 5. Sustained: False.
Area under `pick-place-wall-v3` bounded_intention seed 0: 23.133. First N at 50% success: 20. Sustained: True.
Area under `plate-slide-v3` bounded_intention seed 0: 50.000. First N at 50% success: 0. Sustained: True.
Area under `stick-push-v3` bounded_intention seed 0: 23.383. First N at 50% success: 10. Sustained: False.
Area under `sweep-into-v3` bounded_intention seed 0: 11.550. First N at 50% success: None. Sustained: False.

## Previous-task memories

Prior contribution is shared-bank success minus target-only success at the same N, seed, and method. A negative value is retrieval interference.

| Method | Task | N | Seed | Shared | Target only | Prior contribution |
|---|---|---:|---:|---:|---:|---:|
| bounded_intention | `assembly-v3` | 1 | 0 | 60.0% | 60.0% | +0.0% |
| bounded_intention | `assembly-v3` | 3 | 0 | 60.0% | 63.3% | -3.3% |
| bounded_intention | `assembly-v3` | 5 | 0 | 66.7% | 63.3% | +3.3% |
| bounded_intention | `assembly-v3` | 10 | 0 | 60.0% | 60.0% | +0.0% |
| bounded_intention | `assembly-v3` | 20 | 0 | 66.7% | 63.3% | +3.3% |
| bounded_intention | `assembly-v3` | 50 | 0 | 66.7% | 66.7% | +0.0% |
| bounded_intention | `coffee-push-v3` | 1 | 0 | 63.3% | 60.0% | +3.3% |
| bounded_intention | `coffee-push-v3` | 3 | 0 | 70.0% | 63.3% | +6.7% |
| bounded_intention | `coffee-push-v3` | 5 | 0 | 73.3% | 66.7% | +6.7% |
| bounded_intention | `coffee-push-v3` | 10 | 0 | 73.3% | 66.7% | +6.7% |
| bounded_intention | `coffee-push-v3` | 20 | 0 | 70.0% | 70.0% | +0.0% |
| bounded_intention | `coffee-push-v3` | 50 | 0 | 73.3% | 73.3% | +0.0% |
| bounded_intention | `hand-insert-v3` | 1 | 0 | 50.0% | 26.7% | +23.3% |
| bounded_intention | `hand-insert-v3` | 3 | 0 | 50.0% | 26.7% | +23.3% |
| bounded_intention | `hand-insert-v3` | 5 | 0 | 56.7% | 20.0% | +36.7% |
| bounded_intention | `hand-insert-v3` | 10 | 0 | 53.3% | 30.0% | +23.3% |
| bounded_intention | `hand-insert-v3` | 20 | 0 | 50.0% | 53.3% | -3.3% |
| bounded_intention | `hand-insert-v3` | 50 | 0 | 46.7% | 50.0% | -3.3% |
| bounded_intention | `peg-insert-side-v3` | 1 | 0 | 40.0% | 36.7% | +3.3% |
| bounded_intention | `peg-insert-side-v3` | 3 | 0 | 46.7% | 46.7% | +0.0% |
| bounded_intention | `peg-insert-side-v3` | 5 | 0 | 46.7% | 50.0% | -3.3% |
| bounded_intention | `peg-insert-side-v3` | 10 | 0 | 50.0% | 36.7% | +13.3% |
| bounded_intention | `peg-insert-side-v3` | 20 | 0 | 50.0% | 43.3% | +6.7% |
| bounded_intention | `peg-insert-side-v3` | 50 | 0 | 53.3% | 43.3% | +10.0% |
| bounded_intention | `pick-place-wall-v3` | 1 | 0 | 50.0% | 10.0% | +40.0% |
| bounded_intention | `pick-place-wall-v3` | 3 | 0 | 56.7% | 13.3% | +43.3% |
| bounded_intention | `pick-place-wall-v3` | 5 | 0 | 63.3% | 13.3% | +50.0% |
| bounded_intention | `pick-place-wall-v3` | 10 | 0 | 60.0% | 16.7% | +43.3% |
| bounded_intention | `pick-place-wall-v3` | 20 | 0 | 53.3% | 56.7% | -3.3% |
| bounded_intention | `pick-place-wall-v3` | 50 | 0 | 50.0% | 63.3% | -13.3% |
| bounded_intention | `plate-slide-v3` | 1 | 0 | 100.0% | 100.0% | +0.0% |
| bounded_intention | `plate-slide-v3` | 3 | 0 | 100.0% | 100.0% | +0.0% |
| bounded_intention | `plate-slide-v3` | 5 | 0 | 100.0% | 100.0% | +0.0% |
| bounded_intention | `plate-slide-v3` | 10 | 0 | 100.0% | 100.0% | +0.0% |
| bounded_intention | `plate-slide-v3` | 20 | 0 | 100.0% | 100.0% | +0.0% |
| bounded_intention | `plate-slide-v3` | 50 | 0 | 100.0% | 100.0% | +0.0% |
| bounded_intention | `stick-push-v3` | 1 | 0 | 43.3% | 46.7% | -3.3% |
| bounded_intention | `stick-push-v3` | 3 | 0 | 43.3% | 40.0% | +3.3% |
| bounded_intention | `stick-push-v3` | 5 | 0 | 46.7% | 46.7% | +0.0% |
| bounded_intention | `stick-push-v3` | 10 | 0 | 40.0% | 50.0% | -10.0% |
| bounded_intention | `stick-push-v3` | 20 | 0 | 46.7% | 46.7% | +0.0% |
| bounded_intention | `stick-push-v3` | 50 | 0 | 46.7% | 46.7% | +0.0% |
| bounded_intention | `sweep-into-v3` | 1 | 0 | 23.3% | 16.7% | +6.7% |
| bounded_intention | `sweep-into-v3` | 3 | 0 | 20.0% | 30.0% | -10.0% |
| bounded_intention | `sweep-into-v3` | 5 | 0 | 20.0% | 20.0% | +0.0% |
| bounded_intention | `sweep-into-v3` | 10 | 0 | 20.0% | 23.3% | -3.3% |
| bounded_intention | `sweep-into-v3` | 20 | 0 | 20.0% | 23.3% | -3.3% |
| bounded_intention | `sweep-into-v3` | 50 | 0 | 16.7% | 23.3% | -6.7% |
