# Gamma exponent study

Shared memory bank: the first 50 stored episodes from each of the 35 evaluation
tasks, pooled, with no task filter (1,750 episodes, 31,261 windows). Retrieval is
top-1. Beta stays 1, so each schedule is exactly `gamma(t) = t^alpha` or the
constant prior `gamma = 1`.

The 15 tasks are the five highest, five middle, and five lowest base rates on the
published 100-episode held-out test. Each cell is those same 100 episodes.

## Schedules

| Label | Schedule |
|---|---|
| `1` | `gamma(t) = 1` |
| `t^0.1` … `t^2` | `gamma(t) = t^0.1`, `t^0.25`, `t^0.5`, `t^1`, `t^2` |
| base | unsteered SmolVLA |

## Band macros

| Band | Base | t^0.1 | t^0.25 | t^0.5 | t^1 | t^2 | γ=1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| best | 0.65 | 0.71 | 0.73 | **0.79** | 0.78 | 0.78 | 0.69 |
| middle | 0.35 | 0.44 | **0.48** | 0.47 | 0.45 | 0.40 | 0.43 |
| worst | 0.03 | 0.22 | 0.15 | 0.12 | 0.08 | 0.05 | **0.25** |
| all 15 | 0.34 | 0.46 | 0.45 | 0.46 | 0.44 | 0.41 | 0.46 |

Hard tasks want a constant memory prior. Medium and high-base tasks peak in the
`t^0.25`–`t^1` range. Neither the unsteered base nor `gamma = 1` is best across
the board.

## Best schedule per task

For the scatter, `gamma = 1` is recorded as exponent 0 and the unsteered base as
4. Ties prefer the constant prior, then the smaller power.

| Task | Best | Exponent | Success | Base |
|---|---|---:|---:|---:|
| handle-pull-side | γ=1 | 0 | 41 | 0 |
| pick-place | γ=1 | 0 | 26 | 4 |
| soccer | γ=1 | 0 | 25 | 2 |
| lever-pull | γ=1 | 0 | 13 | 4 |
| dial-turn | t^0.1 | 0.1 | 22 | 3 |
| sweep-into | t^0.25 | 0.25 | 72 | 39 |
| coffee-pull | t^0.25 | 0.25 | 51 | 35 |
| peg-insert-side | t^0.25 | 0.25 | 40 | 37 |
| assembly | t^0.5 | 0.5 | 62 | 34 |
| sweep | t^0.5 | 0.5 | 91 | 63 |
| push-wall | t^0.5 | 0.5 | 85 | 78 |
| disassemble | t^1 | 1 | 89 | 61 |
| reach-wall | t^1 | 1 | 63 | 61 |
| door-lock | t^2 | 2 | 79 | 60 |
| reach | base | 4 | 29 | 29 |

## Default exponent

Excluding `reach`, a linear fit of best exponent against base success rate is

```text
alpha = max(0.05, 1.41 * p - 0.03)
```

That line was the default until it was replaced by `p = clip(r / beta, 0.05, 2)`,
where `p` is the steering exponent, `r` is the base success rate, and `beta`
is the retrieval cosine. The default memory bank is the same shared 50×35 pool used
here. The published logistic `alpha_from_success` remains available for the
older per-task 300-episode table.

Plots: `schedule_grid_m50.png`, `schedule_grid_best_exponent.png`.
