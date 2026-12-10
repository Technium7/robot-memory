# Visual robustness screen

Thirty paired `online_eval` episodes, seed 0, 50 same-task expert demonstrations. Base, RTS-Calibrated, Ours-960D, and Ours-PCA8. The original appearance is the finished fixed-memory log for those episode ids. Perturbations use the same seeds. PCA, SmolVLA, and the frozen RTS configuration were not changed.

Tasks follow the frozen roster, not the sensitivity table. One holdout task from each frozen tier, in roster order, then the next holdout tasks with a new manipulation family, until five. Push-wall is the additional diagnostic.

| Task | Why it is in the screen |
|---|---|
| `plate-slide-v3` | medium, slide; first holdout task in the frozen medium roster |
| `handle-pull-v3` | hard, pull; first holdout task in the frozen hard roster |
| `reach-v3` | very hard, reach; the only holdout task in the frozen very-hard roster |
| `sweep-into-v3` | medium, sweep; next holdout task with a new manipulation family |
| `drawer-open-v3` | medium, drawer; next holdout task with a new manipulation family |
| `push-wall-v3` | medium, push; diagnostic required in addition to the five |

Change vs base is this method minus Base on the same appearance. Change vs original is this appearance minus the same method on the original appearance. A negative change vs original is a drop. No task or perturbation was dropped.

## Absolute success

| Task | Appearance | Base | RTS-Calibrated | Ours-960D | Ours-PCA8 |
|---|---|---:|---:|---:|---:|
| `plate-slide-v3` | original | 1.000 | 1.000 | 1.000 | 1.000 |
| `plate-slide-v3` | object_cyan | 0.300 | 0.433 | 0.867 | 0.700 |
| `plate-slide-v3` | object_magenta | 0.967 | 1.000 | 1.000 | 0.967 |
| `plate-slide-v3` | object_orange | 0.367 | 0.467 | 0.867 | 0.700 |
| `plate-slide-v3` | background | 0.933 | 1.000 | 0.900 | 1.000 |
| `plate-slide-v3` | lighting | 1.000 | 1.000 | 1.000 | 0.933 |
| `handle-pull-v3` | original | 0.100 | 0.467 | 0.600 | 0.600 |
| `handle-pull-v3` | object_cyan | 0.100 | 0.233 | 0.100 | 0.267 |
| `handle-pull-v3` | object_magenta | 0.100 | 0.100 | 0.167 | 0.400 |
| `handle-pull-v3` | object_orange | 0.100 | 0.200 | 0.067 | 0.000 |
| `handle-pull-v3` | background | 0.300 | 0.700 | 0.633 | 0.667 |
| `handle-pull-v3` | lighting | 0.033 | 0.200 | 0.567 | 0.400 |
| `reach-v3` | original | 0.467 | 0.467 | 0.300 | 0.233 |
| `reach-v3` | object_cyan | 0.133 | 0.100 | 0.300 | 0.200 |
| `reach-v3` | object_magenta | 0.100 | 0.000 | 0.067 | 0.000 |
| `reach-v3` | object_orange | 0.033 | 0.033 | 0.167 | 0.167 |
| `reach-v3` | background | 0.333 | 0.300 | 0.300 | 0.267 |
| `reach-v3` | lighting | 0.367 | 0.367 | 0.333 | 0.267 |
| `sweep-into-v3` | original | 0.233 | 0.367 | 0.433 | 0.567 |
| `sweep-into-v3` | object_cyan | 0.033 | 0.033 | 0.167 | 0.067 |
| `sweep-into-v3` | object_magenta | 0.033 | 0.033 | 0.233 | 0.367 |
| `sweep-into-v3` | object_orange | 0.233 | 0.233 | 0.300 | 0.400 |
| `sweep-into-v3` | background | 0.133 | 0.233 | 0.467 | 0.367 |
| `sweep-into-v3` | lighting | 0.600 | 0.400 | 0.433 | 0.500 |
| `drawer-open-v3` | original | 0.800 | 0.967 | 0.867 | 0.833 |
| `drawer-open-v3` | object_cyan | 1.000 | 1.000 | 0.833 | 0.867 |
| `drawer-open-v3` | object_magenta | 1.000 | 1.000 | 0.800 | 0.867 |
| `drawer-open-v3` | object_orange | 1.000 | 0.967 | 0.800 | 0.967 |
| `drawer-open-v3` | background | 0.900 | 0.967 | 0.867 | 0.900 |
| `drawer-open-v3` | lighting | 0.767 | 0.700 | 0.667 | 0.700 |
| `push-wall-v3` | original | 0.900 | 0.933 | 0.800 | 0.867 |
| `push-wall-v3` | object_cyan | 0.067 | 0.067 | 0.033 | 0.000 |
| `push-wall-v3` | object_magenta | 0.000 | 0.033 | 0.000 | 0.000 |
| `push-wall-v3` | object_orange | 0.300 | 0.367 | 0.400 | 0.433 |
| `push-wall-v3` | background | 0.600 | 0.533 | 0.400 | 0.500 |
| `push-wall-v3` | lighting | 0.733 | 0.633 | 0.700 | 0.533 |

## Change versus base, same appearance

| Task | Appearance | RTS-Calibrated | Ours-960D | Ours-PCA8 |
|---|---|---:|---:|---:|
| `plate-slide-v3` | original | 0.000 | 0.000 | 0.000 |
| `plate-slide-v3` | object_cyan | 0.133 | 0.567 | 0.400 |
| `plate-slide-v3` | object_magenta | 0.033 | 0.033 | 0.000 |
| `plate-slide-v3` | object_orange | 0.100 | 0.500 | 0.333 |
| `plate-slide-v3` | background | 0.067 | -0.033 | 0.067 |
| `plate-slide-v3` | lighting | 0.000 | 0.000 | -0.067 |
| `handle-pull-v3` | original | 0.367 | 0.500 | 0.500 |
| `handle-pull-v3` | object_cyan | 0.133 | 0.000 | 0.167 |
| `handle-pull-v3` | object_magenta | 0.000 | 0.067 | 0.300 |
| `handle-pull-v3` | object_orange | 0.100 | -0.033 | -0.100 |
| `handle-pull-v3` | background | 0.400 | 0.333 | 0.367 |
| `handle-pull-v3` | lighting | 0.167 | 0.533 | 0.367 |
| `reach-v3` | original | 0.000 | -0.167 | -0.233 |
| `reach-v3` | object_cyan | -0.033 | 0.167 | 0.067 |
| `reach-v3` | object_magenta | -0.100 | -0.033 | -0.100 |
| `reach-v3` | object_orange | 0.000 | 0.133 | 0.133 |
| `reach-v3` | background | -0.033 | -0.033 | -0.067 |
| `reach-v3` | lighting | 0.000 | -0.033 | -0.100 |
| `sweep-into-v3` | original | 0.133 | 0.200 | 0.333 |
| `sweep-into-v3` | object_cyan | 0.000 | 0.133 | 0.033 |
| `sweep-into-v3` | object_magenta | 0.000 | 0.200 | 0.333 |
| `sweep-into-v3` | object_orange | 0.000 | 0.067 | 0.167 |
| `sweep-into-v3` | background | 0.100 | 0.333 | 0.233 |
| `sweep-into-v3` | lighting | -0.200 | -0.167 | -0.100 |
| `drawer-open-v3` | original | 0.167 | 0.067 | 0.033 |
| `drawer-open-v3` | object_cyan | 0.000 | -0.167 | -0.133 |
| `drawer-open-v3` | object_magenta | 0.000 | -0.200 | -0.133 |
| `drawer-open-v3` | object_orange | -0.033 | -0.200 | -0.033 |
| `drawer-open-v3` | background | 0.067 | -0.033 | 0.000 |
| `drawer-open-v3` | lighting | -0.067 | -0.100 | -0.067 |
| `push-wall-v3` | original | 0.033 | -0.100 | -0.033 |
| `push-wall-v3` | object_cyan | 0.000 | -0.033 | -0.067 |
| `push-wall-v3` | object_magenta | 0.033 | 0.000 | 0.000 |
| `push-wall-v3` | object_orange | 0.067 | 0.100 | 0.133 |
| `push-wall-v3` | background | -0.067 | -0.200 | -0.100 |
| `push-wall-v3` | lighting | -0.100 | -0.033 | -0.200 |

## Change versus the original appearance

| Task | Appearance | Base | RTS-Calibrated | Ours-960D | Ours-PCA8 |
|---|---|---:|---:|---:|---:|
| `plate-slide-v3` | original | 0.000 | 0.000 | 0.000 | 0.000 |
| `plate-slide-v3` | object_cyan | -0.700 | -0.567 | -0.133 | -0.300 |
| `plate-slide-v3` | object_magenta | -0.033 | 0.000 | 0.000 | -0.033 |
| `plate-slide-v3` | object_orange | -0.633 | -0.533 | -0.133 | -0.300 |
| `plate-slide-v3` | background | -0.067 | 0.000 | -0.100 | 0.000 |
| `plate-slide-v3` | lighting | 0.000 | 0.000 | 0.000 | -0.067 |
| `handle-pull-v3` | original | 0.000 | 0.000 | 0.000 | 0.000 |
| `handle-pull-v3` | object_cyan | 0.000 | -0.233 | -0.500 | -0.333 |
| `handle-pull-v3` | object_magenta | 0.000 | -0.367 | -0.433 | -0.200 |
| `handle-pull-v3` | object_orange | 0.000 | -0.267 | -0.533 | -0.600 |
| `handle-pull-v3` | background | 0.200 | 0.233 | 0.033 | 0.067 |
| `handle-pull-v3` | lighting | -0.067 | -0.267 | -0.033 | -0.200 |
| `reach-v3` | original | 0.000 | 0.000 | 0.000 | 0.000 |
| `reach-v3` | object_cyan | -0.333 | -0.367 | 0.000 | -0.033 |
| `reach-v3` | object_magenta | -0.367 | -0.467 | -0.233 | -0.233 |
| `reach-v3` | object_orange | -0.433 | -0.433 | -0.133 | -0.067 |
| `reach-v3` | background | -0.133 | -0.167 | 0.000 | 0.033 |
| `reach-v3` | lighting | -0.100 | -0.100 | 0.033 | 0.033 |
| `sweep-into-v3` | original | 0.000 | 0.000 | 0.000 | 0.000 |
| `sweep-into-v3` | object_cyan | -0.200 | -0.333 | -0.267 | -0.500 |
| `sweep-into-v3` | object_magenta | -0.200 | -0.333 | -0.200 | -0.200 |
| `sweep-into-v3` | object_orange | 0.000 | -0.133 | -0.133 | -0.167 |
| `sweep-into-v3` | background | -0.100 | -0.133 | 0.033 | -0.200 |
| `sweep-into-v3` | lighting | 0.367 | 0.033 | 0.000 | -0.067 |
| `drawer-open-v3` | original | 0.000 | 0.000 | 0.000 | 0.000 |
| `drawer-open-v3` | object_cyan | 0.200 | 0.033 | -0.033 | 0.033 |
| `drawer-open-v3` | object_magenta | 0.200 | 0.033 | -0.067 | 0.033 |
| `drawer-open-v3` | object_orange | 0.200 | 0.000 | -0.067 | 0.133 |
| `drawer-open-v3` | background | 0.100 | 0.000 | 0.000 | 0.067 |
| `drawer-open-v3` | lighting | -0.033 | -0.267 | -0.200 | -0.133 |
| `push-wall-v3` | original | 0.000 | 0.000 | 0.000 | 0.000 |
| `push-wall-v3` | object_cyan | -0.833 | -0.867 | -0.767 | -0.867 |
| `push-wall-v3` | object_magenta | -0.900 | -0.900 | -0.800 | -0.867 |
| `push-wall-v3` | object_orange | -0.600 | -0.567 | -0.400 | -0.433 |
| `push-wall-v3` | background | -0.300 | -0.400 | -0.400 | -0.367 |
| `push-wall-v3` | lighting | -0.167 | -0.300 | -0.100 | -0.333 |

## Macro mean of task rates

| Appearance | Base | RTS-Calibrated | Ours-960D | Ours-PCA8 |
|---|---:|---:|---:|---:|
| original | 0.583 | 0.700 | 0.667 | 0.683 |
| object_cyan | 0.272 | 0.311 | 0.383 | 0.350 |
| object_magenta | 0.367 | 0.361 | 0.378 | 0.433 |
| object_orange | 0.339 | 0.378 | 0.433 | 0.444 |
| background | 0.533 | 0.622 | 0.594 | 0.617 |
| lighting | 0.583 | 0.550 | 0.617 | 0.556 |

