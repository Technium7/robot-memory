# Online adaptation under object-color shift

Attempt checkpoints are 0, 5, 10, 25, 50, and 100. Evaluation at each checkpoint is the same 30 `online_eval` episodes as the robustness screen. Memory is frozen during evaluation, and evaluation trajectories are not stored. Checkpoint 0 at acquisition seed 0 is the screen result for that method. The success threshold used for attempts-required is 0.5, fixed before these rollouts.

The five tasks are the frozen-roster holdouts used for the screen, without push-wall. Screen success did not add, drop, or reorder a task or a color. Colors are the three unseen object colors. Background and lighting are not in this step.

PCA-8 is the default representation. The 960-dimensional repeat is Ours-Continual only. RTS uses the frozen calibrated configuration and 960-D keys. RTS-Continual admits a target episode only after a verified success. The gate was not retuned. The shared memory ceiling is 150 episodes, fifo. That ceiling is 50 source demonstrations plus at most 100 target successes.

| Task | Why it is in the experiment |
|---|---|
| `plate-slide-v3` | medium, slide; first holdout task in the frozen medium roster |
| `handle-pull-v3` | hard, pull; first holdout task in the frozen hard roster |
| `reach-v3` | very hard, reach; the only holdout task in the frozen very-hard roster |
| `sweep-into-v3` | medium, sweep; next holdout task with a new manipulation family |
| `drawer-open-v3` | medium, drawer; next holdout task with a new manipulation family |

A blank cell is not finished. Frozen methods are evaluated once and the same rate is shown at every checkpoint because their memory does not change. No finished cell was dropped.

## Base

| Task | Color | Seed | a0 | a5 | a10 | a25 | a50 | a100 | AUC | Attempts to 0.5 | Successes at 100 | Source left | Target stored | Source fraction | Intervention |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plate-slide-v3` | object_cyan | 0 | 0.300 | 0.300 | 0.300 | 0.300 | 0.300 | 0.300 | 0.300 | not reached | 0 | 0 | 0 |  |  |
| `plate-slide-v3` | object_cyan | 1 | 0.300 | 0.300 | 0.300 | 0.300 | 0.300 | 0.300 | 0.300 | not reached | 0 | 0 | 0 |  |  |
| `plate-slide-v3` | object_cyan | 2 | 0.300 | 0.300 | 0.300 | 0.300 | 0.300 | 0.300 | 0.300 | not reached | 0 | 0 | 0 |  |  |
| `plate-slide-v3` | object_magenta | 0 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0 | 0 | 0 | 0 |  |  |
| `plate-slide-v3` | object_magenta | 1 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0 | 0 | 0 | 0 |  |  |
| `plate-slide-v3` | object_magenta | 2 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0 | 0 | 0 | 0 |  |  |
| `plate-slide-v3` | object_orange | 0 | 0.367 | 0.367 | 0.367 | 0.367 | 0.367 | 0.367 | 0.367 | not reached | 0 | 0 | 0 |  |  |
| `plate-slide-v3` | object_orange | 1 | 0.367 | 0.367 | 0.367 | 0.367 | 0.367 | 0.367 | 0.367 | not reached | 0 | 0 | 0 |  |  |
| `plate-slide-v3` | object_orange | 2 | 0.367 | 0.367 | 0.367 | 0.367 | 0.367 | 0.367 | 0.367 | not reached | 0 | 0 | 0 |  |  |
| `handle-pull-v3` | object_cyan | 0 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | not reached | 0 | 0 | 0 |  |  |
| `handle-pull-v3` | object_cyan | 1 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | not reached | 0 | 0 | 0 |  |  |
| `handle-pull-v3` | object_cyan | 2 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | not reached | 0 | 0 | 0 |  |  |
| `handle-pull-v3` | object_magenta | 0 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | not reached | 0 | 0 | 0 |  |  |
| `handle-pull-v3` | object_magenta | 1 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | not reached | 0 | 0 | 0 |  |  |
| `handle-pull-v3` | object_magenta | 2 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | not reached | 0 | 0 | 0 |  |  |
| `handle-pull-v3` | object_orange | 0 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | not reached | 0 | 0 | 0 |  |  |
| `handle-pull-v3` | object_orange | 1 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | not reached | 0 | 0 | 0 |  |  |
| `handle-pull-v3` | object_orange | 2 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | not reached | 0 | 0 | 0 |  |  |
| `reach-v3` | object_cyan | 0 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 | not reached | 0 | 0 | 0 |  |  |
| `reach-v3` | object_cyan | 1 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 | not reached | 0 | 0 | 0 |  |  |
| `reach-v3` | object_cyan | 2 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 | not reached | 0 | 0 | 0 |  |  |
| `reach-v3` | object_magenta | 0 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | not reached | 0 | 0 | 0 |  |  |
| `reach-v3` | object_magenta | 1 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | not reached | 0 | 0 | 0 |  |  |
| `reach-v3` | object_magenta | 2 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | not reached | 0 | 0 | 0 |  |  |
| `reach-v3` | object_orange | 0 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | not reached | 0 | 0 | 0 |  |  |
| `reach-v3` | object_orange | 1 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | not reached | 0 | 0 | 0 |  |  |
| `reach-v3` | object_orange | 2 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | not reached | 0 | 0 | 0 |  |  |
| `sweep-into-v3` | object_cyan | 0 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | not reached | 0 | 0 | 0 |  |  |
| `sweep-into-v3` | object_cyan | 1 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | not reached | 0 | 0 | 0 |  |  |
| `sweep-into-v3` | object_cyan | 2 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | not reached | 0 | 0 | 0 |  |  |
| `sweep-into-v3` | object_magenta | 0 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | not reached | 0 | 0 | 0 |  |  |
| `sweep-into-v3` | object_magenta | 1 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | not reached | 0 | 0 | 0 |  |  |
| `sweep-into-v3` | object_magenta | 2 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | not reached | 0 | 0 | 0 |  |  |
| `sweep-into-v3` | object_orange | 0 | 0.233 | 0.233 | 0.233 | 0.233 | 0.233 | 0.233 | 0.233 | not reached | 0 | 0 | 0 |  |  |
| `sweep-into-v3` | object_orange | 1 | 0.233 | 0.233 | 0.233 | 0.233 | 0.233 | 0.233 | 0.233 | not reached | 0 | 0 | 0 |  |  |
| `sweep-into-v3` | object_orange | 2 | 0.233 | 0.233 | 0.233 | 0.233 | 0.233 | 0.233 | 0.233 | not reached | 0 | 0 | 0 |  |  |
| `drawer-open-v3` | object_cyan | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 0 |  |  |
| `drawer-open-v3` | object_cyan | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 0 |  |  |
| `drawer-open-v3` | object_cyan | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 0 |  |  |
| `drawer-open-v3` | object_magenta | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 0 |  |  |
| `drawer-open-v3` | object_magenta | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 0 |  |  |
| `drawer-open-v3` | object_magenta | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 0 |  |  |
| `drawer-open-v3` | object_orange | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 0 |  |  |
| `drawer-open-v3` | object_orange | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 0 |  |  |
| `drawer-open-v3` | object_orange | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 0 |  |  |

## Ours-Frozen

| Task | Color | Seed | a0 | a5 | a10 | a25 | a50 | a100 | AUC | Attempts to 0.5 | Successes at 100 | Source left | Target stored | Source fraction | Intervention |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plate-slide-v3` | object_cyan | 0 | 0.700 | 0.700 | 0.700 | 0.700 | 0.700 | 0.700 | 0.700 | 0 | 0 | 50 | 0 | 1.000 |  |
| `plate-slide-v3` | object_cyan | 1 | 0.633 | 0.633 | 0.633 | 0.633 | 0.633 | 0.633 | 0.633 | 0 | 0 | 50 | 0 | 1.000 | 1.000 |
| `plate-slide-v3` | object_cyan | 2 | 0.633 | 0.633 | 0.633 | 0.633 | 0.633 | 0.633 | 0.633 | 0 | 0 | 50 | 0 | 1.000 | 1.000 |
| `plate-slide-v3` | object_magenta | 0 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0 | 0 | 50 | 0 | 1.000 |  |
| `plate-slide-v3` | object_magenta | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 50 | 0 | 1.000 | 1.000 |
| `plate-slide-v3` | object_magenta | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 50 | 0 | 1.000 | 1.000 |
| `plate-slide-v3` | object_orange | 0 | 0.700 | 0.700 | 0.700 | 0.700 | 0.700 | 0.700 | 0.700 | 0 | 0 | 50 | 0 | 1.000 |  |
| `plate-slide-v3` | object_orange | 1 | 0.700 | 0.700 | 0.700 | 0.700 | 0.700 | 0.700 | 0.700 | 0 | 0 | 50 | 0 | 1.000 | 1.000 |
| `plate-slide-v3` | object_orange | 2 | 0.800 | 0.800 | 0.800 | 0.800 | 0.800 | 0.800 | 0.800 | 0 | 0 | 50 | 0 | 1.000 | 1.000 |
| `handle-pull-v3` | object_cyan | 0 | 0.267 | 0.267 | 0.267 | 0.267 | 0.267 | 0.267 | 0.267 | not reached | 0 | 50 | 0 | 1.000 |  |
| `handle-pull-v3` | object_cyan | 1 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 | not reached | 0 | 50 | 0 | 1.000 | 1.000 |
| `handle-pull-v3` | object_cyan | 2 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | not reached | 0 | 50 | 0 | 1.000 | 1.000 |
| `handle-pull-v3` | object_magenta | 0 | 0.400 | 0.400 | 0.400 | 0.400 | 0.400 | 0.400 | 0.400 | not reached | 0 | 50 | 0 | 1.000 |  |
| `handle-pull-v3` | object_magenta | 1 | 0.333 | 0.333 | 0.333 | 0.333 | 0.333 | 0.333 | 0.333 | not reached | 0 | 50 | 0 | 1.000 | 1.000 |
| `handle-pull-v3` | object_magenta | 2 | 0.267 | 0.267 | 0.267 | 0.267 | 0.267 | 0.267 | 0.267 | not reached | 0 | 50 | 0 | 1.000 | 1.000 |
| `handle-pull-v3` | object_orange | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | not reached | 0 | 50 | 0 | 1.000 |  |
| `handle-pull-v3` | object_orange | 1 | 0.433 | 0.433 | 0.433 | 0.433 | 0.433 | 0.433 | 0.433 | not reached | 0 | 50 | 0 | 1.000 | 1.000 |
| `handle-pull-v3` | object_orange | 2 | 0.300 | 0.300 | 0.300 | 0.300 | 0.300 | 0.300 | 0.300 | not reached | 0 | 50 | 0 | 1.000 | 1.000 |
| `reach-v3` | object_cyan | 0 | 0.200 | 0.200 | 0.200 | 0.200 | 0.200 | 0.200 | 0.200 | not reached | 0 | 50 | 0 | 1.000 |  |
| `reach-v3` | object_cyan | 1 | 0.200 | 0.200 | 0.200 | 0.200 | 0.200 | 0.200 | 0.200 | not reached | 0 | 50 | 0 | 1.000 | 1.000 |
| `reach-v3` | object_cyan | 2 | 0.267 | 0.267 | 0.267 | 0.267 | 0.267 | 0.267 | 0.267 | not reached | 0 | 50 | 0 | 1.000 | 1.000 |
| `reach-v3` | object_magenta | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | not reached | 0 | 50 | 0 | 1.000 |  |
| `reach-v3` | object_magenta | 1 | 0.267 | 0.267 | 0.267 | 0.267 | 0.267 | 0.267 | 0.267 | not reached | 0 | 50 | 0 | 1.000 | 1.000 |
| `reach-v3` | object_magenta | 2 | 0.300 | 0.300 | 0.300 | 0.300 | 0.300 | 0.300 | 0.300 | not reached | 0 | 50 | 0 | 1.000 | 1.000 |
| `reach-v3` | object_orange | 0 | 0.167 | 0.167 | 0.167 | 0.167 | 0.167 | 0.167 | 0.167 | not reached | 0 | 50 | 0 | 1.000 |  |
| `reach-v3` | object_orange | 1 | 0.167 | 0.167 | 0.167 | 0.167 | 0.167 | 0.167 | 0.167 | not reached | 0 | 50 | 0 | 1.000 | 1.000 |
| `reach-v3` | object_orange | 2 | 0.167 | 0.167 | 0.167 | 0.167 | 0.167 | 0.167 | 0.167 | not reached | 0 | 50 | 0 | 1.000 | 1.000 |
| `sweep-into-v3` | object_cyan | 0 | 0.067 | 0.067 | 0.067 | 0.067 | 0.067 | 0.067 | 0.067 | not reached | 0 | 50 | 0 | 1.000 |  |
| `sweep-into-v3` | object_cyan | 1 | 0.167 | 0.167 | 0.167 | 0.167 | 0.167 | 0.167 | 0.167 | not reached | 0 | 50 | 0 | 1.000 | 1.000 |
| `sweep-into-v3` | object_cyan | 2 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | not reached | 0 | 50 | 0 | 1.000 | 1.000 |
| `sweep-into-v3` | object_magenta | 0 | 0.367 | 0.367 | 0.367 | 0.367 | 0.367 | 0.367 | 0.367 | not reached | 0 | 50 | 0 | 1.000 |  |
| `sweep-into-v3` | object_magenta | 1 | 0.267 | 0.267 | 0.267 | 0.267 | 0.267 | 0.267 | 0.267 | not reached | 0 | 50 | 0 | 1.000 | 1.000 |
| `sweep-into-v3` | object_magenta | 2 | 0.167 | 0.167 | 0.167 | 0.167 | 0.167 | 0.167 | 0.167 | not reached | 0 | 50 | 0 | 1.000 | 1.000 |
| `sweep-into-v3` | object_orange | 0 | 0.400 | 0.400 | 0.400 | 0.400 | 0.400 | 0.400 | 0.400 | not reached | 0 | 50 | 0 | 1.000 |  |
| `sweep-into-v3` | object_orange | 1 | 0.267 | 0.267 | 0.267 | 0.267 | 0.267 | 0.267 | 0.267 | not reached | 0 | 50 | 0 | 1.000 | 1.000 |
| `sweep-into-v3` | object_orange | 2 | 0.267 | 0.267 | 0.267 | 0.267 | 0.267 | 0.267 | 0.267 | not reached | 0 | 50 | 0 | 1.000 | 1.000 |
| `drawer-open-v3` | object_cyan | 0 | 0.867 | 0.867 | 0.867 | 0.867 | 0.867 | 0.867 | 0.867 | 0 | 0 | 50 | 0 | 1.000 |  |
| `drawer-open-v3` | object_cyan | 1 | 0.867 | 0.867 | 0.867 | 0.867 | 0.867 | 0.867 | 0.867 | 0 | 0 | 50 | 0 | 1.000 | 1.000 |
| `drawer-open-v3` | object_cyan | 2 | 0.900 | 0.900 | 0.900 | 0.900 | 0.900 | 0.900 | 0.900 | 0 | 0 | 50 | 0 | 1.000 | 1.000 |
| `drawer-open-v3` | object_magenta | 0 | 0.867 | 0.867 | 0.867 | 0.867 | 0.867 | 0.867 | 0.867 | 0 | 0 | 50 | 0 | 1.000 |  |
| `drawer-open-v3` | object_magenta | 1 | 0.800 | 0.800 | 0.800 | 0.800 | 0.800 | 0.800 | 0.800 | 0 | 0 | 50 | 0 | 1.000 | 1.000 |
| `drawer-open-v3` | object_magenta | 2 | 0.867 | 0.867 | 0.867 | 0.867 | 0.867 | 0.867 | 0.867 | 0 | 0 | 50 | 0 | 1.000 | 1.000 |
| `drawer-open-v3` | object_orange | 0 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0 | 0 | 50 | 0 | 1.000 |  |
| `drawer-open-v3` | object_orange | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 50 | 0 | 1.000 | 1.000 |
| `drawer-open-v3` | object_orange | 2 | 0.933 | 0.933 | 0.933 | 0.933 | 0.933 | 0.933 | 0.933 | 0 | 0 | 50 | 0 | 1.000 | 1.000 |

## Ours-Continual

| Task | Color | Seed | a0 | a5 | a10 | a25 | a50 | a100 | AUC | Attempts to 0.5 | Successes at 100 | Source left | Target stored | Source fraction | Intervention |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plate-slide-v3` | object_cyan | 0 | 0.700 | 0.533 | 0.500 | 0.433 | 0.467 | 0.433 | 0.464 | 0 | 54 | 50 | 54 | 0.001 | 1.000 |
| `plate-slide-v3` | object_cyan | 1 | 0.633 | 0.533 | 0.533 | 0.500 | 0.533 | 0.433 | 0.504 | 0 | 59 | 50 | 59 | 0.139 | 1.000 |
| `plate-slide-v3` | object_cyan | 2 | 0.633 | 0.433 | 0.533 | 0.533 | 0.533 | 0.533 | 0.531 | 0 | 65 | 50 | 65 | 0.137 | 1.000 |
| `plate-slide-v3` | object_magenta | 0 | 0.967 | 1.000 | 1.000 | 0.967 | 1.000 | 1.000 | 0.993 | 0 | 91 | 50 | 91 | 0.002 | 1.000 |
| `plate-slide-v3` | object_magenta | 1 | 1.000 | 0.900 | 0.967 | 1.000 | 1.000 | 0.967 | 0.983 | 0 | 96 | 50 | 96 | 0.139 | 1.000 |
| `plate-slide-v3` | object_magenta | 2 | 0.967 | 0.933 | 0.967 | 0.967 | 0.967 | 0.967 | 0.965 | 0 | 93 | 50 | 93 | 0.153 | 1.000 |
| `plate-slide-v3` | object_orange | 0 | 0.700 | 0.467 | 0.433 | 0.467 | 0.467 | 0.467 | 0.469 | 0 | 48 | 50 | 48 | 0.000 | 1.000 |
| `plate-slide-v3` | object_orange | 1 | 0.700 | 0.467 | 0.467 | 0.467 | 0.467 | 0.467 | 0.472 | 0 | 57 | 50 | 57 | 0.118 | 1.000 |
| `plate-slide-v3` | object_orange | 2 | 0.800 | 0.467 | 0.467 | 0.433 | 0.467 | 0.467 | 0.468 | 0 | 53 | 50 | 53 | 0.101 | 1.000 |
| `handle-pull-v3` | object_cyan | 0 | 0.267 | 0.200 | 0.233 | 0.233 | 0.400 | 0.467 | 0.353 | not reached | 30 | 50 | 30 | 0.830 | 1.000 |
| `handle-pull-v3` | object_cyan | 1 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 | 0.233 | 0.158 | not reached | 14 | 50 | 14 | 0.893 | 1.000 |
| `handle-pull-v3` | object_cyan | 2 | 0.100 | 0.200 | 0.200 | 0.200 | 0.067 | 0.167 | 0.139 | not reached | 23 | 50 | 23 | 0.792 | 1.000 |
| `handle-pull-v3` | object_magenta | 0 | 0.400 | 0.300 | 0.300 | 0.367 | 0.300 | 0.433 | 0.349 | not reached | 33 | 50 | 33 | 0.633 | 1.000 |
| `handle-pull-v3` | object_magenta | 1 | 0.367 | 0.300 | 0.200 | 0.167 | 0.333 | 0.367 | 0.294 | not reached | 18 | 50 | 18 | 0.894 | 1.000 |
| `handle-pull-v3` | object_magenta | 2 | 0.267 | 0.167 | 0.233 | 0.133 | 0.133 | 0.300 | 0.190 | not reached | 22 | 50 | 22 | 0.843 | 1.000 |
| `handle-pull-v3` | object_orange | 0 | 0.000 | 0.267 | 0.300 | 0.267 | 0.367 | 0.400 | 0.334 | not reached | 35 | 50 | 35 | 0.684 | 1.000 |
| `handle-pull-v3` | object_orange | 1 | 0.433 | 0.400 | 0.300 | 0.267 | 0.200 | 0.300 | 0.264 | not reached | 34 | 50 | 34 | 0.602 | 1.000 |
| `handle-pull-v3` | object_orange | 2 | 0.267 | 0.233 | 0.200 | 0.200 | 0.433 | 0.400 | 0.341 | not reached | 32 | 50 | 32 | 0.695 | 1.000 |
| `reach-v3` | object_cyan | 0 | 0.200 | 0.267 | 0.167 | 0.167 | 0.133 | 0.100 | 0.143 | not reached | 25 | 50 | 25 | 0.162 | 1.000 |
| `reach-v3` | object_cyan | 1 | 0.200 | 0.100 | 0.100 | 0.100 | 0.100 | 0.167 | 0.119 | not reached | 24 | 50 | 24 | 0.436 | 1.000 |
| `reach-v3` | object_cyan | 2 | 0.233 | 0.300 | 0.300 | 0.267 | 0.200 | 0.233 | 0.237 | not reached | 28 | 50 | 28 | 0.515 | 1.000 |
| `reach-v3` | object_magenta | 0 | 0.000 | 0.267 | 0.233 | 0.167 | 0.200 | 0.167 | 0.187 | not reached | 25 | 50 | 25 | 0.081 | 1.000 |
| `reach-v3` | object_magenta | 1 | 0.267 | 0.100 | 0.167 | 0.133 | 0.200 | 0.200 | 0.180 | not reached | 27 | 50 | 27 | 0.212 | 1.000 |
| `reach-v3` | object_magenta | 2 | 0.300 | 0.333 | 0.333 | 0.200 | 0.200 | 0.167 | 0.214 | not reached | 30 | 50 | 30 | 0.177 | 1.000 |
| `reach-v3` | object_orange | 0 | 0.167 | 0.167 | 0.100 | 0.067 | 0.067 | 0.067 | 0.077 | not reached | 14 | 50 | 14 | 0.229 | 1.000 |
| `reach-v3` | object_orange | 1 | 0.167 | 0.067 | 0.067 | 0.067 | 0.067 | 0.033 | 0.061 | not reached | 9 | 50 | 9 | 0.306 | 1.000 |
| `reach-v3` | object_orange | 2 | 0.200 | 0.167 | 0.167 | 0.200 | 0.067 | 0.100 | 0.120 | not reached | 14 | 50 | 14 | 0.555 | 1.000 |
| `sweep-into-v3` | object_cyan | 0 | 0.067 | 0.133 | 0.133 | 0.167 | 0.200 | 0.100 | 0.155 | not reached | 15 | 50 | 15 | 0.460 | 1.000 |
| `sweep-into-v3` | object_cyan | 1 | 0.200 | 0.267 | 0.167 | 0.100 | 0.133 | 0.100 | 0.130 | not reached | 11 | 50 | 11 | 0.212 | 1.000 |
| `sweep-into-v3` | object_cyan | 2 | 0.033 | 0.033 | 0.133 | 0.200 | 0.267 | 0.167 | 0.198 | not reached | 19 | 50 | 19 | 0.343 | 1.000 |
| `sweep-into-v3` | object_magenta | 0 | 0.367 | 0.433 | 0.367 | 0.233 | 0.267 | 0.233 | 0.273 | not reached | 30 | 50 | 30 | 0.247 | 1.000 |
| `sweep-into-v3` | object_magenta | 1 | 0.267 | 0.200 | 0.200 | 0.167 | 0.167 | 0.200 | 0.182 | not reached | 21 | 50 | 21 | 0.452 | 1.000 |
| `sweep-into-v3` | object_magenta | 2 | 0.167 | 0.167 | 0.167 | 0.233 | 0.200 | 0.200 | 0.201 | not reached | 26 | 50 | 26 | 0.288 | 1.000 |
| `sweep-into-v3` | object_orange | 0 | 0.400 | 0.433 | 0.267 | 0.267 | 0.467 | 0.333 | 0.370 | not reached | 38 | 50 | 38 | 0.144 | 1.000 |
| `sweep-into-v3` | object_orange | 1 | 0.267 | 0.333 | 0.300 | 0.333 | 0.300 | 0.233 | 0.291 | not reached | 34 | 50 | 34 | 0.243 | 1.000 |
| `sweep-into-v3` | object_orange | 2 | 0.267 | 0.333 | 0.200 | 0.200 | 0.300 | 0.300 | 0.271 | not reached | 35 | 50 | 35 | 0.272 | 1.000 |
| `drawer-open-v3` | object_cyan | 0 | 0.867 | 0.833 | 0.833 | 0.767 | 0.800 | 0.833 | 0.808 | 0 | 89 | 50 | 89 | 0.136 | 1.000 |
| `drawer-open-v3` | object_cyan | 1 | 0.867 | 0.867 | 0.867 | 0.800 | 0.833 | 0.833 | 0.833 | 0 | 93 | 50 | 93 | 0.429 | 1.000 |
| `drawer-open-v3` | object_cyan | 2 | 0.867 | 0.900 | 0.900 | 0.833 | 0.800 | 0.767 | 0.815 | 0 | 87 | 50 | 87 | 0.342 | 1.000 |
| `drawer-open-v3` | object_magenta | 0 | 0.867 | 0.833 | 0.867 | 0.833 | 0.800 | 0.833 | 0.825 | 0 | 87 | 50 | 87 | 0.156 | 1.000 |
| `drawer-open-v3` | object_magenta | 1 | 0.833 | 0.867 | 0.900 | 0.867 | 0.933 | 0.900 | 0.902 | 0 | 90 | 50 | 90 | 0.449 | 1.000 |
| `drawer-open-v3` | object_magenta | 2 | 0.867 | 0.867 | 0.800 | 0.867 | 1.000 | 1.000 | 0.943 | 0 | 92 | 50 | 92 | 0.380 | 1.000 |
| `drawer-open-v3` | object_orange | 0 | 0.967 | 0.967 | 1.000 | 0.967 | 0.967 | 1.000 | 0.978 | 0 | 99 | 50 | 99 | 0.169 | 1.000 |
| `drawer-open-v3` | object_orange | 1 | 1.000 | 0.967 | 1.000 | 0.967 | 1.000 | 0.933 | 0.975 | 0 | 96 | 50 | 96 | 0.357 | 1.000 |
| `drawer-open-v3` | object_orange | 2 | 0.933 | 1.000 | 0.967 | 1.000 | 0.967 | 1.000 | 0.983 | 0 | 97 | 50 | 97 | 0.377 | 1.000 |

## Ours-TargetOnly

| Task | Color | Seed | a0 | a5 | a10 | a25 | a50 | a100 | AUC | Attempts to 0.5 | Successes at 100 | Source left | Target stored | Source fraction | Intervention |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plate-slide-v3` | object_cyan | 0 | 0.300 | 0.500 | 0.467 | 0.533 | 0.500 | 0.533 | 0.507 | 5 | 54 | 0 | 54 | 0.000 | 1.000 |
| `plate-slide-v3` | object_cyan | 1 | 0.300 | 0.433 | 0.433 | 0.467 | 0.433 | 0.467 | 0.445 | not reached | 58 | 0 | 58 | 0.000 | 1.000 |
| `plate-slide-v3` | object_cyan | 2 | 0.300 | 0.433 | 0.467 | 0.433 | 0.400 | 0.467 | 0.429 | not reached | 62 | 0 | 62 | 0.000 | 1.000 |
| `plate-slide-v3` | object_magenta | 0 | 0.967 | 0.967 | 0.967 | 0.967 | 1.000 | 1.000 | 0.988 | 0 | 91 | 0 | 91 | 0.000 | 1.000 |
| `plate-slide-v3` | object_magenta | 1 | 0.967 | 0.933 | 0.967 | 1.000 | 1.000 | 0.967 | 0.984 | 0 | 91 | 0 | 91 | 0.000 | 1.000 |
| `plate-slide-v3` | object_magenta | 2 | 0.967 | 0.867 | 0.900 | 0.967 | 0.967 | 0.967 | 0.955 | 0 | 93 | 0 | 93 | 0.000 | 1.000 |
| `plate-slide-v3` | object_orange | 0 | 0.367 | 0.500 | 0.467 | 0.467 | 0.500 | 0.467 | 0.478 | 5 | 49 | 0 | 49 | 0.000 | 1.000 |
| `plate-slide-v3` | object_orange | 1 | 0.367 | 0.467 | 0.467 | 0.467 | 0.467 | 0.467 | 0.464 | not reached | 55 | 0 | 55 | 0.000 | 1.000 |
| `plate-slide-v3` | object_orange | 2 | 0.367 | 0.467 | 0.467 | 0.467 | 0.433 | 0.433 | 0.443 | not reached | 54 | 0 | 54 | 0.000 | 1.000 |
| `handle-pull-v3` | object_cyan | 0 | 0.100 | 0.100 | 0.133 | 0.067 | 0.000 | 0.000 | 0.034 | not reached | 1 | 0 | 1 | 0.000 | 1.000 |
| `handle-pull-v3` | object_cyan | 1 | 0.100 | 0.100 | 0.100 | 0.000 | 0.000 | 0.000 | 0.018 | not reached | 1 | 0 | 1 | 0.000 | 1.000 |
| `handle-pull-v3` | object_cyan | 2 | 0.100 | 0.100 | 0.100 | 0.100 | 0.067 | 0.100 | 0.087 | not reached | 4 | 0 | 4 | 0.000 | 1.000 |
| `handle-pull-v3` | object_magenta | 0 | 0.100 | 0.333 | 0.167 | 0.100 | 0.100 | 0.133 | 0.127 | not reached | 23 | 0 | 23 | 0.000 | 1.000 |
| `handle-pull-v3` | object_magenta | 1 | 0.100 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.003 | not reached | 1 | 0 | 1 | 0.000 | 1.000 |
| `handle-pull-v3` | object_magenta | 2 | 0.100 | 0.100 | 0.067 | 0.067 | 0.167 | 0.100 | 0.115 | not reached | 8 | 0 | 8 | 0.000 | 1.000 |
| `handle-pull-v3` | object_orange | 0 | 0.100 | 0.167 | 0.167 | 0.067 | 0.033 | 0.033 | 0.062 | not reached | 7 | 0 | 7 | 0.000 | 1.000 |
| `handle-pull-v3` | object_orange | 1 | 0.100 | 0.100 | 0.067 | 0.100 | 0.133 | 0.133 | 0.117 | not reached | 12 | 0 | 12 | 0.000 | 1.000 |
| `handle-pull-v3` | object_orange | 2 | 0.100 | 0.067 | 0.200 | 0.133 | 0.233 | 0.233 | 0.198 | not reached | 14 | 0 | 14 | 0.000 | 1.000 |
| `reach-v3` | object_cyan | 0 | 0.133 | 0.100 | 0.300 | 0.167 | 0.133 | 0.167 | 0.163 | not reached | 23 | 0 | 23 | 0.000 | 1.000 |
| `reach-v3` | object_cyan | 1 | 0.133 | 0.233 | 0.233 | 0.200 | 0.267 | 0.200 | 0.228 | not reached | 31 | 0 | 31 | 0.000 | 1.000 |
| `reach-v3` | object_cyan | 2 | 0.133 | 0.100 | 0.100 | 0.333 | 0.233 | 0.200 | 0.223 | not reached | 22 | 0 | 22 | 0.000 | 1.000 |
| `reach-v3` | object_magenta | 0 | 0.100 | 0.100 | 0.233 | 0.167 | 0.233 | 0.233 | 0.210 | not reached | 26 | 0 | 26 | 0.000 | 1.000 |
| `reach-v3` | object_magenta | 1 | 0.100 | 0.133 | 0.167 | 0.233 | 0.200 | 0.233 | 0.206 | not reached | 34 | 0 | 34 | 0.000 | 1.000 |
| `reach-v3` | object_magenta | 2 | 0.100 | 0.100 | 0.133 | 0.233 | 0.267 | 0.200 | 0.217 | not reached | 30 | 0 | 30 | 0.000 | 1.000 |
| `reach-v3` | object_orange | 0 | 0.033 | 0.033 | 0.033 | 0.067 | 0.100 | 0.067 | 0.073 | not reached | 14 | 0 | 14 | 0.000 | 1.000 |
| `reach-v3` | object_orange | 1 | 0.033 | 0.033 | 0.067 | 0.067 | 0.067 | 0.033 | 0.056 | not reached | 11 | 0 | 11 | 0.000 | 1.000 |
| `reach-v3` | object_orange | 2 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | not reached | 5 | 0 | 5 | 0.000 | 1.000 |
| `sweep-into-v3` | object_cyan | 0 | 0.033 | 0.000 | 0.000 | 0.067 | 0.033 | 0.067 | 0.043 | not reached | 8 | 0 | 8 | 0.000 | 1.000 |
| `sweep-into-v3` | object_cyan | 1 | 0.033 | 0.033 | 0.000 | 0.067 | 0.067 | 0.067 | 0.058 | not reached | 5 | 0 | 5 | 0.000 | 1.000 |
| `sweep-into-v3` | object_cyan | 2 | 0.033 | 0.067 | 0.033 | 0.067 | 0.067 | 0.067 | 0.062 | not reached | 12 | 0 | 12 | 0.000 | 1.000 |
| `sweep-into-v3` | object_magenta | 0 | 0.033 | 0.067 | 0.067 | 0.033 | 0.000 | 0.100 | 0.043 | not reached | 20 | 0 | 20 | 0.000 | 1.000 |
| `sweep-into-v3` | object_magenta | 1 | 0.033 | 0.033 | 0.033 | 0.033 | 0.100 | 0.067 | 0.067 | not reached | 7 | 0 | 7 | 0.000 | 1.000 |
| `sweep-into-v3` | object_magenta | 2 | 0.033 | 0.133 | 0.067 | 0.133 | 0.167 | 0.100 | 0.128 | not reached | 14 | 0 | 14 | 0.000 | 1.000 |
| `sweep-into-v3` | object_orange | 0 | 0.233 | 0.200 | 0.233 | 0.133 | 0.100 | 0.067 | 0.120 | not reached | 16 | 0 | 16 | 0.000 | 1.000 |
| `sweep-into-v3` | object_orange | 1 | 0.233 | 0.200 | 0.167 | 0.233 | 0.167 | 0.167 | 0.183 | not reached | 26 | 0 | 26 | 0.000 | 1.000 |
| `sweep-into-v3` | object_orange | 2 | 0.233 | 0.100 | 0.167 | 0.100 | 0.100 | 0.100 | 0.110 | not reached | 15 | 0 | 15 | 0.000 | 1.000 |
| `drawer-open-v3` | object_cyan | 0 | 1.000 | 0.800 | 0.800 | 0.867 | 0.867 | 0.900 | 0.868 | 0 | 91 | 0 | 91 | 0.000 | 1.000 |
| `drawer-open-v3` | object_cyan | 1 | 1.000 | 0.833 | 0.900 | 0.867 | 0.900 | 0.900 | 0.892 | 0 | 90 | 0 | 90 | 0.000 | 1.000 |
| `drawer-open-v3` | object_cyan | 2 | 1.000 | 0.967 | 0.933 | 0.833 | 0.867 | 0.867 | 0.875 | 0 | 89 | 0 | 89 | 0.000 | 1.000 |
| `drawer-open-v3` | object_magenta | 0 | 1.000 | 0.933 | 0.900 | 0.867 | 0.867 | 0.833 | 0.868 | 0 | 92 | 0 | 92 | 0.000 | 1.000 |
| `drawer-open-v3` | object_magenta | 1 | 1.000 | 0.933 | 1.000 | 0.900 | 0.867 | 0.900 | 0.902 | 0 | 95 | 0 | 95 | 0.000 | 1.000 |
| `drawer-open-v3` | object_magenta | 2 | 1.000 | 1.000 | 0.900 | 0.833 | 0.900 | 0.967 | 0.911 | 0 | 92 | 0 | 92 | 0.000 | 1.000 |
| `drawer-open-v3` | object_orange | 0 | 1.000 | 0.967 | 0.967 | 1.000 | 1.000 | 1.000 | 0.995 | 0 | 96 | 0 | 96 | 0.000 | 1.000 |
| `drawer-open-v3` | object_orange | 1 | 1.000 | 0.800 | 0.767 | 0.967 | 0.967 | 0.933 | 0.931 | 0 | 94 | 0 | 94 | 0.000 | 1.000 |
| `drawer-open-v3` | object_orange | 2 | 1.000 | 0.933 | 0.900 | 0.867 | 0.933 | 0.933 | 0.918 | 0 | 92 | 0 | 92 | 0.000 | 1.000 |

## RTS-Frozen

| Task | Color | Seed | a0 | a5 | a10 | a25 | a50 | a100 | AUC | Attempts to 0.5 | Successes at 100 | Source left | Target stored | Source fraction | Intervention |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plate-slide-v3` | object_cyan | 0 | 0.433 | 0.433 | 0.433 | 0.433 | 0.433 | 0.433 | 0.433 | not reached | 0 | 50 | 0 | 1.000 | 0.253 |
| `plate-slide-v3` | object_cyan | 1 | 0.400 | 0.400 | 0.400 | 0.400 | 0.400 | 0.400 | 0.400 | not reached | 0 | 50 | 0 | 1.000 | 0.253 |
| `plate-slide-v3` | object_cyan | 2 | 0.400 | 0.400 | 0.400 | 0.400 | 0.400 | 0.400 | 0.400 | not reached | 0 | 50 | 0 | 1.000 | 0.237 |
| `plate-slide-v3` | object_magenta | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 50 | 0 | 1.000 | 0.886 |
| `plate-slide-v3` | object_magenta | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 50 | 0 | 1.000 | 0.886 |
| `plate-slide-v3` | object_magenta | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 50 | 0 | 1.000 | 0.895 |
| `plate-slide-v3` | object_orange | 0 | 0.467 | 0.467 | 0.467 | 0.467 | 0.467 | 0.467 | 0.467 | not reached | 0 | 50 | 0 | 1.000 | 0.304 |
| `plate-slide-v3` | object_orange | 1 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0 | 0 | 50 | 0 | 1.000 | 0.340 |
| `plate-slide-v3` | object_orange | 2 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0 | 0 | 50 | 0 | 1.000 | 0.360 |
| `handle-pull-v3` | object_cyan | 0 | 0.233 | 0.233 | 0.233 | 0.233 | 0.233 | 0.233 | 0.233 | not reached | 0 | 50 | 0 | 1.000 | 1.000 |
| `handle-pull-v3` | object_cyan | 1 | 0.167 | 0.167 | 0.167 | 0.167 | 0.167 | 0.167 | 0.167 | not reached | 0 | 50 | 0 | 1.000 | 1.000 |
| `handle-pull-v3` | object_cyan | 2 | 0.300 | 0.300 | 0.300 | 0.300 | 0.300 | 0.300 | 0.300 | not reached | 0 | 50 | 0 | 1.000 | 1.000 |
| `handle-pull-v3` | object_magenta | 0 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | not reached | 0 | 50 | 0 | 1.000 | 1.000 |
| `handle-pull-v3` | object_magenta | 1 | 0.267 | 0.267 | 0.267 | 0.267 | 0.267 | 0.267 | 0.267 | not reached | 0 | 50 | 0 | 1.000 | 1.000 |
| `handle-pull-v3` | object_magenta | 2 | 0.233 | 0.233 | 0.233 | 0.233 | 0.233 | 0.233 | 0.233 | not reached | 0 | 50 | 0 | 1.000 | 1.000 |
| `handle-pull-v3` | object_orange | 0 | 0.200 | 0.200 | 0.200 | 0.200 | 0.200 | 0.200 | 0.200 | not reached | 0 | 50 | 0 | 1.000 | 1.000 |
| `handle-pull-v3` | object_orange | 1 | 0.233 | 0.233 | 0.233 | 0.233 | 0.233 | 0.233 | 0.233 | not reached | 0 | 50 | 0 | 1.000 | 1.000 |
| `handle-pull-v3` | object_orange | 2 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 | not reached | 0 | 50 | 0 | 1.000 | 1.000 |
| `reach-v3` | object_cyan | 0 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | not reached | 0 | 50 | 0 | 1.000 | 0.456 |
| `reach-v3` | object_cyan | 1 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | not reached | 0 | 50 | 0 | 1.000 | 0.484 |
| `reach-v3` | object_cyan | 2 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 | not reached | 0 | 50 | 0 | 1.000 | 0.458 |
| `reach-v3` | object_magenta | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | not reached | 0 | 50 | 0 | 1.000 | 0.009 |
| `reach-v3` | object_magenta | 1 | 0.167 | 0.167 | 0.167 | 0.167 | 0.167 | 0.167 | 0.167 | not reached | 0 | 50 | 0 | 1.000 | 0.643 |
| `reach-v3` | object_magenta | 2 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 | not reached | 0 | 50 | 0 | 1.000 | 0.809 |
| `reach-v3` | object_orange | 0 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | not reached | 0 | 50 | 0 | 1.000 | 0.451 |
| `reach-v3` | object_orange | 1 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | not reached | 0 | 50 | 0 | 1.000 | 0.487 |
| `reach-v3` | object_orange | 2 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | not reached | 0 | 50 | 0 | 1.000 | 0.492 |
| `sweep-into-v3` | object_cyan | 0 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | not reached | 0 | 50 | 0 | 1.000 | 0.967 |
| `sweep-into-v3` | object_cyan | 1 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | not reached | 0 | 50 | 0 | 1.000 | 0.944 |
| `sweep-into-v3` | object_cyan | 2 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | not reached | 0 | 50 | 0 | 1.000 | 0.941 |
| `sweep-into-v3` | object_magenta | 0 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | not reached | 0 | 50 | 0 | 1.000 | 0.879 |
| `sweep-into-v3` | object_magenta | 1 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 | not reached | 0 | 50 | 0 | 1.000 | 0.917 |
| `sweep-into-v3` | object_magenta | 2 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | not reached | 0 | 50 | 0 | 1.000 | 0.835 |
| `sweep-into-v3` | object_orange | 0 | 0.233 | 0.233 | 0.233 | 0.233 | 0.233 | 0.233 | 0.233 | not reached | 0 | 50 | 0 | 1.000 | 0.939 |
| `sweep-into-v3` | object_orange | 1 | 0.200 | 0.200 | 0.200 | 0.200 | 0.200 | 0.200 | 0.200 | not reached | 0 | 50 | 0 | 1.000 | 0.901 |
| `sweep-into-v3` | object_orange | 2 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 | 0.133 | not reached | 0 | 50 | 0 | 1.000 | 0.877 |
| `drawer-open-v3` | object_cyan | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 50 | 0 | 1.000 | 0.932 |
| `drawer-open-v3` | object_cyan | 1 | 0.933 | 0.933 | 0.933 | 0.933 | 0.933 | 0.933 | 0.933 | 0 | 0 | 50 | 0 | 1.000 | 0.880 |
| `drawer-open-v3` | object_cyan | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 50 | 0 | 1.000 | 0.900 |
| `drawer-open-v3` | object_magenta | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 50 | 0 | 1.000 | 0.910 |
| `drawer-open-v3` | object_magenta | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 50 | 0 | 1.000 | 0.920 |
| `drawer-open-v3` | object_magenta | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 50 | 0 | 1.000 | 0.920 |
| `drawer-open-v3` | object_orange | 0 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0 | 0 | 50 | 0 | 1.000 | 0.867 |
| `drawer-open-v3` | object_orange | 1 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0 | 0 | 50 | 0 | 1.000 | 0.837 |
| `drawer-open-v3` | object_orange | 2 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0 | 0 | 50 | 0 | 1.000 | 0.874 |

## RTS-Continual

| Task | Color | Seed | a0 | a5 | a10 | a25 | a50 | a100 | AUC | Attempts to 0.5 | Successes at 100 | Source left | Target stored | Source fraction | Intervention |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plate-slide-v3` | object_cyan | 0 | 0.433 | 0.433 | 0.367 | 0.367 | 0.367 | 0.400 | 0.380 | not reached | 42 | 50 | 42 | 0.017 | 0.881 |
| `plate-slide-v3` | object_cyan | 1 | 0.400 | 0.400 | 0.433 | 0.433 | 0.433 | 0.467 | 0.439 | not reached | 48 | 50 | 48 | 0.055 | 0.870 |
| `plate-slide-v3` | object_cyan | 2 | 0.400 | 0.400 | 0.400 | 0.433 | 0.467 | 0.433 | 0.440 | not reached | 46 | 50 | 46 | 0.063 | 0.874 |
| `plate-slide-v3` | object_magenta | 0 | 1.000 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0.968 | 0 | 90 | 50 | 90 | 0.014 | 0.984 |
| `plate-slide-v3` | object_magenta | 1 | 1.000 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0.968 | 0 | 96 | 50 | 96 | 0.137 | 0.986 |
| `plate-slide-v3` | object_magenta | 2 | 1.000 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0.968 | 0 | 94 | 50 | 94 | 0.124 | 0.986 |
| `plate-slide-v3` | object_orange | 0 | 0.467 | 0.400 | 0.400 | 0.433 | 0.433 | 0.433 | 0.429 | not reached | 44 | 50 | 44 | 0.014 | 0.842 |
| `plate-slide-v3` | object_orange | 1 | 0.500 | 0.433 | 0.433 | 0.400 | 0.400 | 0.400 | 0.407 | 0 | 53 | 50 | 53 | 0.077 | 0.870 |
| `plate-slide-v3` | object_orange | 2 | 0.500 | 0.433 | 0.400 | 0.400 | 0.433 | 0.433 | 0.425 | 0 | 46 | 50 | 46 | 0.068 | 0.853 |
| `handle-pull-v3` | object_cyan | 0 | 0.233 | 0.267 | 0.267 | 0.200 | 0.300 | 0.333 | 0.282 | not reached | 12 | 50 | 12 | 0.739 | 0.998 |
| `handle-pull-v3` | object_cyan | 1 | 0.133 | 0.233 | 0.200 | 0.300 | 0.233 | 0.267 | 0.249 | not reached | 18 | 50 | 18 | 0.749 | 0.997 |
| `handle-pull-v3` | object_cyan | 2 | 0.300 | 0.267 | 0.300 | 0.300 | 0.233 | 0.233 | 0.257 | not reached | 17 | 50 | 17 | 0.785 | 0.999 |
| `handle-pull-v3` | object_magenta | 0 | 0.100 | 0.233 | 0.100 | 0.200 | 0.333 | 0.233 | 0.247 | not reached | 28 | 50 | 28 | 0.514 | 0.999 |
| `handle-pull-v3` | object_magenta | 1 | 0.233 | 0.367 | 0.433 | 0.267 | 0.300 | 0.367 | 0.325 | not reached | 21 | 50 | 21 | 0.606 | 1.000 |
| `handle-pull-v3` | object_magenta | 2 | 0.233 | 0.200 | 0.233 | 0.233 | 0.300 | 0.267 | 0.265 | not reached | 25 | 50 | 25 | 0.550 | 0.999 |
| `handle-pull-v3` | object_orange | 0 | 0.200 | 0.267 | 0.267 | 0.267 | 0.333 | 0.233 | 0.282 | not reached | 28 | 50 | 28 | 0.596 | 1.000 |
| `handle-pull-v3` | object_orange | 1 | 0.300 | 0.300 | 0.300 | 0.300 | 0.300 | 0.467 | 0.342 | not reached | 24 | 50 | 24 | 0.718 | 1.000 |
| `handle-pull-v3` | object_orange | 2 | 0.200 | 0.233 | 0.300 | 0.467 | 0.300 | 0.367 | 0.344 | not reached | 29 | 50 | 29 | 0.589 | 1.000 |
| `reach-v3` | object_cyan | 0 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | not reached | 18 | 50 | 18 | 0.443 | 0.535 |
| `reach-v3` | object_cyan | 1 | 0.133 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.101 | not reached | 22 | 50 | 22 | 0.455 | 0.573 |
| `reach-v3` | object_cyan | 2 | 0.133 | 0.133 | 0.100 | 0.100 | 0.133 | 0.100 | 0.115 | not reached | 18 | 50 | 18 | 0.494 | 0.570 |
| `reach-v3` | object_magenta | 0 | 0.000 | 0.167 | 0.133 | 0.133 | 0.100 | 0.100 | 0.111 | not reached | 21 | 50 | 21 | 0.362 | 0.650 |
| `reach-v3` | object_magenta | 1 | 0.167 | 0.167 | 0.133 | 0.133 | 0.100 | 0.100 | 0.115 | not reached | 23 | 50 | 23 | 0.330 | 0.801 |
| `reach-v3` | object_magenta | 2 | 0.133 | 0.100 | 0.133 | 0.133 | 0.100 | 0.133 | 0.119 | not reached | 19 | 50 | 19 | 0.641 | 0.840 |
| `reach-v3` | object_orange | 0 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | not reached | 8 | 50 | 8 | 0.714 | 0.477 |
| `reach-v3` | object_orange | 1 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | not reached | 6 | 50 | 6 | 0.364 | 0.559 |
| `reach-v3` | object_orange | 2 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | not reached | 2 | 50 | 2 | 0.979 | 0.498 |
| `sweep-into-v3` | object_cyan | 0 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | 0.033 | not reached | 4 | 50 | 4 | 0.498 | 0.992 |
| `sweep-into-v3` | object_cyan | 1 | 0.033 | 0.033 | 0.033 | 0.067 | 0.067 | 0.067 | 0.061 | not reached | 6 | 50 | 6 | 0.314 | 0.980 |
| `sweep-into-v3` | object_cyan | 2 | 0.033 | 0.000 | 0.000 | 0.033 | 0.000 | 0.000 | 0.007 | not reached | 6 | 50 | 6 | 0.622 | 0.983 |
| `sweep-into-v3` | object_magenta | 0 | 0.033 | 0.067 | 0.067 | 0.067 | 0.033 | 0.033 | 0.045 | not reached | 11 | 50 | 11 | 0.652 | 0.977 |
| `sweep-into-v3` | object_magenta | 1 | 0.133 | 0.100 | 0.067 | 0.033 | 0.033 | 0.033 | 0.043 | not reached | 8 | 50 | 8 | 0.610 | 0.970 |
| `sweep-into-v3` | object_magenta | 2 | 0.133 | 0.100 | 0.100 | 0.100 | 0.067 | 0.067 | 0.080 | not reached | 10 | 50 | 10 | 0.560 | 0.963 |
| `sweep-into-v3` | object_orange | 0 | 0.233 | 0.233 | 0.267 | 0.200 | 0.200 | 0.233 | 0.217 | not reached | 23 | 50 | 23 | 0.504 | 0.985 |
| `sweep-into-v3` | object_orange | 1 | 0.167 | 0.167 | 0.200 | 0.200 | 0.233 | 0.167 | 0.202 | not reached | 19 | 50 | 19 | 0.548 | 0.952 |
| `sweep-into-v3` | object_orange | 2 | 0.167 | 0.200 | 0.233 | 0.167 | 0.267 | 0.233 | 0.229 | not reached | 18 | 50 | 18 | 0.684 | 0.975 |
| `drawer-open-v3` | object_cyan | 0 | 1.000 | 0.900 | 0.900 | 0.933 | 0.967 | 0.967 | 0.951 | 0 | 94 | 50 | 94 | 0.099 | 0.973 |
| `drawer-open-v3` | object_cyan | 1 | 0.967 | 0.867 | 0.900 | 0.867 | 0.933 | 0.967 | 0.922 | 0 | 93 | 50 | 93 | 0.230 | 0.970 |
| `drawer-open-v3` | object_cyan | 2 | 0.967 | 0.900 | 0.900 | 0.933 | 0.933 | 0.933 | 0.929 | 0 | 93 | 50 | 93 | 0.216 | 0.960 |
| `drawer-open-v3` | object_magenta | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 99 | 50 | 99 | 0.035 | 0.985 |
| `drawer-open-v3` | object_magenta | 1 | 1.000 | 0.933 | 0.967 | 1.000 | 1.000 | 1.000 | 0.993 | 0 | 90 | 50 | 90 | 0.189 | 0.983 |
| `drawer-open-v3` | object_magenta | 2 | 1.000 | 0.967 | 1.000 | 0.967 | 1.000 | 0.933 | 0.975 | 0 | 93 | 50 | 93 | 0.181 | 0.987 |
| `drawer-open-v3` | object_orange | 0 | 0.967 | 0.900 | 0.933 | 0.967 | 0.967 | 0.933 | 0.952 | 0 | 99 | 50 | 99 | 0.048 | 0.979 |
| `drawer-open-v3` | object_orange | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.967 | 0.992 | 0 | 96 | 50 | 96 | 0.205 | 0.977 |
| `drawer-open-v3` | object_orange | 2 | 0.900 | 0.967 | 0.967 | 0.967 | 0.933 | 1.000 | 0.961 | 0 | 97 | 50 | 97 | 0.198 | 0.966 |

## Ours-Continual-960D

| Task | Color | Seed | a0 | a5 | a10 | a25 | a50 | a100 | AUC | Attempts to 0.5 | Successes at 100 | Source left | Target stored | Source fraction | Intervention |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plate-slide-v3` | object_cyan | 0 | 0.867 | 0.533 | 0.433 | 0.467 | 0.467 | 0.500 | 0.485 | 0 | 53 | 50 | 53 | 0.000 | 1.000 |
| `plate-slide-v3` | object_cyan | 1 | 0.867 | 0.533 | 0.533 | 0.467 | 0.533 | 0.433 | 0.503 | 0 | 61 | 50 | 61 | 0.083 | 1.000 |
| `plate-slide-v3` | object_cyan | 2 | 0.867 | 0.433 | 0.467 | 0.433 | 0.433 | 0.433 | 0.448 | 0 | 57 | 50 | 57 | 0.076 | 1.000 |
| `plate-slide-v3` | object_magenta | 0 | 1.000 | 0.833 | 1.000 | 1.000 | 1.000 | 1.000 | 0.992 | 0 | 92 | 50 | 92 | 0.000 | 1.000 |
| `plate-slide-v3` | object_magenta | 1 | 1.000 | 0.800 | 0.933 | 0.967 | 0.967 | 0.967 | 0.956 | 0 | 93 | 50 | 93 | 0.108 | 1.000 |
| `plate-slide-v3` | object_magenta | 2 | 1.000 | 0.867 | 0.933 | 0.933 | 1.000 | 1.000 | 0.973 | 0 | 92 | 50 | 92 | 0.114 | 1.000 |
| `plate-slide-v3` | object_orange | 0 | 0.867 | 0.467 | 0.433 | 0.467 | 0.433 | 0.467 | 0.461 | 0 | 49 | 50 | 49 | 0.000 | 1.000 |
| `plate-slide-v3` | object_orange | 1 | 0.867 | 0.467 | 0.467 | 0.467 | 0.467 | 0.467 | 0.477 | 0 | 57 | 50 | 57 | 0.075 | 1.000 |
| `plate-slide-v3` | object_orange | 2 | 0.867 | 0.433 | 0.433 | 0.433 | 0.433 | 0.433 | 0.444 | 0 | 55 | 50 | 55 | 0.071 | 1.000 |
| `handle-pull-v3` | object_cyan | 0 | 0.100 | 0.100 | 0.100 | 0.100 | 0.200 | 0.267 | 0.179 | not reached | 26 | 50 | 26 | 0.558 | 1.000 |
| `handle-pull-v3` | object_cyan | 1 | 0.100 | 0.100 | 0.067 | 0.133 | 0.100 | 0.100 | 0.103 | not reached | 22 | 50 | 22 | 0.697 | 1.000 |
| `handle-pull-v3` | object_cyan | 2 | 0.200 | 0.133 | 0.100 | 0.100 | 0.167 | 0.167 | 0.146 | not reached | 19 | 50 | 19 | 0.715 | 1.000 |
| `handle-pull-v3` | object_magenta | 0 | 0.167 | 0.100 | 0.100 | 0.067 | 0.233 | 0.400 | 0.220 | not reached | 35 | 50 | 35 | 0.503 | 1.000 |
| `handle-pull-v3` | object_magenta | 1 | 0.267 | 0.200 | 0.133 | 0.200 | 0.100 | 0.333 | 0.191 | not reached | 20 | 50 | 20 | 0.729 | 1.000 |
| `handle-pull-v3` | object_magenta | 2 | 0.233 | 0.167 | 0.200 | 0.167 | 0.133 | 0.133 | 0.151 | not reached | 27 | 50 | 27 | 0.469 | 1.000 |
| `handle-pull-v3` | object_orange | 0 | 0.067 | 0.500 | 0.267 | 0.300 | 0.367 | 0.433 | 0.359 | 5 | 43 | 50 | 43 | 0.524 | 1.000 |
| `handle-pull-v3` | object_orange | 1 | 0.400 | 0.400 | 0.400 | 0.267 | 0.333 | 0.367 | 0.340 | not reached | 32 | 50 | 32 | 0.610 | 1.000 |
| `handle-pull-v3` | object_orange | 2 | 0.333 | 0.433 | 0.300 | 0.400 | 0.267 | 0.367 | 0.332 | not reached | 46 | 50 | 46 | 0.498 | 1.000 |
| `reach-v3` | object_cyan | 0 | 0.300 | 0.267 | 0.267 | 0.100 | 0.167 | 0.133 | 0.163 | not reached | 30 | 50 | 30 | 0.097 | 1.000 |
| `reach-v3` | object_cyan | 1 | 0.267 | 0.300 | 0.300 | 0.233 | 0.200 | 0.200 | 0.223 | not reached | 29 | 50 | 29 | 0.189 | 1.000 |
| `reach-v3` | object_cyan | 2 | 0.367 | 0.367 | 0.300 | 0.167 | 0.200 | 0.167 | 0.207 | not reached | 34 | 50 | 34 | 0.313 | 1.000 |
| `reach-v3` | object_magenta | 0 | 0.067 | 0.300 | 0.333 | 0.233 | 0.267 | 0.267 | 0.263 | not reached | 29 | 50 | 29 | 0.041 | 1.000 |
| `reach-v3` | object_magenta | 1 | 0.300 | 0.333 | 0.367 | 0.300 | 0.267 | 0.267 | 0.287 | not reached | 36 | 50 | 36 | 0.185 | 1.000 |
| `reach-v3` | object_magenta | 2 | 0.300 | 0.400 | 0.400 | 0.267 | 0.333 | 0.233 | 0.304 | not reached | 39 | 50 | 39 | 0.174 | 1.000 |
| `reach-v3` | object_orange | 0 | 0.167 | 0.100 | 0.033 | 0.033 | 0.067 | 0.067 | 0.061 | not reached | 16 | 50 | 16 | 0.126 | 1.000 |
| `reach-v3` | object_orange | 1 | 0.100 | 0.133 | 0.100 | 0.067 | 0.067 | 0.067 | 0.074 | not reached | 18 | 50 | 18 | 0.293 | 1.000 |
| `reach-v3` | object_orange | 2 | 0.267 | 0.200 | 0.200 | 0.067 | 0.067 | 0.067 | 0.092 | not reached | 12 | 50 | 12 | 0.267 | 1.000 |
| `sweep-into-v3` | object_cyan | 0 | 0.167 | 0.167 | 0.200 | 0.167 | 0.100 | 0.167 | 0.145 | not reached | 20 | 50 | 20 | 0.248 | 1.000 |
| `sweep-into-v3` | object_cyan | 1 | 0.200 | 0.100 | 0.067 | 0.033 | 0.000 | 0.000 | 0.023 | not reached | 8 | 50 | 8 | 0.233 | 1.000 |
| `sweep-into-v3` | object_cyan | 2 | 0.100 | 0.167 | 0.167 | 0.100 | 0.067 | 0.100 | 0.098 | not reached | 10 | 50 | 10 | 0.364 | 1.000 |
| `sweep-into-v3` | object_magenta | 0 | 0.233 | 0.233 | 0.267 | 0.233 | 0.233 | 0.233 | 0.237 | not reached | 30 | 50 | 30 | 0.037 | 1.000 |
| `sweep-into-v3` | object_magenta | 1 | 0.200 | 0.067 | 0.067 | 0.100 | 0.067 | 0.033 | 0.068 | not reached | 14 | 50 | 14 | 0.249 | 1.000 |
| `sweep-into-v3` | object_magenta | 2 | 0.233 | 0.233 | 0.233 | 0.233 | 0.233 | 0.333 | 0.258 | not reached | 27 | 50 | 27 | 0.513 | 1.000 |
| `sweep-into-v3` | object_orange | 0 | 0.300 | 0.333 | 0.300 | 0.300 | 0.333 | 0.233 | 0.297 | not reached | 37 | 50 | 37 | 0.151 | 1.000 |
| `sweep-into-v3` | object_orange | 1 | 0.267 | 0.133 | 0.133 | 0.167 | 0.200 | 0.167 | 0.177 | not reached | 24 | 50 | 24 | 0.278 | 1.000 |
| `sweep-into-v3` | object_orange | 2 | 0.267 | 0.267 | 0.300 | 0.233 | 0.233 | 0.100 | 0.209 | not reached | 35 | 50 | 35 | 0.313 | 1.000 |
| `drawer-open-v3` | object_cyan | 0 | 0.833 | 0.800 | 0.800 | 0.833 | 0.800 | 0.800 | 0.807 | 0 | 90 | 50 | 90 | 0.073 | 1.000 |
| `drawer-open-v3` | object_cyan | 1 | 0.800 | 0.767 | 0.800 | 0.800 | 0.800 | 0.800 | 0.798 | 0 | 89 | 50 | 89 | 0.227 | 1.000 |
| `drawer-open-v3` | object_cyan | 2 | 0.800 | 0.900 | 0.900 | 0.833 | 0.833 | 0.800 | 0.834 | 0 | 91 | 50 | 91 | 0.212 | 1.000 |
| `drawer-open-v3` | object_magenta | 0 | 0.800 | 0.767 | 0.800 | 0.833 | 0.833 | 0.800 | 0.818 | 0 | 91 | 50 | 91 | 0.022 | 1.000 |
| `drawer-open-v3` | object_magenta | 1 | 0.800 | 0.800 | 0.800 | 0.833 | 0.800 | 0.833 | 0.815 | 0 | 87 | 50 | 87 | 0.200 | 1.000 |
| `drawer-open-v3` | object_magenta | 2 | 0.800 | 0.800 | 0.833 | 0.833 | 0.833 | 0.833 | 0.831 | 0 | 90 | 50 | 90 | 0.177 | 1.000 |
| `drawer-open-v3` | object_orange | 0 | 0.800 | 0.733 | 0.733 | 0.733 | 0.733 | 0.733 | 0.735 | 0 | 85 | 50 | 85 | 0.116 | 1.000 |
| `drawer-open-v3` | object_orange | 1 | 0.767 | 0.733 | 0.733 | 0.733 | 0.733 | 0.733 | 0.734 | 0 | 81 | 50 | 81 | 0.188 | 1.000 |
| `drawer-open-v3` | object_orange | 2 | 0.700 | 0.800 | 0.733 | 0.767 | 0.733 | 0.733 | 0.743 | 0 | 82 | 50 | 82 | 0.231 | 1.000 |

## Macro success

Mean success over `plate-slide-v3`, `handle-pull-v3`, `reach-v3`, `sweep-into-v3`, and `drawer-open-v3`, and over seeds 0, 1, and 2. Each rate is 30 `online_eval` episodes. Every finished cell is included. Frozen methods were evaluated once, so the checkpoint-0 rate is repeated at later checkpoints. Methods stay in protocol order.

| Method | Color | a0 | a5 | a10 | a25 | a50 | a100 |
|---|---|---:|---:|---:|---:|---:|---:|
| Base | object_cyan | 0.313 | 0.313 | 0.313 | 0.313 | 0.313 | 0.313 |
| Base | object_magenta | 0.440 | 0.440 | 0.440 | 0.440 | 0.440 | 0.440 |
| Base | object_orange | 0.347 | 0.347 | 0.347 | 0.347 | 0.347 | 0.347 |
| Ours-Frozen | object_cyan | 0.402 | 0.402 | 0.402 | 0.402 | 0.402 | 0.402 |
| Ours-Frozen | object_magenta | 0.524 | 0.524 | 0.524 | 0.524 | 0.524 | 0.524 |
| Ours-Frozen | object_orange | 0.484 | 0.484 | 0.484 | 0.484 | 0.484 | 0.484 |
| Ours-Continual | object_cyan | 0.400 | 0.382 | 0.382 | 0.362 | 0.373 | 0.371 |
| Ours-Continual | object_magenta | 0.527 | 0.511 | 0.513 | 0.487 | 0.513 | 0.529 |
| Ours-Continual | object_orange | 0.484 | 0.449 | 0.416 | 0.411 | 0.440 | 0.433 |
| Ours-TargetOnly | object_cyan | 0.313 | 0.320 | 0.333 | 0.338 | 0.322 | 0.333 |
| Ours-TargetOnly | object_magenta | 0.440 | 0.442 | 0.438 | 0.436 | 0.456 | 0.453 |
| Ours-TargetOnly | object_orange | 0.347 | 0.338 | 0.344 | 0.344 | 0.351 | 0.340 |
| RTS-Frozen | object_cyan | 0.353 | 0.353 | 0.353 | 0.353 | 0.353 | 0.353 |
| RTS-Frozen | object_magenta | 0.478 | 0.478 | 0.478 | 0.478 | 0.478 | 0.478 |
| RTS-Frozen | object_orange | 0.373 | 0.373 | 0.373 | 0.373 | 0.373 | 0.373 |
| RTS-Continual | object_cyan | 0.353 | 0.338 | 0.336 | 0.347 | 0.353 | 0.360 |
| RTS-Continual | object_magenta | 0.478 | 0.487 | 0.484 | 0.478 | 0.484 | 0.478 |
| RTS-Continual | object_orange | 0.380 | 0.376 | 0.387 | 0.391 | 0.393 | 0.398 |
| Ours-Continual-960D | object_cyan | 0.456 | 0.378 | 0.367 | 0.331 | 0.338 | 0.338 |
| Ours-Continual-960D | object_magenta | 0.493 | 0.460 | 0.493 | 0.480 | 0.487 | 0.511 |
| Ours-Continual-960D | object_orange | 0.469 | 0.409 | 0.371 | 0.362 | 0.364 | 0.362 |

