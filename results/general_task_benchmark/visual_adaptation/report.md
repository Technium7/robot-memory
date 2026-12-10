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
| `plate-slide-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |

## Ours-Frozen

| Task | Color | Seed | a0 | a5 | a10 | a25 | a50 | a100 | AUC | Attempts to 0.5 | Successes at 100 | Source left | Target stored | Source fraction | Intervention |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plate-slide-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |

## Ours-Continual

| Task | Color | Seed | a0 | a5 | a10 | a25 | a50 | a100 | AUC | Attempts to 0.5 | Successes at 100 | Source left | Target stored | Source fraction | Intervention |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plate-slide-v3` | object_cyan | 0 | 0.700 |  |  |  |  |  |  |  |  | 50 | 1 |  |  |
| `plate-slide-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |

## Ours-TargetOnly

| Task | Color | Seed | a0 | a5 | a10 | a25 | a50 | a100 | AUC | Attempts to 0.5 | Successes at 100 | Source left | Target stored | Source fraction | Intervention |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plate-slide-v3` | object_cyan | 0 | 0.300 |  |  |  |  |  |  |  |  | 0 | 1 |  |  |
| `plate-slide-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |

## RTS-Frozen

| Task | Color | Seed | a0 | a5 | a10 | a25 | a50 | a100 | AUC | Attempts to 0.5 | Successes at 100 | Source left | Target stored | Source fraction | Intervention |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plate-slide-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |

## RTS-Continual

| Task | Color | Seed | a0 | a5 | a10 | a25 | a50 | a100 | AUC | Attempts to 0.5 | Successes at 100 | Source left | Target stored | Source fraction | Intervention |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plate-slide-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |

## Ours-Continual-960D

| Task | Color | Seed | a0 | a5 | a10 | a25 | a50 | a100 | AUC | Attempts to 0.5 | Successes at 100 | Source left | Target stored | Source fraction | Intervention |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plate-slide-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `plate-slide-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `handle-pull-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `reach-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `sweep-into-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_cyan | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_cyan | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_cyan | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_magenta | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_magenta | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_magenta | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_orange | 0 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_orange | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `drawer-open-v3` | object_orange | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |

