# Residual action memory

For a stored success, the residual is the expert chunk minus the base chunk at that observation. The query target is the query's own base prediction plus `lambda` times a retrieved residual. The base prediction and the residual use the same estimator: either the first-step field or a full unsteered denoising.

`lambda` is intended to be screened at `0.25`, `0.5`, and `1`. The correction can be XYZ, gripper, or both, and it can be limited to a prefix. In command space each step is shortened so its L2 stays within a bound, then the sum is clipped to `[-1, 1]`. The fraction shortened and the fraction clipped are returned with the target.

Parallel-only mode keeps the part of the XYZ residual along the current intended direction. A near-zero direction is not normalized; that step's parallel and perpendicular components are zero and the step is marked invalid.

Averaging the base chunk over several flow-noise samples is `average_base_prediction`. Variance across those samples is `prediction_variance`. Unit tests check that `base + residual` returns the expert, that the parallel split matches a hand example, and that a steered integration uses the first velocity once.

The bank is `results/cross_task_residual/residual_bank/first_step_n1.npz`, 31,261 rows aligned with the shared 50-episode bank. Each residual is the stored expert chunk minus one first-step base prediction, noise seed 0. Replaying the recorded actions reproduced the stored arm position on every row. The mean absolute residual is 0.167 in normalized action units, and the mean per-step L2 is 0.476.

The online screen uses the existing cross-task key, `lambda = 0.5`, both XYZ and gripper, and the first 10 steps. Replanning stays every 50 steps. The query target is the live first-step prediction plus that scaled residual. Eight tasks, 30 paired episodes, against the 33.8% frozen VLA (bootstrap 28.3–39.2%).

| Task | Residual | Base | Rescued | Lost | McNemar p |
|---|---:|---:|---:|---:|---:|
| stick-push-v3 | 1/30 | 2 | 0 | 1 | 1.0 |
| sweep-into-v3 | 11/30 | 10 | 3 | 2 | 1.0 |
| hand-insert-v3 | 5/30 | 4 | 3 | 2 | 1.0 |
| pick-place-wall-v3 | 14/30 | 6 | 8 | 0 | 0.0078 |
| coffee-push-v3 | 21/30 | 19 | 4 | 2 | 0.69 |
| assembly-v3 | 18/30 | 13 | 7 | 2 | 0.18 |
| plate-slide-v3 | 9/30 | 15 | 1 | 7 | 0.070 |
| peg-insert-side-v3 | 14/30 | 12 | 4 | 2 | 0.69 |

The macro rate is 38.8% (bootstrap 32.9–44.2%), 30 rescued and 18 lost, episode-pooled McNemar `p = 0.11`. The interval overlaps the base VLA. Pick-place-wall is the one clear gain. Plate-slide loses six successes. The mean logged correction norm is 1.16, 16.1% of command entries hit the clip limit, and 2.6% of steps were shortened by the magnitude bound.

Steering toward the retrieved action itself, with the same key and the same 10-step mask, was 47.5%. Adding a residual on top of the live prediction does not improve on that. `lambda` 0.25 and 1.0, gripper-only, and parallel-only corrections were not run.
