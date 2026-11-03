# Task-specific memory steering

Each task has its own Last-H compressor. The compressor reads the masked mean of the final VLM layer's attention output before `o_proj`, maps it to a 64-D L2-normalized embedding, and is trained with the original soft-DTW contrastive loss at horizon 16. SmolVLA stays the frozen `lerobot/smolvla_metaworld` checkpoint. Memory banks use the 50 held-out `memory_pool` demonstrations and the existing 50-step normalized action chunks. Steering retrieves the top-1 cosine neighbor and mixes flow velocities with `gamma(t) = t^2` and `beta = 1`. Cosine does not scale the steering gain.

Push-wall reuses the existing dataset, the existing Last-H checkpoint (`sha256 34e118de3fa99773200bf4e9fc0b4df80ede581a7ee52d296162ff013ae14f5c`), and the published square-schedule top-1 run. Its expert reference is the existing same-scene oracle, which used `gamma = t^0.5`. Peg-insert-side and bin-picking were collected with the same role sizes, camera, and action normalization. Their expert reference uses `gamma = t^2`, matching the memory conditions. A 20-episode pilot was run before the 100-episode table. Intervals are 95% Wilson intervals.

| Task | Base | Random memory | Task-specific Last-H | Expert reference |
|---|---|---|---|---|
| Push-wall | 75/100 [0.657, 0.825] | 16/100 [0.101, 0.244] | 85/100 [0.767, 0.907] | 98/100 [0.930, 0.994] |
| Peg-insert-side | 36/100 [0.273, 0.458] | 15/100 [0.093, 0.233] | 38/100 [0.291, 0.478] | 36/100 [0.273, 0.458] |
| Bin-picking | 57/100 [0.472, 0.663] | 33/100 [0.246, 0.427] | 58/100 [0.482, 0.672] | 68/100 [0.583, 0.763] |

The push-wall expert used `gamma = t^0.5`. The peg-insert-side and bin-picking rows above use `gamma = t^2`. On peg-insert-side that schedule is the wrong reference: the same expert prior with `gamma = t^0.5` reaches 79/100. The schedule comparison is in the next section.

## Paired outcomes against the base policy

Counts are matched on episode id.

| Task | Method | Rescued | Newly failed | Both success | Both failure |
|---|---|---:|---:|---:|---:|
| Push-wall | Last-H | 15 | 5 | 70 | 10 |
| Push-wall | Random | 2 | 61 | 14 | 23 |
| Peg-insert-side | Last-H | 14 | 12 | 24 | 50 |
| Peg-insert-side | Random | 2 | 23 | 13 | 62 |
| Bin-picking | Last-H | 14 | 13 | 44 | 29 |
| Bin-picking | Random | 14 | 38 | 19 | 29 |

On push-wall, Last-H still converts more base failures than it creates. On peg-insert-side and bin-picking the rescues and the new failures nearly cancel, so the success rate stays inside the base interval. Random memory removes successes on every task.

## Peg-insert-side expert schedules

The same 100 episodes, the same scripted expert prior, and `beta = 1`. Only `gamma(t)` changes. `t^0.5` keeps steering toward the expert chunk late in the denoising. `t^2` is strong only while the sample is still mostly noise, which is the schedule used for retrieved memory on push-wall.

| gamma | Successes | 95% Wilson interval | Mean steps | Versus base |
|---|---|---|---:|---|
| none (base) | 36/100 | [0.273, 0.458] | 356.5 | — |
| `t^0.1` | 92/100 | [0.850, 0.959] | 137.4 | rescued 56, newly failed 0 |
| `t^0.2` | 90/100 | [0.826, 0.945] | 145.2 | rescued 55, newly failed 1 |
| `t^0.3` | 88/100 | [0.802, 0.930] | 151.7 | rescued 53, newly failed 1 |
| `t^0.4` | 86/100 | [0.779, 0.915] | 161.1 | rescued 51, newly failed 1 |
| `t^0.5` | 79/100 | [0.700, 0.858] | 188.7 | rescued 44, newly failed 1 |
| `t` | 49/100 | [0.394, 0.587] | 302.9 | rescued 21, newly failed 8 |
| `t^2` | 36/100 | [0.273, 0.458] | 353.4 | rescued 11, newly failed 11 |

The scripted expert itself fails on 8 of these 100 resets, and neither the base policy nor any expert schedule succeeds on those 8. `t^0.1` succeeds on all 92 resets where that demonstration succeeded, and it causes no new failures. Smaller exponents keep the expert prior later in the denoising, and success rises monotonically from `t^2` to `t^0.1`. The same powers with the shared Last-H memory prior are in `reports/multitask/shared.md`. Holding a retrieved chunk that long does not reproduce this curve.

## What the rates say

Compressed memory steering does not transfer as a uniform gain. Push-wall repeats the known result: Last-H top-1 with `gamma = t^2` moves success from 75/100 to 85/100. Peg-insert-side stays at 38/100 against a 36/100 base. The same-scene expert is also 36/100 when it uses this square schedule, and 79/100 when it uses `t^0.5`. The schedule that helps a retrieved push-wall chunk lets go of the privileged peg expert before that prior can finish the insertion. Bin-picking's expert does help, 68/100 against a 57/100 base, but task-specific Last-H only reaches 58/100. Retrieval is working in the narrow sense that every Last-H query on these task-specific banks comes from the current task and the mean top-1 cosine is 0.983 on peg-insert-side and 0.993 on bin-picking. The retrieved chunk is simply not a strong enough prior under `gamma = t^2`.

The 20-episode pilots agreed with that ordering: peg-insert-side was 8/20 base, 2/20 random, 9/20 Last-H, 9/20 expert; bin-picking was 10/20 base, 1/20 random, 10/20 Last-H, 10/20 expert.

## Rollout length

| Task | Method | Mean steps | Mean wall seconds | Mean top-1 cosine |
|---|---|---:|---:|---:|
| Push-wall | Base | 186.3 | — | — |
| Push-wall | Random | 434.9 | 3.5 | — |
| Push-wall | Last-H | 145.1 | — | 0.989 |
| Push-wall | Expert (`t^0.5`) | 88.8 | — | — |
| Peg-insert-side | Base | 356.5 | 2.5 | — |
| Peg-insert-side | Random | 444.8 | 3.2 | — |
| Peg-insert-side | Last-H | 356.7 | 2.4 | 0.983 |
| Peg-insert-side | Expert (`t^2`) | 353.4 | 2.4 | — |
| Bin-picking | Base | 294.1 | 2.1 | — |
| Bin-picking | Random | 375.2 | 2.6 | — |
| Bin-picking | Last-H | 283.7 | 2.0 | 0.993 |
| Bin-picking | Expert (`t^2`) | 242.9 | 1.7 | — |

Wall time is the closed-loop rollout, including the environment step. Push-wall base and Last-H come from the earlier session and did not record it. Random is slower because most episodes run to the 500-step limit.

## Checkpoints and banks

| Task | Checkpoint | Train episodes | Windows | Best epoch | Val DTW | sha256 |
|---|---|---:|---:|---:|---:|---|
| Push-wall | `compressor_push_wall` | 200 | existing split | 45 | 0.0880 | `34e118de3fa99773200bf4e9fc0b4df80ede581a7ee52d296162ff013ae14f5c` |
| Peg-insert-side | `compressor_peg_insert_side` | 200 | 4577 | 84 | 0.2549 | `690de2c8005ea79a84e43d43dcc99362de0cedfe0cf5c82ab0f3aed3cb77f1fe` |
| Bin-picking | `compressor_bin_picking` | 200 | 5397 | 25 | 0.1430 | `e42e9887234ae2f539f098e438d14bee5ca78f4c98cd1945e00e9723edd5fd8e` |

`tau_z` is the established value 0.2. `tau_A` is the median training DTW of that task. Memory banks are 50 source demonstrations and 856, 1300, and 1360 stored action windows for push-wall, peg-insert-side, and bin-picking. Those demonstrations are disjoint from `compressor_train`, `compressor_val`, `retrieval_test`, and `online_eval`.

Peg-insert-side resets vary in object and target position. Bin-picking varies in object position; the goal and `_target_pos` stay fixed, so the manifest accepts that pattern instead of requiring a moving target. New episode ids include the task name (`peg-insert-side-v3-000000`). Push-wall keeps `pw-######` and `data/kv_push_wall`.

## Rollout videos

- Peg-insert-side Last-H success: `peg-insert-side-v3-000331`, seed 50365, 108 steps, `results/multitask/task_specific/compressor_peg_insert_side/steering/videos/last_h_m50_peg-insert-side-v3-000331.mp4`
- Peg-insert-side Last-H failure: `peg-insert-side-v3-000330`, seed 50364, 500 steps, `results/multitask/task_specific/compressor_peg_insert_side/steering/videos/last_h_m50_peg-insert-side-v3-000330.mp4`
- Bin-picking Last-H success: `bin-picking-v3-000331`, seed 50331, 108 steps, `results/multitask/task_specific/compressor_bin_picking/steering/videos/last_h_m50_bin-picking-v3-000331.mp4`
- Bin-picking Last-H failure: `bin-picking-v3-000330`, seed 50330, 500 steps, `results/multitask/task_specific/compressor_bin_picking/steering/videos/last_h_m50_bin-picking-v3-000330.mp4`

The same directories contain the matched base, random, and expert videos for those episodes.
