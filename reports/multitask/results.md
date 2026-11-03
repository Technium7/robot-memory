# Multi-task memory results

SmolVLA stays the frozen `lerobot/smolvla_metaworld` checkpoint. The compressor is Last-H: the masked mean of the final VLM layer's attention output before `o_proj`, mapped to a 64-D L2-normalized embedding and trained with soft-DTW at horizon 16. Steering retrieves one chunk by cosine similarity and mixes flow velocities with `beta = 1`. Push-wall memory steering uses `gamma(t) = t^2`. Peg-insert-side uses `gamma(t) = t^0.5` unless a schedule comparison says otherwise. Each memory bank below is built from 50 `memory_pool` demonstrations that were not used to train or validate the compressor.

## Memory size at 50 episodes

A bank entry is one action window, not one episode. Windows are taken every 4 steps and only where 16 future actions remain. The deployed chunk is 50 steps. Each key is a 64-D float16 vector, 128 bytes. The on-disk file is larger because it also stores the action chunk.

| Task | Source episodes | Stored windows | Windows per episode | Key bytes | Bank file |
|---|---:|---:|---:|---:|---:|
| Push-wall | 50 | 856 | 17.1 | 128 | 0.17 MiB |
| Peg-insert-side | 50 | 1300 | 26.0 | 128 | 0.28 MiB |
| Bin-picking | 50 | 1360 | 27.2 | 128 | 0.28 MiB |

Peg-insert-side and bin-picking demonstrations are longer, so the same 50 episodes produce more windows. The task-specific compressor and the shared compressor store the same windows for a task. Only the 64-D keys differ. A mixed bank of all three pools has 150 source episodes and 3516 windows (0.72 MiB). A balanced mix of 50 source episodes has 1143 windows.

The peg-insert-side pool was then extended with 150 additional scripted successes, disjoint from training, validation, retrieval test, and the 100 held-out evaluation episodes. The larger banks keep the original 50 as a prefix.

| Peg episodes | Stored windows | Bank file |
|---:|---:|---:|
| 50 | 1300 | 0.28 MiB |
| 100 | 2524 | 0.53 MiB |
| 150 | 3690 | 0.78 MiB |
| 200 | 4968 | 1.05 MiB |

## What changed the success rate

Push-wall is the only task where compressed retrieval clearly beats the base policy. Task-specific Last-H with `t^2` scores 85/100 against a 75/100 base, rescuing 15 episodes and losing 5. The shared compressor, retrieving from the same 856 push-wall windows, scores 84/100. A compressor that never trained on push-wall still scores 81/100 when it is given push-wall memories.

Peg-insert-side does not move. The base policy is 36/100. Task-specific Last-H is 38/100 and the shared compressor is 36/100 at `t^2`, 39/100 at `t^0.5`. Paired with the base policy, `t^0.5` rescues 24 episodes and loses 21. Bin-picking's task-specific compressor is 58/100 against a 57/100 base. The shared compressor reaches 65/100 there, the one online gain from sharing. Random chunks from the same banks hurt every task: 16/100, 15/100, and 33/100.

The same-scene expert is a different prior. On peg-insert-side the scripted expert fails on 8 of 100 resets, and no controller succeeds on those 8. On the other 92, success depends on how long the expert chunk is held:

| gamma | Peg expert | Shared Last-H on the peg bank |
|---|---|---|
| `t^2` | 36/100 | 36/100 |
| `t` | 49/100 | — |
| `t^0.5` | 79/100 | 39/100 |
| `t^0.4` | 86/100 | 34/100 |
| `t^0.3` | 88/100 | 33/100 |
| `t^0.2` | 90/100 | 30/100 |
| `t^0.1` | 92/100 | 24/100 |

`t^0.1` solves every peg reset whose expert demonstration succeeded and causes no new failures. The same change makes retrieved memory worse. Mean rollout length for the shared compressor grows from 359 steps at `t^2` to 410 at `t^0.1`, while the expert length falls from 353 to 137. A correct prior should be held. An approximate retrieved prior should be released.

## More peg memory, still Last-H

The shared Last-H compressor, with no command correction, retrieves from the peg bank and steers with `t^0.5`. The held-out set is the same 100 `online_eval` episodes. The base policy on that set is 36/100.

| Memory episodes | Stored windows | Success | Versus base | Mean steps | ms per sim step | ms per policy query | Retrieval |
|---:|---:|---|---|---:|---:|---:|---:|
| 50 | 1300 | 39/100 [0.300, 0.488] | rescued 24, lost 21 | 360 | 7.12 | 350 | 0.11 ms |
| 100 | 2524 | 50/100 [0.404, 0.596] | rescued 29, lost 15 | 319 | 6.94 | 337 | 0.11 ms |
| 150 | 3690 | 50/100 [0.404, 0.596] | rescued 28, lost 14 | 329 | 6.93 | 337 | 0.11 ms |
| 200 | 4968 | 55/100 [0.452, 0.644] | rescued 29, lost 10 | 300 | 7.09 | 342 | 0.11 ms |

Going from 50 to 200 stored episodes raises success from 39/100 to 55/100. The same Last-H model and `t^0.5` schedule were then continued to 500 episodes. The added demonstrations stay out of training, validation, retrieval test, and the 100 held-out evaluation episodes. Each larger bank keeps the smaller one as a prefix.

| Memory episodes | Stored windows | Success | Versus base | Mean steps |
|---:|---:|---|---|---:|
| 50 | 1300 | 39/100 [0.300, 0.488] | rescued 24, lost 21 | 360 |
| 100 | 2524 | 50/100 [0.404, 0.596] | rescued 29, lost 15 | 319 |
| 150 | 3690 | 50/100 [0.404, 0.596] | rescued 28, lost 14 | 329 |
| 200 | 4968 | 55/100 [0.452, 0.644] | rescued 29, lost 10 | 300 |
| 250 | 6217 | 60/100 [0.502, 0.691] | rescued 33, lost 9 | 273 |
| 300 | 7290 | 62/100 [0.522, 0.709] | rescued 36, lost 10 | 279 |
| 350 | 8451 | 56/100 [0.462, 0.653] | rescued 33, lost 13 | 300 |
| 400 | 9642 | 57/100 [0.472, 0.663] | rescued 32, lost 11 | 291 |
| 450 | 10696 | 61/100 [0.512, 0.700] | rescued 34, lost 9 | 267 |
| 500 | 11962 | 65/100 [0.553, 0.736] | rescued 37, lost 8 | 258 |

The steep rise is from 50 to 100 episodes. After 250 episodes the rate stays in the mid-50s to mid-60s, with a dip at 350 and 400 that sits inside the neighboring intervals. Five hundred episodes is the best point, 65/100, and it is still below the same-scene expert at `t^0.5`, which is 79/100. The curve has not flattened. The last point is the highest, and its interval [0.553, 0.736] still overlaps 300 episodes [0.522, 0.709].

On this 200-episode bank the exponent was also swept symmetrically around `t^1`, on a log scale: `t^0.25`, `t^0.5`, `t^1`, `t^2`, and `t^4`. A smaller exponent keeps the retrieved chunk in the flow later. Peg's base rate is 36/100, much lower than push-wall's 75/100, so the guess was that peg wants a smaller exponent than the push-wall choice `t^2`. Cosine was not used to set the exponent in this sweep.

| gamma | Success | Versus base | Mean steps |
|---|---|---|---:|
| `t^0.25` | 56/100 [0.462, 0.653] | rescued 30, lost 10 | 293 |
| `t^0.5` | 55/100 [0.452, 0.644] | rescued 29, lost 10 | 300 |
| `t^1` | 52/100 [0.423, 0.615] | rescued 22, lost 6 | 301 |
| `t^2` | 41/100 [0.319, 0.508] | rescued 12, lost 7 | 336 |
| `t^4` | 39/100 [0.300, 0.488] | rescued 9, lost 6 | 347 |

The ordering matches the guess on this side of `t^1`. Exponents above 1, including the push-wall schedule `t^2`, give back most of the memory gain and finish near the 36/100 base. Exponents below 1 are better, but `t^0.25` and `t^0.5` are the same result on 100 episodes: 56 against 55, with overlapping intervals. More steering helps until it stops helping. It does not keep rising as the exponent falls.

The closed-loop time does not grow with the bank. A policy query costs about 340 ms, and one simulated control step costs about 7 ms. SmolVLA produces 50 actions per query, and Meta-World's control rate in this environment is 80 Hz, so those 50 actions cover 625 ms of rollout. The query finishes inside that budget. The cosine lookup itself stays at 0.11 ms from 1300 windows through 4968 windows. The VLM forward pass is the cost. A 200-episode peg bank is fast enough for this rollout.

## Translation and rotation do not fix the approximate memory

Two shared compressors add a head that predicts an xyz shift and a z rotation of the retrieved command. One also predicts a scale. The retrieval loss is still soft-DTW. The head is trained on same-task pairs to match the least-squares alignment of their 16-step raw commands. At steering, with `t^0.5`, that prediction rewrites the 50-step chunk. The gripper is unchanged.

| Compressor | Success |
|---|---|
| Shared Last-H | 39/100 [0.300, 0.488] |
| xyz shift and z rotation | 11/100 [0.063, 0.186] |
| xyz shift, z rotation, and scale | 4/100 [0.016, 0.098] |

Retrieval is not the failure. Validation DTW stays near 0.18, against 0.176 for the uncorrected shared model, and the chosen memories are still peg demonstrations. The commands are deltas, not poses. A displaced hole is not a constant added to every delta, but that is the correction the head is trained to emit. The fit between two different 16-step windows is large: on the rigid rollouts the mean absolute shift is 0.42 action units per command and the mean absolute rotation is 0.43 rad. The scaled head multiplies the deltas by 0.76. Over 50 steps, a 0.42 per-step shift integrates to about 21 action units. The training windows were 16 steps, where the same shift integrates to about 6.7. The predicted shift also varies. Its per-episode standard deviation is about 0.60, 0.37, and 0.25 on x, y, and z. The 11 rigid successes have a larger mean absolute shift (0.51) than the failures (0.42), so the damage is not confined to an over-corrected tail.

`t^0.5` then keeps the rewritten chunk late in the denoising. That schedule raises the expert from 36/100 to 79/100 because the expert chunk is the right trajectory. Applied to a retrieved chunk that has been rotated and shifted away from the selected demonstration, it makes the prior worse than leaving the chunk alone.

## Sharing and mixed banks

A shared embedding space is usable. On separate banks it matches task-specific push-wall and peg-insert-side performance and improves bin-picking. In a bank that mixes all three tasks, 83% to 97% of retrieved chunks still come from the current task. Cross-task chunks remain high-cosine, about 0.94 to 0.98 against 0.98 to 0.99 for the correct task, and they are not interchangeable. Push-wall's cross-task choices come from peg-insert-side, and bin-picking's come from peg-insert-side. Filtering the mixed bank to the current task matches the separate task bank. A compressor trained without one task can use that task's memories for push-wall (81/100) and bin-picking (58/100). On peg-insert-side the held-out compressor falls to 28/100, below the 36/100 base. That negative transfer was left as measured. The soft-DTW loss was not changed.

Task-specific tables, paired counts, and videos are in `reports/multitask/task_specific.md`. The shared-compressor runs are in `reports/multitask/shared.md`.
