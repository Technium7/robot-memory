# Shared multi-task compressor

One Last-H compressor was trained on the pooled `compressor_train` splits: 200 push-wall, 200 peg-insert-side, and 200 bin-picking demonstrations. Validation is the pooled `compressor_val` splits and is not used for gradients. The architecture, soft-DTW loss, horizon 16, 64-D L2-normalized embedding, AdamW settings, and frozen SmolVLA checkpoint match the task-specific runs. Each training batch draws the same number of windows from every task, so peg-insert-side and bin-picking do not dominate just because they produce more windows (4577 and 5397) than push-wall.

No task label, task embedding, or task-classification loss was added. Mixed-batch comparisons use the same normalized action representation. Training finished without a loss change: best epoch 44, validation mean DTW 0.1759, seed 42. That validation DTW is retrieval inside the mixed validation pool, so it is not on the same scale as a single-task validation DTW. The external feature standardizer was fit on this combined training split only (`standardizer_sha256` in the checkpoint sidecar) and is not applied on top of the compressor LayerNorm, which is the same normalization the task-specific models use.

Checkpoint `shared_last_h_64d`, sha256 `86053208b500a28dc0f99ca17ba6acfe6c0b7b32c9aa0684533290119dcf1848`. Every shared-bank key was embedded with this file. Task-specific keys were not copied into those banks.

## Task-specific compressor versus shared compressor

Condition A is the stage-1 compressor and its own 50-demonstration bank. Condition B encodes those same memory-pool episodes with the shared checkpoint and still retrieves only inside the task. Offline DTW is top-1 cosine retrieval on `retrieval_test`, scored on the 16-step training horizon.

| Task | A success | B success | A retrieval DTW | B retrieval DTW |
|---|---|---|---:|---:|
| Push-wall | 85/100 [0.767, 0.907] | 84/100 [0.756, 0.899] | 0.0846 | 0.0929 |
| Peg-insert-side | 38/100 [0.291, 0.478] | 36/100 [0.273, 0.458] | 0.3529 | 0.3451 |
| Bin-picking | 58/100 [0.482, 0.672] | 65/100 [0.553, 0.736] | 0.1627 | 0.1675 |

Peg-insert-side was also run with the shared compressor and the same peg-only bank while `gamma(t) = t^p` moved toward a constant prior. The same-scene expert, on these episodes, rises from 36/100 at `t^2` to 92/100 at `t^0.1`. Retrieved memory does the opposite:

| gamma | Shared Last-H | Versus base | Same-scene expert |
|---|---|---|---|
| `t^2` | 36/100 [0.273, 0.458] | rescued 13, lost 13 | 36/100 [0.273, 0.458] |
| `t^0.5` | 39/100 [0.300, 0.488] | rescued 24, lost 21 | 79/100 [0.700, 0.858] |
| `t^0.4` | 34/100 [0.255, 0.437] | rescued 20, lost 22 | 86/100 [0.779, 0.915] |
| `t^0.3` | 33/100 [0.246, 0.427] | rescued 19, lost 22 | 88/100 [0.802, 0.930] |
| `t^0.2` | 30/100 [0.219, 0.396] | rescued 17, lost 23 | 90/100 [0.826, 0.945] |
| `t^0.1` | 24/100 [0.167, 0.332] | rescued 12, lost 24 | 92/100 [0.850, 0.959] |

Mean rollout length for shared Last-H goes from 359 steps at `t^2` to 410 at `t^0.1`. The expert length falls from 353 to 137. Keeping a retrieved peg chunk in the flow for longer makes more episodes worse, while the same change makes the privileged expert solve every reset whose scripted demonstration succeeded.

`t^0.5` is the default steering schedule for peg-insert-side. Push-wall memory steering stays at `t^2`.

## Command correction on peg-insert-side

Two more shared Last-H compressors keep the soft-DTW retrieval loss and add a head on the query and memory embeddings. The head is supervised, on same-task pairs only, by the least-squares xyz shift, z rotation, and optional scale that align one training window's raw commands with the other. At steering, that prediction is applied to the retrieved 50-step chunk before the `t^0.5` flow mix. The gripper is not changed. The shift is added to every xyz command after the rotation and scale.

| Compressor | What it predicts | Success | Versus base | Versus shared Last-H |
|---|---|---|---|---|
| Shared Last-H | retrieval only | 39/100 [0.300, 0.488] | rescued 24, lost 21 | — |
| Shared Last-H + rigid correction | xyz shift and z rotation | 11/100 [0.063, 0.186] | rescued 5, lost 30 | rescued 6, lost 34 |
| Shared Last-H + similarity correction | xyz shift, z rotation, and scale | 4/100 [0.016, 0.098] | rescued 3, lost 35 | rescued 4, lost 39 |

Validation retrieval DTW is 0.1863 for the rigid head and 0.1903 for the similarity head, against 0.1759 for the baseline shared compressor, so retrieval did not collapse. The retrieved chunks still come from the peg bank. The drop happens when the retrieved command is rewritten.

The stored actions are xyz deltas plus a gripper, not a pose. A hole a few centimeters away is not a constant added to every delta. The training target treats it as one. For each same-task pair of 16-step windows it takes the per-step shift, z rotation, and optional scale that minimize raw xyz error. Windows from different moments are not the same motion, so that fit is large. On the rigid rollouts the mean absolute shift is 0.42 action units per command and the mean absolute rotation is 0.43 rad. The similarity run also scales the deltas by 0.76 on average. Across the standard deviation of the predicted shift, the correction varies from episode to episode. It is not one fixed bias. On the rigid run the successes, the minority, have a larger mean absolute shift (0.51) than the failures (0.42), so the head is not failing only by over-correcting the hard scenes.

A 0.42 shift on every step of the deployed 50-step chunk integrates to about 21 action units. The same per-step shift on a 16-step training window integrates to about 6.7. `t^0.5` then keeps that rewritten chunk late in the denoising. That is useful for the same-scene expert, which is the right trajectory and scores 79/100. It is harmful for a retrieved chunk that has been rotated and shifted away from the demonstration that retrieval selected. Checkpoints: rigid sha256 `d2b2787692637219` prefix, epoch 40; similarity sha256 `240d6b40fbc3058d` prefix, epoch 40.

A and B use 856, 1300, and 1360 stored windows from the same 50 demonstrations. Recall@1 on the retrieval split is 0.119 versus 0.142 on push-wall, 0.159 versus 0.161 on peg-insert-side, and 0.178 versus 0.199 on bin-picking (A versus B).

Sharing the training data does not erase the push-wall gain: B is 84/100, one episode under A, and both sit above the 75/100 base. Peg-insert-side stays on the base rate. Bin-picking is the one task where the shared compressor is ahead of the task-specific one online (65/100 versus 58/100) even though its retrieval DTW is slightly worse. Paired with the base policy, shared steering rescues 15 and loses 6 push-wall episodes, rescues 13 and loses 13 peg-insert-side episodes, and rescues 16 and loses 8 bin-picking episodes.

## Mixed-task retrieval

The shared bank is the concatenation of the three condition-B banks. A task filter over that bank returns the same episode and timestep as the separate task bank on held-out probe queries (`results/multitask/shared/banks/filter_parity.json`). An 8-episode online check of the filtered bank agreed with condition B on 7/8 push-wall episodes, 7/8 peg-insert-side episodes, and 8/8 bin-picking episodes. The mismatches are single-episode rerun differences, and every filtered retrieval came from the current task.

Condition D does not filter. Counts below are source demonstrations. Stored windows are listed separately so a larger window count is not mistaken for a larger demonstration count.

| Task | Source demonstrations | Stored windows | Success | Retrievals from the correct task | Cross-task frequency | Mean cosine |
|---|---:|---:|---|---:|---:|---:|
| Push-wall | 50 (17/17/16) | 1143 | 82/100 [0.733, 0.883] | 0.888 | 0.112 | 0.989 |
| Peg-insert-side | 50 (17/17/16) | 1143 | 35/100 [0.264, 0.447] | 0.957 | 0.043 | 0.983 |
| Bin-picking | 50 (17/17/16) | 1143 | 55/100 [0.452, 0.644] | 0.940 | 0.060 | 0.993 |
| Push-wall | 150 (50 each) | 3516 | 83/100 [0.745, 0.891] | 0.831 | 0.169 | 0.991 |
| Peg-insert-side | 150 (50 each) | 3516 | 37/100 [0.282, 0.468] | 0.951 | 0.049 | 0.984 |
| Bin-picking | 150 (50 each) | 3516 | 63/100 [0.532, 0.718] | 0.974 | 0.026 | 0.995 |

The 50-demonstration bank is balanced as 17 push-wall, 17 peg-insert-side, and 16 bin-picking. The 150-demonstration bank is the full memory pool, 50 per task. Fractions count retrieved chunks, not episodes.

On the 150-demonstration bank the wrong-task chunks are still close in cosine: push-wall correct-task cosine averages 0.985 and cross-task cosine 0.949; peg-insert-side 0.982 versus 0.940; bin-picking 0.994 versus 0.982. A high cosine is not evidence that the action chunks are interchangeable. The cross-task choices are also structured. Push-wall's mistakes come from peg-insert-side (57 of 338 chunks), not from bin-picking. Bin-picking's mistakes come from peg-insert-side (14 of 546). Peg-insert-side takes 22 push-wall chunks and 14 bin-picking chunks. Success under the mixed bank stays near the task-filtered shared result, with small drops on push-wall (84 to 83) and bin-picking (65 to 63). The compressor usually stays inside the task, and the residual cross-task retrievals are a real failure mode rather than a free source of useful actions.

## Compressor trained on two tasks

The held-out task contributes no training or validation windows. Its 50 `memory_pool` demonstrations are embedded with the two-task checkpoint, and evaluation uses only that bank, so the correct-task fraction is 1 by construction. The question is whether those memories are usable without retraining.

| Held-out task | Trained on | Success | Val DTW of the two-task run | sha256 |
|---|---|---|---:|---|
| Push-wall | peg-insert-side, bin-picking | 81/100 [0.722, 0.875] | 0.2042 | `430b8f529166963af0dbbb199665f5d9c23497ca5ec66dd080c0913a3876c094` |
| Peg-insert-side | push-wall, bin-picking | 28/100 [0.201, 0.375] | 0.1204 | `1a6f9d5da30f5fdddd177b64b2b92854e7e0a1f246fba1edce3f8ad78db366ba` |
| Bin-picking | push-wall, peg-insert-side | 58/100 [0.482, 0.672] | 0.1773 | `3fbca64a5e356a9c411a92a7966afc513ec085df8e91dfbd22acbb7ce0f28483` |

Push-wall still gains over its 75/100 base (81/100) when the compressor has never trained on push-wall, though it is a few episodes under the task-specific 85/100 and the three-task shared 84/100. Bin-picking matches its task-specific 58/100 and stays near the 57/100 base, short of the three-task shared 65/100. Peg-insert-side drops to 28/100, below both the 36/100 base and the 38/100 task-specific compressor. That is negative transfer, recorded with the original soft-DTW objective left unchanged.

## Videos

- Shared push-wall success: `pw-000330`, 92 steps, `results/multitask/shared/steering/push_wall/videos/last_h_m50_pw-000330.mp4`
- Shared push-wall failure: `pw-000334`, 500 steps, `results/multitask/shared/steering/push_wall/videos/last_h_m50_pw-000334.mp4`
- Mixed 150-demonstration push-wall success: `results/multitask/shared/mixed150/push-wall-v3/videos/last_h_m150_pw-000330.mp4`
- Mixed 150-demonstration push-wall failure: `results/multitask/shared/mixed150/push-wall-v3/videos/last_h_m150_pw-000334.mp4`

Task-specific success and failure videos for the new tasks are in `reports/multitask/task_specific.md`.
