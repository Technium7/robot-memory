# Action-conditioned retrieval compressor

The scene tower reads the pooled 960-dimensional VLM prefix (`960 → 256 → 128`). The action tower reads the first 16 predicted commands, four Meta-World dimensions, flattened (`→ 128 → 128`). The fusion tower is `256 → 128 → 64` and L2-normalized. Scene-only and action-only ablations drop the other tower and fuse a 128-dimensional vector. LayerNorm and GELU match the existing compressor.

The first-step clean action is `x_1 - v(x_1, t = 1)`. At `t = 1` the conditional field toward `A` is `x_1 - A`, so this difference is the clean action. A unit test inverts a known field. The steered integrator can consume that same first velocity instead of evaluating `t = 1` twice.

The training loss is the existing soft contrastive loss. Cross-task pairs stay in the softmax. Same-episode pairs are removed. The action distance is plain DTW, DTW plus short-subwindow direction disagreement, or those two plus gripper error. Each term is divided by its training-set mean before the weights are applied. A short subwindow with almost no motion does not become a negative.

The contrastive target is the first 16 steps of the stored expert chunk. The distance is DTW plus short-subwindow direction disagreement, each divided by its training-set mean. Temperatures are the published general-compressor values, `tau_a = 0.892` and `tau_z = 0.2`. Ten episodes per task are held out of the gradient steps. The checkpoint is the epoch with the lowest cross-task retrieval DTW on 16 held-out windows per task. Those held-out episodes are put back into the deployed bank. Online-eval episodes are not in the bank and are not used for training.

Held-out retrieval DTW on that 16-step expert prefix is 0.738 for the scene tower, 0.740 for the action tower, and 0.649 for the fusion. The fused key is the better retriever on that metric.

## Online screen

Same protocol as the short-horizon screen: eight tasks, first 30 `online_eval` episodes, memory-held-out, steer the first 10 steps, replan every 50. The query is the live prefix and, for the action and fused keys, the first-step clean action on the same noise the chunk starts from. Paired counts are against the 33.8% frozen VLA (bootstrap 28.3–39.2%). The interval is a task bootstrap, 2000 draws, seed 0.

| Key | Macro | Bootstrap 95% | Rescued | Lost | McNemar p | Mean steps |
|---|---:|---:|---:|---:|---:|---:|
| Scene only | 42.1% | 36.7–47.9% | 58 | 38 | 0.052 | 322 |
| Predicted action only | 38.3% | 32.9–43.8% | 58 | 47 | 0.33 | 337 |
| Prefix and predicted action | 37.5% | 31.7–42.9% | 49 | 40 | 0.40 | 341 |

Success counts for the fused key, 30 episodes per task:

| Task | Fused | Base | Rescued | Lost | McNemar p |
|---|---:|---:|---:|---:|---:|
| stick-push-v3 | 14 | 2 | 12 | 0 | 0.00049 |
| sweep-into-v3 | 11 | 10 | 7 | 6 | 1.0 |
| hand-insert-v3 | 12 | 4 | 10 | 2 | 0.039 |
| pick-place-wall-v3 | 14 | 6 | 10 | 2 | 0.039 |
| coffee-push-v3 | 13 | 19 | 2 | 8 | 0.11 |
| assembly-v3 | 2 | 13 | 1 | 12 | 0.0034 |
| plate-slide-v3 | 19 | 15 | 4 | 0 | 0.13 |
| peg-insert-side-v3 | 5 | 12 | 3 | 10 | 0.092 |

Scene-only counts are stick-push 23, sweep-into 14, hand-insert 9, pick-place-wall 18, coffee-push 12, assembly 5, plate-slide 20, peg-insert-side 0. Action-only counts are 25, 14, 10, 11, 12, 0, 15, and 5.

The nonlearned action-distance baseline, which steers toward the chunk whose own actions are closest to the prediction, remains 32.5% (26.7–37.9%), 29 rescued and 32 lost. The learned action tower is higher than that baseline and still level with the frozen VLA. The fused key is the best of the three on held-out DTW and the worst of the three online. It does not beat the frozen VLA, and it is below the existing cross-task key at the same mask, which reached 47.5%. Adding the predicted action to the retrieval key does not recover the short chunks that key already finds.

Checkpoints and banks are under `results/cross_task_residual/action_conditioned/`. Raw rollouts are `results/cross_task_residual/online/k10_replan50/<task>/action_conditioned_{scene,action,both}.jsonl`.
