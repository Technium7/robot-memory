# Short-horizon memory steering

The VLA prediction horizon stays 50 steps. A steering mask limits how much of that chunk is pulled toward the retrieved memory:

- steps `k < K` use the published prior weight `t^a`
- steps `k >= K` use the base velocity only

`K = 50` is the existing full-chunk steerer. Separate XYZ and gripper masks are available through `dim_mask` on the same integrator.

## Protocols

Both protocols are in `scripts/eval_cross_task_oracle.py`.

1. Fixed replanning: `--n-action-steps 50`, vary `--steer-steps`.
2. Matched replanning: set `--n-action-steps` equal to `--steer-steps`.

Every replanning interval needs its own unsteered VLA run. A gain from replanning every 10 steps is not a memory gain unless it beats that baseline.

Screening tasks are the eight diagnostic tasks, first 30 `online_eval` episodes, memory-held-out. Oracle retrieval uses the expert chunk from the current simulator state, on the same horizon `K` that is steered.

## Screen

Completed. Eight diagnostic tasks, first 30 `online_eval` episodes, memory-held-out, paired seeds. The oracle selects a stored cross-task chunk from the live simulator state and steers the frozen VLA toward it. The expert chunk is not executed. Every expert chunk in the `K = 10`, replan-50 arm was generated completely. Raw rows are under `results/cross_task_residual/online/`.

Macro rates give each task equal weight. The interval is a task-level bootstrap of the macro-average, 2000 draws. Rescued and lost counts are paired against the unsteered VLA at the same replan interval.

### Fixed replan every 50 steps

| Method | Macro | Bootstrap 95% | Rescued | Lost | Mean steps |
|---|---:|---:|---:|---:|---:|
| Base VLA | 33.8% | 28.3–39.2% | — | — | 357 |
| Cross-task EMA, full chunk | 15.8% | 11.7–20.4% | 20 | 63 | 432 |
| Cross-task EMA, `K = 10` | 47.5% | 42.1–53.3% | 61 | 28 | 299 |
| Oracle, `K = 50` | 29.2% | 24.6–34.2% | 49 | 60 | 383 |
| Oracle, `K = 16` | 47.9% | 43.3–52.9% | 69 | 35 | 297 |
| Oracle, `K = 5` | 56.7% | 50.8–62.5% | 73 | 18 | 260 |
| Oracle, `K = 10` | 60.8% | 55.4–66.3% | 91 | 26 | 242 |

Success counts, 30 episodes per task:

| Task | Base | Cross-task | Oracle 50 | Oracle 16 | Oracle 5 | Oracle 10 |
|---|---:|---:|---:|---:|---:|---:|
| stick-push-v3 | 2 | 5 | 24 | 0 | 21 | 21 |
| sweep-into-v3 | 10 | 9 | 10 | 19 | 13 | 14 |
| hand-insert-v3 | 4 | 7 | 16 | 17 | 16 | 20 |
| pick-place-wall-v3 | 6 | 2 | 0 | 27 | 26 | 27 |
| coffee-push-v3 | 19 | 8 | 9 | 12 | 17 | 16 |
| assembly-v3 | 13 | 0 | 10 | 13 | 12 | 18 |
| plate-slide-v3 | 15 | 7 | 1 | 25 | 22 | 26 |
| peg-insert-side-v3 | 12 | 0 | 0 | 2 | 9 | 4 |

At oracle `K = 10`, the paired gains that clear `p < 0.05` are stick-push (19 rescued, 0 lost), hand-insert (17/1), pick-place-wall (21/0), and plate-slide (12/1). Peg-insert-side goes the other way (1 rescued, 9 lost, `p = 0.022`). Coffee-push and assembly move by a few episodes. Sweep-into is up by four successes.

The same mask with the existing cross-task key, and no privileged query, reaches 47.5% (61 rescued, 28 lost, episode-pooled McNemar `p = 6.1×10⁻⁴`). Success counts are stick-push 18, sweep-into 17, hand-insert 16, pick-place-wall 12, coffee-push 12, assembly 10, plate-slide 24, and peg-insert-side 5. The gains that clear `p < 0.05` are stick-push, hand-insert, and plate-slide. Coffee-push and peg-insert-side lose successes at `p = 0.039`. Pick-place-wall stays well below the oracle's 27/30, so the key still misses some of the short chunks the bank contains.

Full-chunk oracle steering is the stick-push result from the first task (24/30, 23 rescued, 1 lost) plus a loss on pick-place-wall, coffee-push, plate-slide, and peg-insert-side. The macro stays below the base VLA. The published cross-task key, steering the whole chunk, is below the base on the macro and loses coffee-push, assembly, plate-slide, and peg-insert-side at `p < 0.05`.

`K = 16` still beats the base on the macro, and it is the run where stick-push drops to 0/30. The first stick-push episode in that arm has mean retrieval DTW 0.74, against 0.14 at `K = 10` and 0.12 at `K = 5`. Matching a longer prefix pulls in a different, less usable chunk.

### Replan every 10 steps

Replanning alone moves the unsteered VLA from 33.8% to 53.3% (bootstrap 47.5–59.2%). Paired against the replan-50 baseline, that is 61 rescued and 14 lost. Stick-push goes from 2/30 to 20/30 and plate-slide from 15/30 to 30/30.

With both the mask and the replan interval set to 10, oracle steering reaches 65.4% (bootstrap 60.8–70.0%). Against the replan-10 base that is 70 rescued and 41 lost. Sweep-into, hand-insert, and pick-place-wall account for most of the rescues. Stick-push falls from 20/30 to 3/30 (`p = 7.6×10⁻⁵`). Assembly, coffee-push, plate-slide, and peg-insert-side stay within sampling noise of that frequent-replan baseline.

### Replan every 20 steps

The published cross-task prefix key, steering the first 10 steps, compared with the unsteered VLA at the same replan interval. Memory-held-out, same 30 episodes. Rows are `full_replan20/base.jsonl` and `k10_replan20/cross_task.jsonl`.

| Method | Macro | Bootstrap 95% | Rescued | Lost | Mean steps |
|---|---:|---:|---:|---:|---:|
| Base VLA, replan 20 | 47.9% | 42.5–53.3% | — | — | 297 |
| Cross-task prefix, `K = 10`, replan 20 | 37.5% | 32.9–42.5% | 28 | 53 | 337 |

Paired against that replan-20 base, steering loses 53 episodes and rescues 28, episode-pooled McNemar `p = 0.0073`. Replanning every 20 steps by itself moves the unsteered VLA from 33.8% to 47.9% (49 rescued, 15 lost, `p = 2.4×10⁻⁵`).

Success counts, 30 episodes:

| Task | Base, replan 20 | Prefix `K = 10`, replan 20 |
|---|---:|---:|
| stick-push-v3 | 10 | 3 |
| sweep-into-v3 | 5 | 15 |
| hand-insert-v3 | 10 | 15 |
| pick-place-wall-v3 | 9 | 7 |
| coffee-push-v3 | 21 | 11 |
| assembly-v3 | 17 | 9 |
| plate-slide-v3 | 30 | 30 |
| peg-insert-side-v3 | 13 | 0 |

Sweep-into is the clear gain (11 rescued, 1 lost, `p = 0.0063`). Coffee-push, assembly, and peg-insert-side lose successes at `p < 0.05`. Plate-slide is already 30/30 before steering. The same key at replan 50 was 47.5%; shortening the replan to 20 drops that steered arm to 37.5% (15 rescued, 39 lost, `p = 0.0015`), mostly from stick-push falling 18/30 to 3/30.

### Cost

Wall time for 240 episodes is about 0.20 h for the replan-50 base, 0.24 h for cross-task steering, 0.80 h for full-chunk oracle retrieval, and 0.15 h for the `K = 10` oracle at the same replan interval. Peak GPU memory is 1.8–2.7 GiB. Oracle retrieval at `K = 10` reads a shorter chunk, which is why that arm is faster than full-chunk DTW.

## Decision

Compatible cross-task memories are in the bank, and a short prefix is enough to use them. With replanning fixed at 50 steps, oracle `K = 10` reaches 60.8% and the existing cross-task key at the same mask reaches 47.5%, both above the 33.8% frozen VLA. At a 20-step replan the same key falls to 37.5%, below the 47.9% unsteered VLA at that interval. The realistic gain is spread across stick-push, hand-insert, and plate-slide. It is not uniform: coffee-push and peg-insert-side get worse, and pick-place-wall captures only part of the oracle's gain.

Full-chunk replacement, even with privileged retrieval, does not beat the frozen VLA on this set.

Two further horizon checks use the same 30 seeds. Steering only XYZ, with the oracle and `K = 10`, reaches 58.3%. Steering only the gripper reaches 34.2%, level with the base VLA, so the transferable part of the short chunk is the arm motion. Oracle `K = 25` falls to 43.3%: stick-push, assembly, and peg-insert-side go to 0/30. A same-task oracle at `K = 10`, with the query episode excluded, reaches 65.0%. Direct expert execution succeeds on 234 of 240 episodes.

Action-distance retrieval and geometric alignment are recorded in their own reports. The residual screen is in `residual_memory.md`: 38.8% with the same cross-task key, below the 47.5% result from steering toward the retrieved chunk. The learned transfer-utility predictor stays unused: the current key already finds memories that raise success when the steering horizon is short.
