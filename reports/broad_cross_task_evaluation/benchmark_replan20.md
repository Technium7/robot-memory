# Replan-20 benchmark

Memory-held-out evaluation on the frozen 35-task roster. The VLA and the EMA compressor stay frozen. Each query drops its own task from the shared 50-episode bank before retrieval. The steering exponent is the calibration rate clipped to [0.05, 4], taken from `steering_manifest.json`, not from these episodes.

B20 is the unsteered policy at replan 20. T20 is visual top-1 at memory weight 0.5. I20 is five-step direction reranking inside the visual top 50, raw action prior, steering prefix 5, memory weight 0.5. The main comparison is I20 against B20 at the same replan interval.

The eight diagnostic tasks use `online_eval[0:30]`, the development episodes already used to choose this method. Where `--reuse-published` copied the earlier B20 and raw-direction runs, those rows are that published execution, not a new one. The other tasks use the first 30 `online_eval` episodes from the general-task manifests. Those episodes had not been run with this cross-task method. `online_eval[60:100]` on the diagnostic tasks is still unused.

The compressor was trained on all 50 Meta-World tasks, including the 15 easy tasks that are not in this bank. This is memory-held-out generalization of the retrieval stack, not strict task-held-out generalization.

Published episode logs reused for 16 task-arms.

## Coverage

| Arm | Tasks with the full slice | Episodes |
|---|---:|---:|
| B20 | 35/35 | 1050 |
| T20 | 35/35 | 1050 |
| I20 | 35/35 | 1050 |

## I20 against B20

Paired tasks: 35. Paired episodes: 1050. B20 macro success is 47.9% (episode-bootstrap interval 45.5%–50.4%). I20 macro success is 49.1% (episode-bootstrap interval 46.7%–51.6%).

The macro gain is 1.2%. Resampling episodes inside each recorded task gives -1.0%–3.5%. Resampling tasks gives -1.4%–4.1%. The first interval is uncertainty from the episodes that were run. The second is uncertainty about which tasks this gain would appear on.

Pooled discordant pairs: 81 rescued, 68 lost, McNemar p = 0.326. Mean I20 episode length is 299 steps. Tasks with a higher, equal, and lower success count: 15, 7, 13.

| Tier | Tasks | B20 | I20 | Gain |
|---|---:|---:|---:|---:|
| medium | 16 | 62.9% | 65.0% | 2.1% |
| hard | 13 | 44.6% | 43.3% | -1.3% |
| very_hard | 6 | 15.0% | 19.4% | 4.4% |

| Task | Tier | Role | B20 | T20 | I20 | Rescued | Lost |
|---|---|---|---:|---:|---:|---:|---:|
| assembly-v3 | medium | development | 18/30 | 12/30 | 18/30 | 2 | 2 |
| bin-picking-v3 | medium | screening | 20/30 | 18/30 | 19/30 | 2 | 3 |
| coffee-push-v3 | medium | development | 22/30 | 18/30 | 21/30 | 2 | 3 |
| disassemble-v3 | medium | screening | 16/30 | 16/30 | 16/30 | 3 | 3 |
| door-lock-v3 | medium | screening | 12/30 | 13/30 | 17/30 | 8 | 3 |
| drawer-open-v3 | medium | screening | 25/30 | 27/30 | 26/30 | 3 | 2 |
| hand-insert-v3 | medium | development | 11/30 | 19/30 | 17/30 | 7 | 1 |
| plate-slide-v3 | medium | development | 30/30 | 30/30 | 30/30 | 0 | 0 |
| push-back-v3 | medium | screening | 13/30 | 8/30 | 9/30 | 0 | 4 |
| push-v3 | medium | screening | 25/30 | 24/30 | 24/30 | 0 | 1 |
| push-wall-v3 | medium | screening | 27/30 | 21/30 | 26/30 | 1 | 2 |
| reach-wall-v3 | medium | screening | 24/30 | 24/30 | 24/30 | 0 | 0 |
| stick-push-v3 | medium | development | 9/30 | 9/30 | 14/30 | 7 | 2 |
| sweep-into-v3 | medium | development | 6/30 | 10/30 | 8/30 | 2 | 0 |
| sweep-v3 | medium | screening | 22/30 | 19/30 | 20/30 | 2 | 4 |
| window-open-v3 | medium | screening | 22/30 | 20/30 | 23/30 | 1 | 0 |
| basketball-v3 | hard | screening | 9/30 | 5/30 | 10/30 | 3 | 2 |
| box-close-v3 | hard | screening | 19/30 | 14/30 | 18/30 | 4 | 5 |
| coffee-pull-v3 | hard | screening | 6/30 | 7/30 | 7/30 | 1 | 0 |
| dial-turn-v3 | hard | screening | 5/30 | 6/30 | 6/30 | 3 | 2 |
| faucet-close-v3 | hard | screening | 27/30 | 28/30 | 30/30 | 3 | 0 |
| hammer-v3 | hard | screening | 23/30 | 14/30 | 17/30 | 0 | 6 |
| handle-pull-v3 | hard | screening | 2/30 | 2/30 | 0/30 | 0 | 2 |
| peg-insert-side-v3 | hard | development | 15/30 | 7/30 | 15/30 | 4 | 4 |
| peg-unplug-side-v3 | hard | screening | 19/30 | 21/30 | 16/30 | 1 | 4 |
| pick-place-wall-v3 | hard | development | 10/30 | 17/30 | 16/30 | 6 | 0 |
| plate-slide-back-v3 | hard | screening | 28/30 | 27/30 | 26/30 | 1 | 3 |
| shelf-place-v3 | hard | screening | 9/30 | 1/30 | 6/30 | 3 | 6 |
| stick-pull-v3 | hard | screening | 2/30 | 1/30 | 2/30 | 1 | 1 |
| handle-pull-side-v3 | very_hard | screening | 0/30 | 0/30 | 2/30 | 2 | 0 |
| lever-pull-v3 | very_hard | screening | 1/30 | 0/30 | 2/30 | 2 | 1 |
| pick-out-of-hole-v3 | very_hard | screening | 0/30 | 0/30 | 0/30 | 0 | 0 |
| pick-place-v3 | very_hard | screening | 11/30 | 13/30 | 12/30 | 2 | 1 |
| reach-v3 | very_hard | screening | 15/30 | 14/30 | 14/30 | 0 | 1 |
| soccer-v3 | very_hard | screening | 0/30 | 4/30 | 5/30 | 5 | 0 |

## Retrieval

T20: 16839 selections, same-task leaks 0, mean cosine 0.914, direction agreement 0.387, direction-valid rate 100.0%, mean shortlist rank 1.00, candidate magnitude 7.409, gripper command 0.271, retrieval switching 76.7%. Relations: {'opposite-pair': 1546, 'other': 14314, 'same-family': 979}.
I20: 15936 selections, same-task leaks 0, mean cosine 0.892, direction agreement 0.810, direction-valid rate 100.0%, mean shortlist rank 28.15, candidate magnitude 7.475, gripper command 0.284, retrieval switching 85.6%. Relations: {'opposite-pair': 1232, 'other': 13693, 'same-family': 1011}.

Same-family and opposite-pair counts are name groupings, including the push/pull, assembly/disassemble, slide/slide-back, and stick push/pull pairs. They describe where the selected memories came from. They do not identify why an episode succeeded.

## Latency and motion

Times are milliseconds. Median and 90th percentile pool replans. Direction reranking happens inside the first of the ten flow evaluations, so it is inside flow time rather than an extra denoising pass. Peak GPU memory is the median of per-episode peaks on newly executed episodes.

| Arm | Plan median | Plan p90 | VLM median | Compressor median | Retrieval median | Flow median | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| B20 | 116.7 | 128.0 | — | — | 0.0 | — | 1803 |
| T20 | 122.4 | 134.0 | 21.3 | 0.2 | 4.4 | 95.3 | 1803 |
| I20 | 124.2 | 137.6 | 21.4 | 0.2 | 4.8 | 97.6 | 1799 |

Motion values are means of per-task means.

| Arm | RMS Δa | RMS Δ²a | Replan boundary | Mask boundary | Direction reversals | RMS accel | RMS jerk | Path length |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B20 | 0.361 | 0.540 | 0.640 | — | 0.045 | 7.940 | 426.105 | 1.219 |
| T20 | 0.361 | 0.537 | 0.666 | 0.287 | 0.048 | 7.741 | 417.489 | 1.216 |
| I20 | 0.357 | 0.534 | 0.639 | 0.257 | 0.045 | 7.833 | 421.646 | 1.187 |

Source-task counts are in `/home/pqe-gandalf/Documents/zx296_tasks/memory/results/broad_cross_task_evaluation/stage_a1/source_task_counts.json`. Figures are in `/home/pqe-gandalf/Documents/zx296_tasks/memory/reports/broad_cross_task_evaluation/figures`.

## What this run does not claim

A partial task set is not the 35-task result. Development episodes on the eight diagnostic tasks are not a fresh confirmation. Replan 10 is a separate comparison and is not mixed into these gains. Oracle arms are not part of this realistic run.

