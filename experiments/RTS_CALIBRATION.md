# RTS validation calibration

Staged calibration on the first 30 `compressor_val` episodes of the 25 evaluation tasks outside the held-out ten. The winner is the highest total validation success. An exact tie keeps the published setting. The ten held-out `online_eval` episodes were not rolled out.

Calibrated threshold: `0.9532681107521057` (10th percentile of gate-none top-1 cosine, n=12297).

No cell was inert. Where the log directory differs from the config name, that row is the earlier run of the same settings, not a second sample.

Frozen config: `dtw-off` with macro success 0.4880 (366/750).

| Config | Logs | Successes | Macro | Injection rate | Rollout |
| --- | --- | ---: | ---: | ---: | --- |
| inject-adaptive | gate-none | 325/750 | 0.4333 | 0.023 | rolled out |
| inject-t060 | inject-t060 | 353/750 | 0.4707 | 1.000 | rolled out |
| inject-t075 | inject-t075 | 340/750 | 0.4533 | 1.000 | rolled out |
| inject-t090 | inject-t090 | 350/750 | 0.4667 | 1.000 | rolled out |
| gate-published | gate-published | 348/750 | 0.4640 | 0.025 | rolled out |
| gate-calibrated | gate-calibrated | 354/750 | 0.4720 | 0.899 | rolled out |
| gate-none | inject-t060 | 353/750 | 0.4707 | 1.000 | rolled out |
| topk-10 | gate-calibrated | 354/750 | 0.4720 | 0.899 | rolled out |
| topk-5 | topk-5 | 355/750 | 0.4733 | 0.899 | rolled out |
| topk-20 | topk-20 | 353/750 | 0.4707 | 0.905 | rolled out |
| dtw-published | topk-5 | 355/750 | 0.4733 | 0.899 | rolled out |
| dtw-off | dtw-off | 366/750 | 0.4880 | 0.910 | rolled out |

## Per-task success

| Task | inject-adaptive | inject-t060 | inject-t075 | inject-t090 | gate-published | gate-calibrated | gate-none | topk-10 | topk-5 | topk-20 | dtw-published | dtw-off |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hand-insert-v3 | 11 | 17 | 15 | 13 | 12 | 17 | 17 | 17 | 17 | 17 | 17 | 17 |
| stick-push-v3 | 13 | 10 | 15 | 15 | 11 | 10 | 10 | 10 | 10 | 11 | 10 | 11 |
| bin-picking-v3 | 18 | 22 | 17 | 19 | 22 | 21 | 22 | 21 | 21 | 19 | 21 | 22 |
| coffee-push-v3 | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 20 |
| push-v3 | 23 | 24 | 27 | 23 | 23 | 24 | 24 | 24 | 24 | 23 | 24 | 24 |
| sweep-v3 | 22 | 22 | 21 | 24 | 23 | 22 | 22 | 22 | 24 | 24 | 24 | 25 |
| window-open-v3 | 27 | 28 | 28 | 28 | 28 | 28 | 28 | 28 | 28 | 28 | 28 | 28 |
| assembly-v3 | 13 | 16 | 10 | 15 | 16 | 16 | 16 | 16 | 16 | 16 | 16 | 17 |
| door-lock-v3 | 18 | 19 | 16 | 17 | 20 | 22 | 19 | 22 | 17 | 18 | 17 | 21 |
| reach-wall-v3 | 28 | 24 | 25 | 28 | 28 | 24 | 24 | 24 | 25 | 25 | 25 | 26 |
| push-back-v3 | 10 | 12 | 20 | 13 | 13 | 12 | 12 | 12 | 12 | 12 | 12 | 13 |
| box-close-v3 | 15 | 11 | 15 | 16 | 13 | 10 | 11 | 10 | 13 | 13 | 13 | 12 |
| peg-insert-side-v3 | 16 | 17 | 16 | 13 | 16 | 16 | 17 | 16 | 14 | 13 | 14 | 16 |
| stick-pull-v3 | 3 | 2 | 2 | 4 | 4 | 2 | 2 | 2 | 2 | 3 | 2 | 2 |
| basketball-v3 | 3 | 4 | 3 | 4 | 3 | 3 | 4 | 3 | 7 | 4 | 7 | 5 |
| faucet-close-v3 | 25 | 30 | 25 | 26 | 27 | 28 | 30 | 28 | 28 | 29 | 28 | 29 |
| shelf-place-v3 | 9 | 12 | 11 | 11 | 11 | 12 | 12 | 12 | 11 | 13 | 11 | 13 |
| coffee-pull-v3 | 8 | 12 | 6 | 11 | 10 | 10 | 12 | 10 | 10 | 11 | 10 | 11 |
| peg-unplug-side-v3 | 15 | 19 | 15 | 18 | 19 | 21 | 19 | 21 | 21 | 22 | 21 | 21 |
| pick-place-wall-v3 | 7 | 7 | 12 | 8 | 6 | 9 | 7 | 9 | 7 | 7 | 7 | 8 |
| handle-pull-side-v3 | 1 | 1 | 2 | 1 | 2 | 1 | 1 | 1 | 2 | 2 | 2 | 1 |
| pick-out-of-hole-v3 | 1 | 1 | 0 | 2 | 2 | 3 | 1 | 3 | 3 | 1 | 3 | 1 |
| soccer-v3 | 1 | 1 | 2 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| lever-pull-v3 | 7 | 7 | 6 | 8 | 6 | 7 | 7 | 7 | 7 | 6 | 7 | 7 |
| pick-place-v3 | 11 | 15 | 11 | 12 | 11 | 15 | 15 | 15 | 15 | 15 | 15 | 15 |

Keys are L2-normalized 960-D pooled SmolVLA prefixes. Memory is nested seed-0 E50 from the published m300 banks. Replan interval is 20 and the action chunk is 50. PCA and SmolVLA were not retrained.

Upstream commit `c65a25f8fdb65345742d657356f60894eaf425da`. SmolVLA uses 10 Euler steps rather than the released json's 8, and 4-D actions use the linear elite mean. Both differences are the audit's documented architecture limits.
