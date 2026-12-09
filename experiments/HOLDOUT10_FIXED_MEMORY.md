# Ten-task fixed memory

Holdout tasks, 100 `online_eval` episodes, replan 20, chunk 50, frozen memory. Base is `sync20_mask25` `base_a20`. Ours-PCA8 at 50 demos, seed 0, is the representation-ablation `pca8/n50` jsonl. Ours-960D at seed 0 is the published `intention_k3` full-prefix jsonl (`e50_full_h` and `e_full_h`). Those files were not rerun. RTS-Published is the released-json gate. RTS-Calibrated and RTS-SharedKey use `rts_validation_calibration/frozen_config.json` (t0 0.6, threshold 0.9532681107521057, top-k 5, DTW off). SharedKey applies that guidance to frozen PCA-8 keys. The threshold was fit on 960-D validation cosines and is not refit here.

## Primary, 50 demos, seed 0

| Task | Base | RTS-Published | RTS-Calibrated | RTS-SharedKey | Ours-960D | Ours-PCA8 |
|---|---:|---:|---:|---:|---:|---:|
| dial-turn-v3 | 0.330 | 0.290 | 0.350 | 0.340 | 0.280 | 0.270 |
| disassemble-v3 | 0.460 | 0.480 | 0.730 | 0.480 | 0.630 | 0.720 |
| drawer-open-v3 | 0.850 | 0.860 | 0.880 | 0.880 | 0.860 | 0.870 |
| hammer-v3 | 0.660 | 0.720 | 0.630 | 0.660 | 0.780 | 0.750 |
| handle-pull-v3 | 0.070 | 0.120 | 0.370 | 0.090 | 0.650 | 0.590 |
| plate-slide-back-v3 | 0.920 | 0.970 | 0.990 | 0.900 | 1.000 | 1.000 |
| plate-slide-v3 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| push-wall-v3 | 0.790 | 0.830 | 0.880 | 0.800 | 0.880 | 0.910 |
| reach-v3 | 0.440 | 0.430 | 0.430 | 0.440 | 0.340 | 0.270 |
| sweep-into-v3 | 0.290 | 0.290 | 0.330 | 0.290 | 0.480 | 0.520 |
| **mean** | 0.581 | 0.599 | 0.659 | 0.588 | 0.690 | 0.690 |

| Method | Macro | 95% CI | Delta vs base | Rescued | Lost | McNemar p | Injection |
|---|---:|---:|---:|---:|---:|---:|---:|
| rts_published | 0.599 | 0.573–0.622 | 0.018 | 44 | 26 | 0.0414 | 0.045 |
| rts_calibrated | 0.659 | 0.635–0.684 | 0.078 | 112 | 34 | 6.42e-11 | 0.944 |
| rts_shared_key | 0.588 | 0.561–0.612 | 0.007 | 21 | 14 | 0.311 | 0.000 |
| ours_960d | 0.690 | 0.667–0.714 | 0.109 | 191 | 82 | 3.48e-11 |  |
| ours_pca8 | 0.690 | 0.667–0.713 | 0.109 | 195 | 86 | 6.82e-11 |  |

Paired against RTS-Calibrated:

| Method | Delta | Rescued | Lost | McNemar p |
|---|---:|---:|---:|---:|
| rts_published | -0.060 | 34 | 94 | 1.09e-07 |
| rts_shared_key | -0.071 | 39 | 110 | 5.03e-09 |
| ours_960d | 0.031 | 131 | 100 | 0.0482 |
| ours_pca8 | 0.031 | 130 | 99 | 0.0472 |

## Low memory

Sizes 1, 5, and 10 use acquisition seeds 0, 1, and 2. Size 50 is the primary seed-0 cell, counted once.

| Size | Seeds | Base | RTS-Published | RTS-Calibrated | RTS-SharedKey | Ours-960D | Ours-PCA8 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 0,1,2 | 0.581 | 0.576 | 0.630 | 0.581 | 0.441 | 0.538 |
| 5 | 0,1,2 | 0.581 | 0.588 | 0.647 | 0.582 | 0.600 | 0.563 |
| 10 | 0,1,2 | 0.581 | 0.582 | 0.657 | 0.582 | 0.642 | 0.555 |
| 50 | 0 | 0.581 | 0.599 | 0.659 | 0.588 | 0.690 | 0.690 |

