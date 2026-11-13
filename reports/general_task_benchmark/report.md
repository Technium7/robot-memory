# General-task compressor benchmark

One shared prefix-output compressor is trained on all 50 Meta-World tasks.
The representation is the VLM prefix output after the final RMSNorm, masked-mean pooled, then `Linear(input, 256) → GELU → Linear(256, 64)` and L2 normalization.
The primary evaluation retrieves top-1 from a shared bank of 50 episodes from each of the 35 evaluation tasks, with no task filter. The flow weight is 1. The default exponent is `p = clip(r / beta, 0.05, 2)`, where `r` is the base success rate and `beta` is the retrieval cosine. The exponent column is the value stored with each recorded run.

## Frozen roster

The 35 evaluation tasks were frozen from the stage-1 survey, the stage-2 survey, and the 100-episode push-wall baseline of 75/100. A later success rate can disagree with a tier. It does not remove the task.

- Stage-1 called 16 tasks too easy. push-wall-v3 was one of them at 9/10.
- The 100-episode push-wall baseline is 75/100, so the frozen tier is medium.
- The other 15 stage-1 easy tasks are used for compressor training and are not in the primary evaluation.
- Later measured rates are reported as disagreements. They do not drop a task.

| Tier | Tasks |
|---|---|
| medium | `hand-insert-v3`, `plate-slide-v3`, `stick-push-v3`, `sweep-into-v3`, `drawer-open-v3`, `bin-picking-v3`, `coffee-push-v3`, `disassemble-v3`, `push-v3`, `sweep-v3`, `window-open-v3`, `assembly-v3`, `door-lock-v3`, `reach-wall-v3`, `push-back-v3`, `push-wall-v3` |
| hard | `box-close-v3`, `handle-pull-v3`, `peg-insert-side-v3`, `stick-pull-v3`, `basketball-v3`, `dial-turn-v3`, `faucet-close-v3`, `hammer-v3`, `shelf-place-v3`, `coffee-pull-v3`, `peg-unplug-side-v3`, `pick-place-wall-v3`, `plate-slide-back-v3` |
| very hard | `handle-pull-side-v3`, `pick-out-of-hole-v3`, `soccer-v3`, `lever-pull-v3`, `pick-place-v3`, `reach-v3` |
| easy | `button-press-topdown-v3`, `button-press-topdown-wall-v3`, `button-press-v3`, `button-press-wall-v3`, `coffee-button-v3`, `door-close-v3`, `door-open-v3`, `door-unlock-v3`, `drawer-close-v3`, `faucet-open-v3`, `handle-press-side-v3`, `handle-press-v3`, `plate-slide-back-side-v3`, `plate-slide-side-v3`, `window-close-v3` |

## Reach success signal

Stage-1 reach-v3 was 1/10 successful. The survey notes say three unsuccessful episodes still reached a max reward of at least 9. The success signal used here is the environment success flag. Max reward is recorded beside it and is not treated as success.
`reach-v3` stays in the very-hard evaluation set. Success is the environment flag. Episodes also store max reward so a high shaped reward on a failed episode stays visible.

## Per-task results

| Task | Tier | Calibration | Exponent | Memory episodes | Memory windows | Base | Steered | Improvement | Rescued | Lost | Base steps | Steered steps | Retrieval DTW | Recall@1 |
|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| assembly-v3 | medium | 0.517 | 0.919 | 300 | 5707 | 34/100 (0.34, [0.25, 0.44]) | 63/100 (0.63, [0.53, 0.72]) | +0.290 | 30 | 1 | 362.8 | 244.2 |  |  |
| bin-picking-v3 | medium | 0.733 | 1.914 | 300 | 8041 | 53/100 (0.53, [0.43, 0.62]) | 66/100 (0.66, [0.56, 0.75]) | +0.130 | 19 | 6 | 309.5 | 244.7 |  |  |
| coffee-push-v3 | medium | 0.617 | 1.326 | 300 | 3092 | 56/100 (0.56, [0.46, 0.65]) | 75/100 (0.75, [0.66, 0.82]) | +0.190 | 22 | 3 | 256.2 | 168.4 |  |  |
| disassemble-v3 | medium | 0.817 | 2.324 | 300 | 8779 | 61/100 (0.61, [0.51, 0.70]) | 90/100 (0.90, [0.83, 0.94]) | +0.290 | 29 | 0 | 294.9 | 173.9 |  |  |
| door-lock-v3 | medium | 0.683 | 1.656 | 300 | 5186 | 60/100 (0.60, [0.50, 0.69]) | 61/100 (0.61, [0.51, 0.70]) | +0.010 | 24 | 23 | 345.7 | 287.6 |  |  |
| drawer-open-v3 | medium | 0.400 | 0.612 | 300 | 5649 | 54/100 (0.54, [0.44, 0.63]) | 62/100 (0.62, [0.52, 0.71]) | +0.080 | 14 | 6 | 282.0 | 247.7 |  |  |
| hand-insert-v3 | medium | 0.383 | 0.581 | 300 | 3399 | 15/100 (0.15, [0.09, 0.23]) | 46/100 (0.46, [0.37, 0.56]) | +0.310 | 36 | 5 | 434.8 | 297.9 |  |  |
| plate-slide-v3 | medium | 0.783 | 2.167 | 300 | 2825 | 47/100 (0.47, [0.38, 0.57]) | 58/100 (0.58, [0.48, 0.67]) | +0.110 | 13 | 2 | 299.3 | 249.2 |  |  |
| push-back-v3 | medium | 0.333 | 0.504 | 300 | 11298 | 49/100 (0.49, [0.39, 0.59]) | 65/100 (0.65, [0.55, 0.74]) | +0.160 | 23 | 7 | 305.2 | 254.7 |  |  |
| push-v3 | medium | 0.617 | 1.326 | 300 | 3605 | 58/100 (0.58, [0.48, 0.67]) | 48/100 (0.48, [0.38, 0.58]) | -0.100 | 6 | 16 | 265.2 | 293.7 |  |  |
| push-wall-v3 | medium | 0.800 | 2.247 | 300 | 5011 | 78/100 (0.78, [0.69, 0.85]) | 82/100 (0.82, [0.73, 0.88]) | +0.040 | 11 | 7 | 174.5 | 156.8 |  |  |
| reach-wall-v3 | medium | 0.667 | 1.570 | 300 | 2453 | 61/100 (0.61, [0.51, 0.70]) | 64/100 (0.64, [0.54, 0.73]) | +0.030 | 9 | 6 | 230.4 | 219.2 |  |  |
| stick-push-v3 | medium | 0.567 | 1.106 | 300 | 4515 | 8/100 (0.08, [0.04, 0.15]) | 8/100 (0.08, [0.04, 0.15]) | +0.000 | 4 | 4 | 467.1 | 466.6 |  |  |
| sweep-into-v3 | medium | 0.617 | 1.326 | 300 | 3062 | 39/100 (0.39, [0.30, 0.49]) | 65/100 (0.65, [0.55, 0.74]) | +0.260 | 27 | 1 | 327.6 | 209.0 |  |  |
| sweep-v3 | medium | 0.717 | 1.828 | 300 | 5495 | 63/100 (0.63, [0.53, 0.72]) | 82/100 (0.82, [0.73, 0.88]) | +0.190 | 21 | 2 | 240.3 | 161.5 |  |  |
| window-open-v3 | medium | 0.483 | 0.813 | 300 | 5506 | 46/100 (0.46, [0.37, 0.56]) | 48/100 (0.48, [0.38, 0.58]) | +0.020 | 17 | 15 | 316.6 | 305.3 |  |  |
| basketball-v3 | hard | 0.083 | 0.338 | 300 | 6146 | 11/100 (0.11, [0.06, 0.19]) | 54/100 (0.54, [0.44, 0.63]) | +0.430 | 45 | 2 | 456.8 | 287.4 |  |  |
| box-close-v3 | hard | 0.383 | 0.581 | 300 | 7170 | 44/100 (0.44, [0.35, 0.54]) | 54/100 (0.54, [0.44, 0.63]) | +0.100 | 35 | 25 | 345.2 | 289.8 |  |  |
| coffee-pull-v3 | hard | 0.533 | 0.978 | 300 | 4928 | 35/100 (0.35, [0.26, 0.45]) | 53/100 (0.53, [0.43, 0.62]) | +0.180 | 22 | 4 | 352.6 | 276.7 |  |  |
| dial-turn-v3 | hard | 0.033 | 0.327 | 300 | 4433 | 3/100 (0.03, [0.01, 0.08]) | 18/100 (0.18, [0.12, 0.27]) | +0.150 | 17 | 2 | 487.1 | 423.7 |  |  |
| faucet-close-v3 | hard | 0.317 | 0.483 | 300 | 3847 | 28/100 (0.28, [0.20, 0.37]) | 94/100 (0.94, [0.88, 0.97]) | +0.660 | 66 | 0 | 377.5 | 90.7 |  |  |
| hammer-v3 | hard | 0.533 | 0.978 | 300 | 3941 | 47/100 (0.47, [0.38, 0.57]) | 56/100 (0.56, [0.46, 0.65]) | +0.090 | 16 | 7 | 296.3 | 258.1 |  |  |
| handle-pull-v3 | hard | 0.050 | 0.331 | 300 | 6862 | 9/100 (0.09, [0.05, 0.16]) | 34/100 (0.34, [0.25, 0.44]) | +0.250 | 28 | 3 | 481.9 | 371.0 |  |  |
| peg-insert-side-v3 | hard | 0.283 | 0.448 | 300 | 7290 | 37/100 (0.37, [0.28, 0.47]) | 45/100 (0.45, [0.36, 0.55]) | +0.080 | 27 | 19 | 355.9 | 330.7 |  |  |
| peg-unplug-side-v3 | hard | 0.383 | 0.581 | 300 | 7256 | 42/100 (0.42, [0.33, 0.52]) | 68/100 (0.68, [0.58, 0.76]) | +0.260 | 34 | 8 | 342.7 | 240.0 |  |  |
| pick-place-wall-v3 | hard | 0.350 | 0.527 | 300 | 5364 | 12/100 (0.12, [0.07, 0.20]) | 33/100 (0.33, [0.25, 0.43]) | +0.210 | 23 | 2 | 450.7 | 364.2 |  |  |
| plate-slide-back-v3 | hard | 0.200 | 0.385 | 300 | 3583 | 13/100 (0.13, [0.08, 0.21]) | 88/100 (0.88, [0.80, 0.93]) | +0.750 | 75 | 0 | 453.0 | 112.2 |  |  |
| shelf-place-v3 | hard | 0.167 | 0.368 | 300 | 5898 | 21/100 (0.21, [0.14, 0.30]) | 45/100 (0.45, [0.36, 0.55]) | +0.240 | 33 | 9 | 414.0 | 324.0 |  |  |
| stick-pull-v3 | hard | 0.233 | 0.406 | 300 | 8097 | 6/100 (0.06, [0.03, 0.12]) | 54/100 (0.54, [0.44, 0.63]) | +0.480 | 50 | 2 | 475.8 | 288.1 |  |  |
| handle-pull-side-v3 | very hard | 0.033 | 0.327 | 300 | 5076 | 0/100 (0.00, [0.00, 0.04]) | 6/100 (0.06, [0.03, 0.12]) | +0.060 | 6 | 0 | 500.0 | 482.0 |  |  |
| lever-pull-v3 | very hard | 0.050 | 0.331 | 300 | 4940 | 4/100 (0.04, [0.02, 0.10]) | 15/100 (0.15, [0.09, 0.23]) | +0.110 | 14 | 3 | 483.4 | 437.1 |  |  |
| pick-out-of-hole-v3 | very hard | 0.067 | 0.334 | 300 | 7650 | 14/100 (0.14, [0.09, 0.22]) | 45/100 (0.45, [0.36, 0.55]) | +0.310 | 38 | 7 | 446.1 | 332.4 |  |  |
| pick-place-v3 | very hard | 0.217 | 0.395 | 300 | 2972 | 4/100 (0.04, [0.02, 0.10]) | 25/100 (0.25, [0.18, 0.34]) | +0.210 | 21 | 0 | 482.9 | 392.1 |  |  |
| reach-v3 | very hard | 0.233 | 0.406 | 300 | 2555 | 29/100 (0.29, [0.21, 0.39]) | 20/100 (0.20, [0.13, 0.29]) | -0.090 | 6 | 15 | 376.7 | 414.3 |  |  |
| soccer-v3 | very hard | 0.050 | 0.331 | 300 | 4382 | 2/100 (0.02, [0.01, 0.07]) | 13/100 (0.13, [0.08, 0.21]) | +0.110 | 13 | 2 | 495.0 | 446.7 |  |  |

## Tier macro averages

Macro averages give each task equal weight. Pooled rates are shown beside them.

| Tier | Tasks | Macro base | Macro steered | Macro improvement | Pooled base | Pooled steered |
|---|---:|---:|---:|---:|---:|---:|
| medium | 16 | 0.489 | 0.614 | +0.126 | 0.489 | 0.614 |
| hard | 13 | 0.237 | 0.535 | +0.298 | 0.237 | 0.535 |
| very hard | 6 | 0.088 | 0.207 | +0.118 | 0.088 | 0.207 |

## What the shared compressor changes

The compressor is the same checkpoint on every task. Differences in the success-rate change therefore mix the shared representation with the task's baseline difficulty and its exponent.
The improvement-versus-baseline plot is colored by the frozen tier so a gain on a medium task is not read as the same result as a gain on a very-hard task.

Tasks with a lower steered rate: push-v3, reach-v3.
Tasks whose scene-clustered 95% interval for the improvement lies entirely below zero: push-v3.

A negative interval means the paired episodes, with repeated noises kept inside their scene, do not support a gain. Those tasks stay in the table.


## Reproducibility

- git_commit: `fc0a43066bdd25b7739230f8b13329b3f46645ae`
- lerobot_commit: `2b8aeee410753fcfaa44ec259707474bf6141b62`
- policy: `lerobot/smolvla_metaworld`
- checkpoint_sha256: `8ac7e5179796b19763505926c90a4fcf02314f64e498430d784f7c254d298dae`

Commands:

```bash
python scripts/orchestrate_general_data.py --config configs/general_task_benchmark.yaml
python scripts/train_general_compressor.py --config configs/general_task_benchmark.yaml
python scripts/build_general_memory_banks.py
python scripts/calibrate_general_steering.py
python scripts/eval_general_benchmark.py --smoke
python scripts/eval_general_benchmark.py
python scripts/report_general_benchmark.py
```

## Data plan

Existing validated splits are kept. Memory pools already above 300 are not reshuffled; the bank uses their first 300 ids.

- `assembly-v3`: complete
- `basketball-v3`: complete
- `bin-picking-v3`: complete
- `box-close-v3`: complete
- `button-press-topdown-v3`: complete
- `button-press-topdown-wall-v3`: complete
- `button-press-v3`: complete
- `button-press-wall-v3`: complete
- `coffee-button-v3`: complete
- `coffee-pull-v3`: complete
- `coffee-push-v3`: complete
- `dial-turn-v3`: complete
- `disassemble-v3`: complete
- `door-close-v3`: complete
- `door-lock-v3`: complete
- `door-open-v3`: complete
- `door-unlock-v3`: complete
- `drawer-close-v3`: complete
- `drawer-open-v3`: complete
- `faucet-close-v3`: complete
- `faucet-open-v3`: complete
- `hammer-v3`: complete
- `hand-insert-v3`: complete
- `handle-press-side-v3`: complete
- `handle-press-v3`: complete
- `handle-pull-side-v3`: complete
- `handle-pull-v3`: complete
- `lever-pull-v3`: complete
- `peg-insert-side-v3`: select_existing_memory
- `peg-unplug-side-v3`: complete
- `pick-out-of-hole-v3`: complete
- `pick-place-v3`: complete
- `pick-place-wall-v3`: complete
- `plate-slide-back-side-v3`: complete
- `plate-slide-back-v3`: complete
- `plate-slide-side-v3`: complete
- `plate-slide-v3`: complete
- `push-back-v3`: complete
- `push-v3`: complete
- `push-wall-v3`: complete
- `reach-v3`: complete
- `reach-wall-v3`: complete
- `shelf-place-v3`: complete
- `soccer-v3`: complete
- `stick-pull-v3`: complete
- `stick-push-v3`: complete
- `sweep-into-v3`: complete
- `sweep-v3`: complete
- `window-close-v3`: complete
- `window-open-v3`: complete

New scripted demonstrations still required: 0.
