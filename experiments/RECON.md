# Phase 0 reconnaissance

Branch point: `origin/main` at `b9afe458e3639bb958a24e2ff835ba0dc985c214`. No PCA refit, no SmolVLA training, no published jsonl overwritten, no phases 1–3.

`docs/EXPERIMENT_PLAN.md` is a byte copy of the uploaded plan.

## What the current code does

Frozen `lerobot/smolvla_metaworld`. Default knobs are `configs/pca8_default.yaml`: PCA-8 of pooled 960-D Last-H, unwhitened, L2 keys, intention top-3, direction rerank, one retrieved chunk, weight 1, exponent `clip(r/cosine, 0.05, 4)`, chunk 50, steer the first 25 steps, replan every 20, 10 flow steps, late cutoff off. `r` is `p_calibration` from `results/general_task_benchmark/steering_manifest.json` (60 episodes per task: 20 scenes × 3 noise seeds).

### Banks

Expert banks are nested prefixes of the published per-task `m300` pools (`results/general_task_benchmark/banks/<task>/m300.npz`, 300 unique episode ids). `nested_episode_sets` (`src/robot_memory/memory_bank.py`) draws one `np.random.default_rng(seed)` permutation and takes prefixes. Seed 0 with the on-disk pool order gives the same E10 and the same E50 set for size lists `(1, 5, 10, 50)` and `(10, 50, 100)`. Checked on all ten holdout tasks: the committed PCA-8 E50 `source_episodes` sets match that draw. The sidecar list order is not the permutation order.

| Bank | Entry point | Size list | Seed | Written during eval? |
|---|---|---|---|---|
| PCA-8 E1/E5/E10/E50 | `scripts/eval_holdout10_representation_ablation.py` (`_projected_bank`) | `(1, 5, 10, 50)` | `ACQUISITION_SEED = 0` | No. Eval appends jsonl only. |
| PCA-8 E100 | `scripts/eval_pca8_e100_holdout.py` | `(10, 50, 100)` | same 0 | No. `online_insertion` is false. Reuses the E50 jsonl. |
| E10 + autonomous | `scripts/run_holdout10_pca8_continual.py` | expert prefix size 10, then successes | 0 | Acquisition inserts. The later eval does not. |

PCA itself is a deterministic covariance SVD (`fit_pca`). `random_state` is stored as 0 and then discarded. The fit lives at `results/general_task_benchmark/holdout10_representation_ablation/projections/pca8.npz` (40 tasks, 125,386 windows). Do not refit it.

### Acquisition

`scripts/run_holdout10_pca8_continual.py` (`PROTOCOL = holdout10-pca8-continual`):

- Seeds a dynamic bank with the nested E10 expert windows.
- Candidate episodes come from `diagnostic_candidates` (manifest roles other than `online_eval`, seeds disjoint from online eval), then one `default_rng(0)` permutation.
- Each attempt calls `eval_kv_steering._rollout` with the manifest scene seed as both the env seed and the torch seed.
- On success only, `bank.add_windows` stores the executed replan windows and `bank.save` writes the bank. Failures are logged and not inserted.
- Checkpoints at 50 and 100 autonomous successes. Cap `MAX_ATTEMPTS = 1000` per task.
- Eval of `E10`, `E10+A50`, and `E10+A100` reads the frozen bank and appends jsonl. It does not call `add_windows`.

### Evaluation does not write memory

Published E50, E100, unsteered A20, and RtS-adapted evals only append jsonl. `configs/pca8_default.yaml` says `online_insertion: successful_executed_trajectories_only`. That describes the continual acquisition writer, not the frozen evals. Keep eval frozen.

### RtS-adapted baseline

`scripts/eval_holdout10_retrieve_then_steer.py`, protocol `holdout10-retrieve-then-steer`. Same nested seed-0 PCA-8 E50 banks as ours. Adapter: `src/robot_memory/retrieve_then_steer.py` and `src/robot_memory/rts_steering.py`.

Upstream pin: `https://github.com/ZJC25127/Retrieve-then-Steer` commit `c65a25f8fdb65345742d657356f60894eaf425da`. `UPSTREAM_DEFAULTS` is the paper config (top-10, similarity threshold 0.9991, phase filter, adaptive `t0` in `[0.75, 1]`, no DTW filter). The holdout run does **not** use that config. `HOLDOUT_RTS` is the stripped baseline:

- top-10, `tau=0.05`, DTW filter on (drop half, keep at least 3)
- fixed `t0=0.6` (`adaptive_t0=False`), so 6 Euler steps of a 10-step budget
- `phase_filter=False`, `threshold=None`
- no online VLAC writer, no progress filter, no confidence-adaptive init
- SmolVLA + Meta-World 4-D actions, PCA-8 keys, not π0.5 / LIBERO

The script's own provenance string says this is not a reproduction of the published system. Logged macro on the ten holdout tasks is 0.652 (`results/general_task_benchmark/holdout10_retrieve_then_steer/summary.json`).

## Entry points

| Role | Command / module | Output |
|---|---|---|
| Holdout roster | `choose_holdout` in `scripts/run_compressor_task_holdout.py`, seed 42 | `results/general_task_benchmark/compressor_holdout10/selection.json` |
| Unsteered replan-20 | historical driver `results/general_task_benchmark/sync20_mask25/run_all35.py` | `sync20_mask25/<task>/base_a20.jsonl` |
| PCA-8 E50 eval | `scripts/eval_holdout10_representation_ablation.py` | `holdout10_representation_ablation/eval/pca8/n50/<task>.jsonl` |
| E10 / E10+A50 / E10+A100 | `scripts/run_holdout10_pca8_continual.py` | `holdout10_pca8_continual/ours/eval/` and `acquisition/` |
| E100 | `scripts/eval_pca8_e100_holdout.py` | `pca8_e100_holdout/eval/pca8/n100/` |
| RtS-adapted | `scripts/eval_holdout10_retrieve_then_steer.py` | `holdout10_retrieve_then_steer/eval/E50/` |
| Calibration | `scripts/calibrate_general_steering.py` | `calibration/<task>.jsonl`, then `steering_manifest.json` |
| Paper numbers from jsonl | `scripts/generate_paper_results.py` | `reports/paper/` |
| Authoritative knobs | `configs/pca8_default.yaml` | read by `robot_memory.pca8_defaults` |

Shared rollout: `scripts/eval_kv_steering.py` `_rollout`. It sets `torch.manual_seed` and `np.random.seed` to the episode seed, then lets LeRobot reset the env with that seed. Success is any success flag before done.

## Seed map

There are no separate `memory_seed`, `acq_seed`, `eval_seed`, and `calib_seed` arguments. One integer is reused, or the seed is missing.

| Factor | Where it is fixed | What it actually is |
|---|---|---|
| Holdout split | `HOLDOUT_SEED = 42` | `random.Random(42).sample` of the 35 eval tasks, then sorted. |
| Expert-bank draw | `ACQUISITION_SEED = 0` | `np.random.default_rng(0)` permutation of `m300` ids. Same constant in the representation, continual, E100, and RtS scripts. |
| Acquisition candidate order | same `0` | `default_rng(0)` again, on the diagnostic-candidate list. Independent stream from the bank draw only because it is a second `default_rng(0)` call, not a distinct seed argument. |
| Eval episodes | none at eval time | First 100 ids in `manifest["roles"]["online_eval"]`. The scene seed is `manifest["episodes"][id]["seed"]`. |
| Eval noise | same integer as the scene seed | `_rollout(runtime, seed, seed, ...)`. Torch and NumPy are seeded with that integer inside `_rollout` (`np.random.seed` is process-global). |
| Calibration scenes | `calibration_plan` | `max(manifest seed) + 1000`, then the next 20 unused integers. Not a `calib_seed`. |
| Calibration noise | `range(CALIBRATION_NOISES)` with `CALIBRATION_NOISES = 3` | Noise seeds 0, 1, 2 on each calibration scene. This is the only place scene and noise are different integers. |
| Meta-World task slot | LeRobot `MT1(task, seed=42)` | Documented in `README.md`. Episode `reset(seed=...)` then varies the scene. The task slot stays `train_tasks[0]`. |
| PCA | `fit_pca(..., random_state=0)` | Argument is deleted. SVD is deterministic given row order. |
| Random projection (not the default) | `random_projection_matrix(seed=0)` | Unused by PCA-8 intention. |
| Intention noise probe | `intent_steering._noise_variance` | `generator.manual_seed(0)` and `10_000 + offset`. Not on the published intention-k3 path (`noise_samples` stays unused there). |

`src/robot_memory/continual.py` also defines `ACQUISITION_SEEDS = (0, 1, 2)` for an older few-shot protocol. The holdout PCA-8 continual script does not iterate it. It hardcodes 0.

Threading four explicit seeds through `_rollout`, the manifest, calibration, and every eval script would change the eval stack. The user instruction for this phase says to stop after the writeup in that case. No seed-threading patch is in this branch. A bit-for-bit test would also be a poor proof: the later ten-step rerun in `results/diffusion_steps/pca8_e50_holdout10/sweep/` used the same episode ids and still disagreed with the published success bits on 47 unsteered and 51 PCA-8 episodes out of 1,000. That rerun is not the reference log.

## Log versus the section 0 table

Recomputed from jsonl. Task-macro is the unweighted mean of the ten per-task rates. Deltas are log minus table. Nothing was re-rolled.

| Condition | Table (10 held-out) | Log | Delta |
|---|---:|---:|---:|
| Unsteered | 58.1 | 58.1 (581/1000), `sync20_mask25/<task>/base_a20.jsonl` | 0 |
| E50 direction rerank | 69.0 | 69.0 (690/1000), `holdout10_representation_ablation/eval/pca8/n50/` | 0 |
| E10+A50 yield | 67.0 and 887 attempts | eval 67.0 (670/1000); attempts to 50 successes sum to 887 | 0 |

Per-task unsteered successes /100: dial-turn 33, disassemble 46, drawer-open 85, hammer 66, handle-pull 7, plate-slide-back 92, plate-slide 100, push-wall 79, reach 44, sweep-into 29.

Per-task E50: 27, 72, 87, 75, 59, 100, 100, 91, 27, 52.

Per-task E10+A50: 32, 76, 85, 67, 53, 96, 100, 87, 31, 43.

Attempts to 50 autonomous successes: 142, 63, 56, 72, 100, 50, 50, 68, 187, 99 (sum 887). The same acquisition logs reach 100 successes in 1,685 attempts. That matches the table's E10+A100 row. E10 eval macro is 54.9 and E10+A100 eval macro is 69.5, also from those jsonl. They were not required for the stop decision.

The 35-task row (46.3 / 57.3) is what `scripts/generate_paper_results.py` already asserts from `pca8_e50_method_compare/summary.json`. This phase did not recompute that file's source rows beyond the ten-task unsteered logs.

## GPU-hour estimate for sections 4–6

No 5-episode probe. Existing `wall_seconds` are enough. `wall_seconds` is the whole episode (environment plus policy), which is the time the GPU is held. Planning latency alone is about 0.1 s and would undercount.

| Source | n | Mean seconds |
|---|---:|---:|
| Published unsteered, 10 holdout, `base_a20.jsonl` | 1,000 | 2.627 |
| Published unsteered, all 35 tasks, `base_a20.jsonl` | 3,500 | 3.145 |
| PCA-8 flow-10, same 10 holdout tasks, `diffusion_steps/pca8_e50_holdout10/sweep/flow10/pca8` | 1,000 | 2.357 |
| Continual acquisition, all 1,685 attempts | 1,685 | 2.815 |

35-task steered wall time is not logged. The estimate uses `3.145 * (2.357 / 2.627) = 2.822` seconds, the 35-task unsteered mean scaled by the holdout memory/base ratio. Calibration uses the 35-task unsteered mean. RtS episode logs have planning time but not wall time. Sim time dominates, so RtS eval uses the same steered rates. Row hours below are rounded; the section totals are the sum of the unrounded products.

Episode counts follow the plan. Unsteered is once. Five seeds. The ten-task matrix per seed is E10, E50, E100, E60, E110, E10+A50, E10+A100, A50, A100 (9 × 1,000). The 35-task E50 run is 35 × 100 × 5. Acquisition yield is the measured 1,685 attempts per seed, not the 1,000 cap. Cold start uses the plan's 1,000-attempt cap (10 × 1,000 × 5). Section 6 adds full RtS and RtS-adapted on top of ours: 35-task E50, their own expanding acquisition, and an A100 eval on the ten holdout tasks. The optional B3 size sweep and the unspecified RtS tuning grid are not in the total. Adding them would only raise it.

| Block | Episodes | Seconds each | GPU-hours |
|---|---:|---:|---:|
| 10-task unsteered, once | 1,000 | 2.627 | 0.73 |
| 10-task steered, 9 conditions × 5 seeds | 45,000 | 2.357 | 29.46 |
| 35-task unsteered, once | 3,500 | 3.145 | 3.06 |
| 35-task E50 × 5 | 17,500 | 2.822 | 13.72 |
| Acquisition × 5 (measured yield) | 8,425 | 2.815 | 6.59 |
| Calibration, 35 tasks × 60 × 5 | 10,500 | 3.145 | 9.17 |
| **Section 4** | | | **62.7** |
| Cold start at the 1,000 cap | 50,000 | 2.815 | 39.1 |
| **Section 5** | | | **39.1** |
| RtS + RtS-adapted, 35-task E50 × 5 | 35,000 | 2.822 | 27.4 |
| Their acquisition × 5 | 16,850 | 2.815 | 13.2 |
| Their A100 eval, 10 tasks × 5 | 10,000 | 2.357 | 6.5 |
| **Section 6, lower bound** | | | **47.2** |
| **Sections 4–6** | | | **149** |

The 48-hour cap is exceeded. Section 4 alone is 62.7 hours. Dropping calibration and pricing every 35-task steered episode at the faster holdout memory rate (2.357 s) still leaves section 4 at about 51 hours. Phases 1–3 were not started.
