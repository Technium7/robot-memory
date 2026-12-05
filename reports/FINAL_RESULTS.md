# Final results (PCA-8 default)

Working title: **Learning from Experience without Weight Updates: Compact Episodic Memory for Vision-Language-Action Models**. Target IROS 2027 (RA-L alternative).

Every number cites the experiment report and the `paper-final` sources. The original learned-compressor large-scale shared-memory benchmark is not a headline result.

## 1. Default method

Frozen Meta-World SmolVLA. Retrieval keys: PCA-8 of pooled 960-D Last-H, existing 40-task fit (125,386 windows, `pca8.npz`). Cosine top-3, five-step intention rerank, velocity mix, `clip(r/cosine, 0.05, 4)`, weight 1.0, chunk 50, steer 25, replan 20, 10 flow steps. Late cutoff off. Config: `configs/pca8_default.yaml`.

## 2. Experiment B — 35-task nested E50

Source: `reports/general_task_benchmark/pca8_e50_remaining.md`, `pca8_e50_method_compare.md`.

| Split | Base A20 | Intention k3 | Top-1 | t≤0.1 off |
|---|---:|---:|---:|---:|
| remaining-25 | 0.415 | 0.526 | 0.518 | 0.484 |
| holdout-10 | 0.581 | 0.690 | 0.672 | 0.678 |
| all-35 | 0.463 | 0.573 | 0.562 | 0.539 |

Headline: about +11 pp vs Base A20 on 35 tasks (0.463 → 0.573). Regenerated CSV: `reports/paper/tables/experiment_b_35task.csv`.

## 3. Experiment C — representation (holdout-10, nested E50)

Source: `holdout10_representation_ablation.md`. Random/PCA/learned: 2-D 42.5/52.4/51.9; 4-D 62.7/63.6/58.2; 8-D 68.9/69.0/—; 16-D 68.1/69.9/—; 32-D 70.5/68.6/—; 64-D 68.8/69.2/68.4. Raw Last-H 69.0%. Base 58.1%. 8-D vs 960-D is retrieval-key dimensionality only.

## 4. Experiment D — expert sizes

Learned compressor n=1,5,10,50,100: `ema_holdout10_memory_sizes.md` (n=50 0.684, n=100 0.696). Last-H E50 0.690 (`ema_holdout10_e50_full_h.md`). PCA-8 E1/E5 were not launched. PCA-8 E100 (this branch): 0.702 on the ten held-out tasks (`pca8_e100_holdout.md`, 1,000 jsonl rows).

## 5. Experiment E — continual plus E100

PCA-8 continual (`holdout10_pca8_continual_ours.md`): Base 0.581, E10 0.549, E50 0.690, E10+A50 0.670, E10+A100 0.695. Acquisition attempts to 500 then 1000 autonomous successes: 887 and 1685 (second 500 in 798). PCA-8 E100 is 0.702 vs E10+A50 0.670 and E10+A100 0.695. E100 (100 expert demos) is not the same size as E10+A100 (110 stored episodes). Per-task E100: dial-turn 20, disassemble 76, drawer-open 95, hammer 69, handle-pull 61, plate-slide-back 100, plate-slide 100, push-wall 87, reach 35, sweep-into 59 (all /100).

## 6. Experiment F — RtS-adapted

`holdout10_retrieve_then_steer.md`: Base 0.581, RtS-adapted 0.652 (retrieval 7.9 ms, planning 87.3 ms), ours 0.690 (0.3 ms, 116.6 ms). Adapted fixed-guidance baseline, not a published VLAC reproduction. Paired discordant episodes (n=1000), recomputed from jsonl: ours-only success 129, RtS-only success 91. The report uses those counts.

## 7. Experiment G — diagnostics

3-task (dial-turn, hammer, reach) `holdout10_diffusion_ablation.md`: Base 0.477, ours 0.430, RtS 0.467, intention+RtS init 0.450, t≤0.2 off 0.427, t≤0.1 off 0.437, DTW top-10 0.407. Distinct from 35-task t≤0.1-off 0.539.

## 8. Experiment H — reduced-step inference

Source: `c26b6069b2a06ead7b9435c9ecc7ae742458fc29` on `siri-diffusion-steps-pilot-results`, `reports/diffusion_steps_pilot.md`, 1,600 jsonl rows under `results/diffusion_steps/pilot/`. Protocol is the original learned Last-H compressor, cosine top-1, and 35-task shared M50 — **not** PCA-8 intention.

| Steps | Base success | Memory success | Base p50 (ms) | Memory p50 (ms) |
|---:|---:|---:|---:|---:|
| 10 | 33.5% | 52.5% | 335.0 | 338.5 |
| 8 | 34.0% | 52.5% | 280.0 | 289.7 |
| 6 | 33.0% | 54.5% | 236.4 | 246.8 |
| 4 | 36.5% | 54.5% | 188.1 | 197.8 |

Main comparison: 4-step memory 54.5% / 197.8 ms vs 10-step base 33.5% / 335.0 ms. The planned 28,000-rollout Last-H study is not completed. Do not claim memory uniquely accelerates flow convergence.

### PCA-8 E50, 8,000 rollouts

Source: `results/diffusion_steps/pca8_e50_holdout10/sweep/`, starting commit `006d21550b5d9f4925bacd3c1ef718cd2940fe4b`. Frozen SmolVLA, one GPU, existing nested seed-0 PCA-8 E50 banks, no PCA refit. Fresh ten-step macros are base 59.0% and PCA-8 68.7%, against the published 58.1% and 69.0% (47 and 51 episode-level success mismatches out of 1,000). Paired tests use the fresh rows.

| Flow evaluations | Base success | Memory success | Base p50 / p95 (ms) | Memory p50 / p95 (ms) |
|---:|---:|---:|---:|---:|
| 10 | 59.0% | 68.7% | 113.6 / 127.5 | 116.9 / 131.0 |
| 8 | 60.2% | 69.9% | 95.9 / 110.0 | 98.6 / 112.9 |
| 6 | 58.8% | 70.4% | 78.1 / 92.2 | 80.4 / 94.2 |
| 4 | 61.8% | 71.7% | 60.0 / 73.9 | 62.3 / 75.9 |

Paragraph:

> Frozen SmolVLA was rolled out for 1,000 episodes on each of ten holdout tasks, with and without the published PCA-8 E50 intention controller, at 10, 8, 6, and 4 Euler steps (8,000 rollouts on one GPU). At 10 flow evaluations, unsteered success is 59.0% with planning p50/p95 113.6/127.5 ms, and PCA-8 E50 intention is 68.7% at 116.9/131.0 ms. At 8 flow evaluations, unsteered success is 60.2% with planning p50/p95 95.9/110.0 ms, and PCA-8 E50 intention is 69.9% at 98.6/112.9 ms. At 6 flow evaluations, unsteered success is 58.8% with planning p50/p95 78.1/92.2 ms, and PCA-8 E50 intention is 70.4% at 80.4/94.2 ms. At 4 flow evaluations, unsteered success is 61.8% with planning p50/p95 60.0/73.9 ms, and PCA-8 E50 intention is 71.7% at 62.3/75.9 ms. The fresh ten-step macros are base 59.0% and PCA-8 68.7%, compared with the published 58.1% and 69.0%; paired tests below use the fresh rows. Four-step PCA-8 minus the fresh ten-step base is 12.7 percentage points (95% CI 9.7 to 15.8). At four steps, PCA-8 minus unsteered is 9.9 points (95% CI 7.2 to 12.7; memory-only successes 167, base-only 68). The interaction (memory_4 − memory_10) − (base_4 − base_10) is 0.2 points (95% CI −2.6 to 2.9). The paired interaction intervals do not sit above zero, so this sweep does not support a claim that memory improves tolerance to step reduction. No acceptable loss was prespecified, so a point estimate near the ten-step rate is not noninferiority. At four steps the paired memory-minus-base difference is negative on reach-v3. Across budgets, memory is below unsteered on dial-turn-v3 at 10, 8, and 6 steps, drawer-open-v3 at 10 steps, and reach-v3 at 10, 8, 6, and 4 steps. The learned Last-H top-1 shared-M50 pilot is a separate experiment and is unchanged.

Caption:

> PCA-8 E50 intention versus unsteered SmolVLA as the flow budget falls from 10 to 4 evaluations. Left: task-macro success on ten holdout tasks, 100 episodes each. Right: the same rates against steady-state planning latency (median), measured from observation preprocessing through the filled action queue and excluding each condition's first three replans. This figure is not the learned Last-H pilot.

## 9. Figures

`reports/paper/figures/fig1_architecture.{pdf,png}` through `fig6_reduced_step.{pdf,png}`, plus `fig6_reduced_step_pca8.{pdf,png}`. Fig4 includes E100 (0.702). Fig6 is the 1,600-rollout Last-H top-1 shared-memory pilot, not PCA-8. `fig6_reduced_step_pca8` is the 8,000-rollout PCA-8 E50 sweep.

## 10. Audit

`reports/RESULTS_AUDIT.md`.

## 11. Claims we do not make

No claim that memory uniquely accelerates flow convergence. The PCA-8 reduced-step interaction intervals include zero, so this sweep does not show that memory improves tolerance to fewer flow steps, and it is not a noninferiority result. No statistical equivalence from matching aggregates. No whole-bank 120× storage reduction. Autonomous insertions are not free: 1,000 successes took 1,685 attempts.

## 12. Remaining submission work

Camera-ready prose, IROS 2027 / RA-L formatting, and editor polish remain. The 1,600-rollout Last-H pilot and the 8,000-rollout PCA-8 sweep are both recorded. Do not report the 28,000-rollout Last-H study as done. Do not launch extra GPU size sweeps.
