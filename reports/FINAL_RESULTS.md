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

`holdout10_retrieve_then_steer.md`: Base 0.581, RtS-adapted 0.652 (retrieval 7.9 ms, planning 87.3 ms), ours 0.690 (0.3 ms, 116.6 ms). Adapted fixed-guidance baseline, not a published VLAC reproduction. Jsonl paired discordant (n=1000): ours-only success 129, RtS-only success 91; the markdown report lists those two numbers swapped.

## 7. Experiment G — diagnostics

3-task (dial-turn, hammer, reach) `holdout10_diffusion_ablation.md`: Base 0.477, ours 0.430, RtS 0.467, intention+RtS init 0.450, t≤0.2 off 0.427, t≤0.1 off 0.437, DTW top-10 0.407. Distinct from 35-task t≤0.1-off 0.539.

## 8. Experiment H — reduced-step inference

Not in this clone (missing `c26b606` / `siri-diffusion-steps-pilot-results`). Spec numbers are not copied into figures. The planned 28,000-rollout study is not completed.

## 9. Figures

`reports/paper/figures/fig1_architecture.{pdf,png}` through `fig5_competing.{pdf,png}`. Fig4 includes E100 (0.702). Fig6 omitted (H missing).

## 10. Audit

`reports/RESULTS_AUDIT.md`.

## 11. Claims we do not make

No claim that memory uniquely accelerates flow convergence. No statistical equivalence from matching aggregates. No whole-bank 120× storage reduction. Autonomous insertions are not free: 1,000 successes took 1,685 attempts.

## 12. Remaining submission work

Siri 1,600-rollout jsonl (commit `c26b606`) is still missing, so figure 6 is omitted. Camera-ready prose, IROS/RA-L formatting, and any editor polish remain. Do not launch extra GPU size sweeps.
