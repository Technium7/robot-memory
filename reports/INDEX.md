# Result index

Canonical pointers. Historical files stay in place.

## Paper default (PCA-8 intention k3)

| Experiment | Report | Jsonl / summary |
|---|---|---|
| 35-task nested E50 | `reports/general_task_benchmark/pca8_e50_remaining.md` | `results/general_task_benchmark/pca8_e50_remaining/` plus holdout `holdout10_representation_ablation/eval/pca8/n50/` |
| Top-1 and t≤0.1-off | `reports/general_task_benchmark/pca8_e50_method_compare.md` | `results/general_task_benchmark/pca8_e50_method_compare/` |
| Representation ablation | `reports/general_task_benchmark/holdout10_representation_ablation.md` | `results/general_task_benchmark/holdout10_representation_ablation/` |
| Memory sizes (learned compressor) | `reports/general_task_benchmark/ema_holdout10_memory_sizes.md` | `results/general_task_benchmark/ema_compressor_holdout10/memory_sizes/` |
| Raw Last-H E50 | `reports/general_task_benchmark/ema_holdout10_e50_full_h.md` | `results/general_task_benchmark/ema_compressor_holdout10/e50_full_h/` |
| PCA-8 continual | `reports/general_task_benchmark/holdout10_pca8_continual_ours.md` | `results/general_task_benchmark/holdout10_pca8_continual/ours/` |
| PCA-8 E100 | `reports/general_task_benchmark/pca8_e100_holdout.md` | `results/general_task_benchmark/pca8_e100_holdout/` |
| RtS-adapted | `reports/general_task_benchmark/holdout10_retrieve_then_steer.md` | `results/general_task_benchmark/holdout10_retrieve_then_steer/` |
| 3-task diffusion diagnostic | `reports/general_task_benchmark/holdout10_diffusion_ablation.md` | `results/general_task_benchmark/holdout10_diffusion_ablation/` |
| Reduced-step pilot (Last-H top-1, shared M50; not PCA-8) | `reports/diffusion_steps_pilot.md` | `results/diffusion_steps/pilot/` (`c26b606`) |
| Reduced-step PCA-8 E50 (Experiment H) | `results/diffusion_steps/pca8_e50_holdout10/sweep/report.md` | `results/diffusion_steps/pca8_e50_holdout10/` |
| Generated tables/figures | `reports/paper/` | from `scripts/generate_paper_results.py` |

## Preserved, not headline

Original 50-task compressor shared-memory 35-task eval: `reports/general_task_benchmark/report.md`, `ema_intention_m50.md`, `results/general_task_benchmark/sync20_mask25/`.
