# Reproducibility

Default method: frozen Meta-World SmolVLA with PCA-8 intention velocity steering. Authoritative knobs: `configs/pca8_default.yaml`.

## PCA-8 fit (do not retrain)

- Path: `results/general_task_benchmark/holdout10_representation_ablation/projections/pca8.npz`
- 40 training tasks, 125,386 Last-H windows, 8 components, unwhitened, L2-normalized keys.

## CPU checks

```bash
python -m pytest tests/test_pca8_e100_holdout.py tests/test_generate_paper_results.py tests/test_pca8_e50_method_compare.py tests/test_holdout10_pca8_continual.py tests/test_linear_projections.py tests/test_flow_steering.py
python scripts/generate_paper_results.py
```

`generate_paper_results.py` reads jsonl only. It does not use a GPU and does not rerun rollouts. Figure 6 is rebuilt from `results/diffusion_steps/pilot/` (1,600 Last-H top-1 shared-M50 rollouts, not PCA-8).

## PCA-8 E100 (the only new full GPU eval on `paper-final`)

```bash
python -u scripts/eval_pca8_e100_holdout.py --device cuda --mode eval
```

Nested prefixes: E10 ⊂ E50 ⊂ E100, acquisition seed 0, published per-task m300 pools. Online insertion off. E50 jsonl is reused.

## What not to run for the paper default

Do not retrain PCA or any compressor. Do not launch the original 50-task shared-memory benchmark as a headline eval. Do not treat `general_last_h_ema.pt` (40-task holdout compressor) as the default retrieval encoder.
