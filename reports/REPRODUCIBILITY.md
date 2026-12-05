# Reproducibility

Default method: frozen Meta-World SmolVLA with PCA-8 intention velocity steering. Authoritative knobs: `configs/pca8_default.yaml`. Historical experiment scripts keep the constants they were run with. They are not rewritten from that file, and a re-run of a completed jsonl is skipped.

Set `PYTHONPATH=src` from the repository root. The `robot-memory` environment is the one `scripts/setup.sh` creates.

## PCA-8 fit (do not retrain)

- Path: `results/general_task_benchmark/holdout10_representation_ablation/projections/pca8.npz`
- 40 training tasks, 125,386 Last-H windows, 8 components, unwhitened, L2-normalized keys.
- `python -c "from robot_memory.pca8_defaults import require_pca8_fit; require_pca8_fit()"` checks that file against the config. It does not refit PCA.

## Rebuild the paper numbers from committed rollouts (CPU)

```bash
python -m pytest tests/test_pca8_e100_holdout.py tests/test_generate_paper_results.py tests/test_pca8_e50_method_compare.py tests/test_holdout10_pca8_continual.py tests/test_linear_projections.py tests/test_flow_steering.py tests/test_retrieve_then_steer.py
python scripts/generate_paper_results.py
```

`generate_paper_results.py` reads jsonl only. It does not use a GPU and does not rerun rollouts. It exits if a headline macro, the PCA-8 E100 rate, the acquisition attempt totals, the reduced-step pilot, or the Retrieve-then-Steer paired sentence disagrees with `reports/FINAL_RESULTS.md`. Figure 6 is rebuilt from `results/diffusion_steps/pilot/` (1,600 Last-H top-1 shared-M50 rollouts, not PCA-8). Figure `fig6_reduced_step_pca8` is rebuilt from `results/diffusion_steps/pca8_e50_holdout10/sweep/` when that plan exists. The two figures are different experiments.

## PCA-8 reduced-step Experiment H

Starting commit for this run: `006d21550b5d9f4925bacd3c1ef718cd2940fe4b`. One GPU. Do not refit PCA. The Last-H pilot is not an input.

```bash
python -u scripts/eval_pca8_reduced_steps.py --stage smoke --device cuda
python -u scripts/eval_pca8_reduced_steps.py --stage sweep --device cuda
python scripts/report_pca8_reduced_steps.py
```

Smoke is 24 rollouts (push-wall and reach, three episodes, 10 and 4 steps, both arms) and must pass before the sweep. The sweep is 8,000 rollouts. Pass `--resume` to continue a frozen `plan.json`. `--report-only` rewrites the CSV, figure, and markdown from the jsonl.

These commands rewrite the experiment markdown from the same jsonl. They load the PCA fit and do not start rollouts:

```bash
python scripts/eval_pca8_e50_remaining.py --mode report
python scripts/eval_pca8_e50_method_compare.py --mode report
python scripts/eval_pca8_e100_holdout.py --mode report
python scripts/eval_holdout10_retrieve_then_steer.py --mode report
python scripts/eval_holdout10_representation_ablation.py --mode report
python scripts/run_holdout10_pca8_continual.py --report-only --method ours
python scripts/eval_holdout10_diffusion_ablation.py --mode report
python scripts/eval_holdout10_intention_t01.py --mode report
```

## Re-run a GPU eval

Completed episode logs are left in place. Passing `--mode eval` resumes missing episodes and does not resample a finished task. Do not delete a jsonl and re-roll it if the goal is to match the published table: the published file is the result.

```bash
python -u scripts/eval_pca8_e50_remaining.py --device cuda --mode eval
python -u scripts/eval_pca8_e50_method_compare.py --device cuda --mode eval
python -u scripts/eval_pca8_e100_holdout.py --device cuda --mode eval
python -u scripts/eval_holdout10_retrieve_then_steer.py --device cuda --mode eval
python -u scripts/eval_holdout10_representation_ablation.py --device cuda --mode eval
python -u scripts/run_holdout10_pca8_continual.py --device cuda --skip-smoke --method ours
python -u scripts/eval_holdout10_diffusion_ablation.py --device cuda --mode eval
python -u scripts/eval_holdout10_intention_t01.py --device cuda --mode eval
```

PCA-8 E100 uses nested prefixes E10 ⊂ E50 ⊂ E100, acquisition seed 0, and the published per-task m300 pools. Online insertion is off. The E50 jsonl is reused.

The reduced-step pilot is not a PCA-8 run. Its 1,600 rollouts are already under `results/diffusion_steps/pilot/`. Do not describe the unrun 28,000-rollout study as finished.

## What not to run for the paper default

Do not retrain PCA or any compressor. Do not launch the original 50-task shared-memory benchmark as a headline eval. Do not treat `general_last_h_ema.pt` (40-task holdout compressor) as the default retrieval encoder.
