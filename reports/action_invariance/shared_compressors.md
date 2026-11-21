# Shared compressors for the cMass ablation

Five compressors trained on all Meta-World tasks with one shared model each, so plain DTW and the two cMass variants
can be compared on every task. All use Xing's general-benchmark setup: VLM prefix output (960-D) → LayerNorm → MLP
960 → 256 → 64, hierarchical batches of 4 tasks × 16 windows, the same-task contrastive loss (pairs from different
tasks are masked out), seed 42, `tau_z = 0.2`, `tau_A` = median within-task distance under the arm's own action
distance, 200 `compressor_train` episodes per task, model selection on `compressor_val`.

| Checkpoint | Action distance | EMA centering | Tasks | Best epoch | Val distance* | `tau_A` |
|---|---|---|---:|---:|---:|---:|
| `compressor_plain/checkpoints/general_last_h_plain.pt` | plain DTW | no | 49 | 35 | 0.107 | 0.892 |
| `compressor_cmass_si/checkpoints/general_last_h_cmass_si.pt` | cMass, scale-invariant | no | 49 | 42 | 0.136 | 1.134 |
| `compressor_cmass_ks/checkpoints/general_last_h_cmass_ks.pt` | cMass, keep scale | no | 49 | 75 | 0.111 | 2.556 |
| `compressor_cmass_si_ema/checkpoints/general_last_h_cmass_si_ema.pt` | cMass, scale-invariant | yes (momentum 0.99) | 50 | **5** | 0.143 | 1.134 |
| `compressor_cmass_ks_ema/checkpoints/general_last_h_cmass_ks_ema.pt` | cMass, keep scale | yes (momentum 0.99) | 50 | 80 | 0.111 | 2.556 |

\*Each arm is selected by its own distance, so the validation numbers are not comparable across arms.

The non-EMA runs leave out push-wall (its features were missing locally when they ran). The EMA runs include it and
match Xing's EMA compressor (`compressor_ema`, 50 tasks, best epoch 87), so for an EMA comparison his checkpoint is
the plain-DTW arm.

## Notes

- **cMass scale-invariant EMA is undertrained.** Its validation distance is noisy (±0.005 between epochs) and its best
  epoch is 5. Resuming with fresh patience to epoch 35 found nothing better. At epoch 5 the EMA centering has not yet
  separated tasks: the median cosine between windows of different tasks is 0.73, against 0.05 for cMass keep-scale
  EMA and Xing's EMA. Treat online results for this checkpoint with that in mind.
- cMass keep-scale EMA separates tasks like Xing's EMA (different tasks 0.05, same task 0.86, Xing 0.83).
- Embedding maps: `reports/raw_vs_compressed/task_embedding_map_plain_cmass_ema.png` on the `held-out-experiments`
  branch.

## Loading

```python
from eval_kv_steering import _load_encoder
module = _load_encoder(path.parents[1], "last_h", "cuda", checkpoint_path=path)
```

EMA checkpoints store `ema_mean`; subtract it from normalized embeddings (bank and query) before cosine retrieval,
as with Xing's EMA compressor. Memory banks are not included; re-embed the shared 50-episode bank from
`features_last_h` with any of these checkpoints.

## Reproduce

```bash
export ROBOT_MEMORY_MANIFEST_ONLY=1 PYTHONPATH=$PWD/src PROJECT_ROOT=$PWD
python scripts/train_general_compressor.py --name plain --device cuda
python scripts/train_general_compressor.py --name cmass_si --cmass-invariant --device cuda
python scripts/train_general_compressor.py --name cmass_ks --cmass-invariant --cmass-keep-scale --device cuda
python scripts/train_general_compressor.py --name cmass_si_ema --cmass-invariant --ema-centered --device cuda
python scripts/train_general_compressor.py --name cmass_ks_ema --cmass-invariant --cmass-keep-scale --ema-centered --device cuda
```

Training writes `checkpoints/<name>.resume.pt` after every epoch. `--resume` continues a stopped run, and
`--resume --max-epochs N` extends a finished one with a fresh patience window.
