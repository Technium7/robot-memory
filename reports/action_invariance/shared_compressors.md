# Shared compressors for the cMass ablation

Six compressors trained on all Meta-World tasks with one shared model each, so plain DTW and the two cMass variants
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
| `compressor_cmass_si_ema_v2/checkpoints/general_last_h_cmass_si_ema_v2.pt` | cMass, scale-invariant | yes (momentum 0.99) | 50 | 37 | 0.113† | 1.134 |

\*Each arm is selected by its own distance, so the validation numbers are not comparable across arms.
†v2 uses a larger validation set (128 query × 512 reference windows per task) and a 5-epoch moving average, so its number is not comparable to the v1 row either.

The non-EMA runs leave out push-wall (its features were missing locally when they ran). The EMA runs include it and
match Xing's EMA compressor (`compressor_ema`, 50 tasks, best epoch 87), so for an EMA comparison his checkpoint is
the plain-DTW arm.

## Online results (EMA arms)

Shared 50-episode bank for the 35 evaluation tasks (own task included), top-1 retrieval, flow weight 1,
`p = clip(r / b, 0.05, 4)`, 100 `online_eval` episodes per task (3,500 paired episodes). Default, keep-scale and
scale-invariant v1 are from `scripts/compare_cmass_ema.py`; v2 uses the same protocol through
`scripts/compare_cmass_si_v2.py`. Per-episode results are in `results/general_task_benchmark/cmass_ema_compare/`.

| Arm | Success | vs default EMA (only arm / only default) | p |
|---|---:|---|---:|
| Default EMA (Xing's `compressor_ema`, plain DTW) | 0.559 | | |
| cMass keep-scale EMA | 0.553 | 344 / 364 | 0.48 |
| cMass scale-invariant EMA v1 (epoch 5) | 0.520 | 356 / 493 | 3e-6 |
| cMass scale-invariant EMA v2 (epoch 37) | 0.522 | 365 / 494 | 1e-5 |

- **Keep-scale ties plain DTW.** Its embedding separates tasks almost exactly like Xing's EMA compressor, so it
  likely retrieves much the same memories.
- **Scale-invariant loses about 4 points, and retraining did not change that.** v2 separates tasks where v1 did not,
  yet v2 vs v1 is 437 / 429 episodes (p = 0.81). The loss comes from the scale-invariant distance itself, not from
  undertraining: memories that match in shape but not in size get retrieved.
- With the task's own memory in the bank, cMass offers no gain over plain DTW.

## Notes

- **`cmass_si_ema_v2` is the properly trained scale-invariant EMA arm** (same online result as v1, see above). v1 (`cmass_si_ema`) is undertrained: its validation
  distance is noisy (±0.005 between epochs), so selection picked epoch 5, before EMA centering had separated tasks
  (median cosine between windows of different tasks 0.73). v2 retrains it with less noisy selection: 128 query × 512
  reference validation windows per task, a 5-epoch moving average, patience 30, and no early stop before epoch 40.
  Its best epoch is 37, and tasks now separate: same task 0.90, different tasks 0.22 (keep-scale EMA 0.86 / 0.05,
  Xing's EMA 0.83 / 0.05).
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
python scripts/train_general_compressor.py --name cmass_si_ema_v2 --cmass-invariant --ema-centered --device cuda \
  --validation-queries 128 --validation-references 512 --patience 30 --min-epochs 40 --selection-window 5
```

Training writes `checkpoints/<name>.resume.pt` after every epoch. `--resume` continues a stopped run, and
`--resume --max-epochs N` extends a finished one with a fresh patience window.
