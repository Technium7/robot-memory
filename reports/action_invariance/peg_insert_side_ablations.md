# Action-invariance ablations on peg-insert-side-v3

**Setting.** Last-H compressor (VLM prefix output, one hidden layer), trained on peg-insert-side-v3 with each
action-distance objective. Memory bank: the same 50 episodes for every arm. Steering: `last_h`, top-1, beta 1,
sqrt schedule (config preset). Online: the same 100 `online_eval` episodes (same seeds) for every arm, so all
comparisons are paired.

| Arm | Objective | Run folder |
|---|---|---|
| Plain | no invariance | `results/action_invariance/peg_plain_last_h` |
| Path-invariant | relative path, table-plane rotation, DTW (time warping) | `results/action_invariance/peg_path_invariant_last_h` |
| cMass, scale-invariant | cMass AAL signature, XY rotation-invariant, scale normalized (default) | `results/action_invariance/peg_cmass_scale_invariant_last_h` |
| cMass, keep scale | same, with `--cmass-keep-scale` | `results/action_invariance/peg_cmass_keep_scale_last_h` |

## Online success (100 paired episodes)

| Arm | Success | 95% interval | vs base: only arm / only base succeeds | p (McNemar) |
|---|---:|---|---:|---:|
| Base (no steering) | 0.32 | 0.24–0.42 | — | — |
| Plain | 0.36 | 0.27–0.46 | 25 / 21 | 0.66 |
| **cMass, scale-invariant** | **0.49** | 0.39–0.59 | **32 / 15** | **0.019** |
| cMass, keep scale | 0.29 | 0.21–0.39 | 15 / 18 | 0.73 |
| Path-invariant | 0.20 | 0.13–0.29 | 10 / 22 | 0.050 |

Head-to-head (only first arm / only second arm succeeds):

| Comparison | Discordant | p |
|---|---:|---:|
| cMass scale-invariant vs cMass keep scale | 34 / 14 | 0.006 |
| cMass scale-invariant vs plain | 30 / 17 | 0.08 |
| Path-invariant vs plain | 11 / 27 | 0.014 |

## Offline retrieval (m50, 948 queries)

| Arm | Retrieval DTW (lower is better) | Recall@1 | Recall@5 |
|---|---:|---:|---:|
| Plain | 0.366 | 0.146 | 0.364 |
| Path-invariant | 0.480 | 0.105 | 0.297 |
| cMass, scale-invariant | 0.449 | 0.159 | 0.354 |
| cMass, keep scale | 0.348 | 0.135 | 0.340 |

## Takeaways

1. **Scale invariance is what makes cMass work.** Scale-invariant cMass is the only arm that beats no steering
   (0.32 → 0.49). Keeping scale removes the gain entirely (0.29), and the paired difference is significant.
2. **Path invariance with time warping hurts:** below both plain and base.
3. **Offline retrieval DTW does not predict online success.** Keep-scale has the best DTW and scale-invariant one of
   the worst, yet online the order is reversed. Only recall@1 ranks scale-invariant first.
4. Caveats: one task, 100 episodes (intervals about ±0.1). Rotation invariance is not isolated: both cMass arms are
   rotation-invariant.

## Reproduce

Run from the repo root with `ROBOT_MEMORY_MANIFEST_ONLY=1` if raw episode files are not present locally (features
and manifest are enough). For each `RUN` / `CKPT` pair above (`last_h_plain`, `last_h_path_invariant`,
`last_h_cmass_invariant`, `last_h_cmass_keep_scale`):

```bash
TASK=peg-insert-side-v3; DATASET=data/tasks/$TASK; CONFIG=configs/kv_compressor.yaml
python scripts/build_kv_memory_banks.py --config $CONFIG --dataset $DATASET --run $RUN --feature-dir features_last_h \
  --encoder last_h --checkpoint-name $CKPT --bank-name $CKPT --sizes 50 --device cuda
python scripts/eval_multitask_retrieval.py --dataset $DATASET --checkpoint $RUN/checkpoints/$CKPT.pt \
  --bank $RUN/banks/$CKPT/m50.npz --feature-dir features_last_h --device cuda --output $RUN/retrieval/m50.json
python scripts/eval_kv_steering.py --config $CONFIG --task $TASK --dataset $DATASET --checkpoint $RUN/checkpoints/$CKPT.pt \
  --bank $RUN/banks/$CKPT/m50.npz --run $RUN --methods last_h --memory-sizes 50 --result-dir $RUN/online \
  --device cuda --example-videos 0 --resume-episodes
```

Base was run once (`--methods base`) into `peg_cmass_scale_invariant_last_h/online/base.jsonl`.
