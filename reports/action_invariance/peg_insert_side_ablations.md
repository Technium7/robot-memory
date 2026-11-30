# Action-invariance ablations on peg-insert-side-v3 and peg-unplug-side-v3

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

## Second task: peg-unplug-side-v3

Same four objectives, trained from scratch on peg-unplug-side-v3 with the same settings. Run folders are
`results/action_invariance/peg_unplug_<arm>_last_h`. Base reuses the 100 unsteered episodes in
`results/general_task_benchmark/online/peg-unplug-side-v3/base.jsonl`, which have the same episode ids and noise
seeds.

| Arm | Success | 95% interval | vs base: only arm / only base succeeds | p (McNemar) |
|---|---:|---|---:|---:|
| Base (no steering) | 0.42 | 0.33–0.52 | — | — |
| Plain | **0.70** | 0.60–0.78 | 39 / 11 | < 0.001 |
| **cMass, scale-invariant** | **0.70** | 0.60–0.78 | 37 / 9 | < 0.001 |
| cMass, keep scale | 0.68 | 0.58–0.76 | 36 / 10 | < 0.001 |
| Path-invariant | 0.00 | 0.00–0.04 | 0 / 42 | < 0.001 |

| Comparison | Discordant | p |
|---|---:|---:|
| cMass scale-invariant vs plain | 13 / 13 | 1.0 |
| cMass scale-invariant vs cMass keep scale | 13 / 11 | 0.84 |

Offline retrieval (m50): DTW 0.053 / 0.060 / 0.055 / 0.079 and recall@1 0.240 / 0.222 / 0.231 / 0.175 for plain /
cMass scale-invariant / cMass keep scale / path-invariant.

- **Every trained arm helps a lot here** (0.42 → 0.68–0.70), and the invariances make no difference. Unplug-side
  windows are easy to retrieve (DTW about 0.05 vs 0.35–0.48 on insert-side), so plain retrieval already finds good
  memories and there is nothing left for invariance to fix.
- **Path-invariant failed to train on this task.** Its best validation epoch was 0, so the saved checkpoint is the
  initial model, including an untrained rotation head that rotates every retrieved memory before steering. The arm
  barely reaches the plug (mean max reward 0.05 vs 4.2 for plain). Treat 0.00 as a training failure, not a verdict
  on path invariance. The insert-side path-invariant run trained normally (best epoch 36).

## Across both tasks

1. Scale-invariant cMass is never worse than plain: +0.13 on insert-side (p = 0.08), equal on unplug-side.
2. Scale invariance matters where retrieval is hard (insert-side, p = 0.006 vs keep scale) and not where it is easy.
3. Path invariance is below plain on insert-side and did not train on unplug-side.

## Why path invariance fails, and what to run next

The path-invariant objective trains a rotation head next to the compressor. At steering time the head rotates each
retrieved memory by a predicted table-plane angle. Two problems:

- **Checkpoint selection uses the rotated memory.** The best epoch is picked by `val_transformed_dtw`, the DTW after
  the head rotates the retrieved chunk. Rotated memories match far worse than unrotated ones (unplug-side 0.36–0.41 vs
  0.08 plain; insert-side 0.49–0.76 vs 0.33–0.40) and get worse as training goes on. On unplug-side epoch 0 was never
  beaten, even though the embedding itself kept improving (recall@1 0.10 → 0.12).
- **The head regresses one angle for a multimodal target.** The best alignment angle comes from 8 discrete angles and
  is usually 0 but sometimes 180°. Squared wrapped-angle regression averages these into in-between angles. Within one
  task the memories are already in the right frame, so any nonzero rotation steers the robot the wrong way. This may
  also be why path-invariant came last on insert-side.

## Retrieval-only path invariance

`--path-no-transform` trains the embedding with the path-invariant DTW and drops the rotation head, so steering uses
the stored chunk and checkpoint selection uses plain validation DTW. Scales stay at 1. Both tasks were trained from
scratch. Run folders are `results/action_invariance/<task>_path_no_transform`.

| Task | Arm | Best val DTW (epoch) | Retrieval DTW | Recall@1 | Recall@5 | Online success |
|---|---|---:|---:|---:|---:|---:|
| peg-insert-side-v3 | no-transform | 0.309 (21) | 0.418 | 0.085 | 0.305 | 0.26 (26/100) |
| peg-insert-side-v3 | with-transform | 0.356 (36) | 0.480 | 0.105 | 0.297 | 0.20 |
| peg-insert-side-v3 | plain | 0.252 (50) | 0.366 | 0.146 | 0.364 | 0.36 |
| peg-unplug-side-v3 | no-transform | 0.061 (63) | 0.058 | 0.217 | 0.387 | 0.71 (71/100) |
| peg-unplug-side-v3 | with-transform | 0.361 (0) | 0.079 | 0.175 | 0.330 | 0.00 |
| peg-unplug-side-v3 | plain | 0.058 (42) | 0.053 | 0.240 | 0.411 | 0.70 |

Dropping the rotation head is the whole gain on unplug-side: the with-transform checkpoint never left epoch 0, while
retrieval-only trains normally and matches plain (0.71 vs 0.70). On insert-side the move is smaller (0.20 → 0.26) and
still below plain (0.36). Path-invariant retrieval without a transform head does not beat plain retrieval there.

**Still open:**

1. **If the rotation head is kept:** select checkpoints on untransformed DTW or recall, and predict the angle as a
   classification over the 8 candidate angles instead of a regression.
2. **Isolate rotation invariance.** Both cMass arms are rotation-invariant, so its effect is not measured on its own.
   Add a cMass arm without rotation normalization.
3. **More tasks.** Scale invariance only helped where retrieval is hard (insert-side DTW about 0.4 vs unplug-side
   0.05). Test on other tasks with high retrieval DTW to confirm.

## Reproduce

Run from the repo root with `ROBOT_MEMORY_MANIFEST_ONLY=1` if raw episode files are not present locally (features
and manifest are enough). For each `RUN` / `CKPT` pair above (`last_h_plain`, `last_h_path_invariant`,
`last_h_cmass_invariant`, `last_h_cmass_keep_scale`), and for the retrieval-only runs
(`peg-insert-side-v3_path_no_transform` and `peg-unplug-side-v3_path_no_transform`, checkpoint
`last_h_path_invariant_notransform`, trained with `--path-invariant --path-no-transform`):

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

The reranking and analytical-rotation follow-up (`08c5736`) is in `rerank_rotation.md`.
