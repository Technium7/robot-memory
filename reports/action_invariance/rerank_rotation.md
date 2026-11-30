# cMass reranking and analytical rotation on peg-insert-side-v3

This tests the two ideas added in `08c5736`:

- **Reranking:** take the cosine top-K memories and re-pick by cMass trajectory distance to the unsteered plan over the first 16 steps.
- **Rotation:** rotate the chosen memory by the least-squares yaw that fits it to the unsteered plan (`fit_planar_rotation`).

## Setup

- Compressor and bank: the scale-invariant cMass run from `peg_insert_side_ablations.md` (checkpoint `last_h_cmass_invariant`, m50).
- Steering: `last_h`, beta 1, the config's sqrt schedule.
- Episodes: the same 100 `online_eval` episodes as every earlier arm, so all comparisons are paired.
- Rerank flags: `--rerank-cmass-weight 1 --rerank-horizon 16`, with raw and cMass scales left at their defaults.

| Arm | What it does | Flags |
|---|---|---|
| (a) rerank only | top-5 cMass rerank, stored chunk steered unrotated | `--rerank-k 5` plus a local `--rerank-no-rotation` switch (see note) |
| (b) rerank + rotation | top-5 cMass rerank, chunk rotated by the fitted yaw | `--rerank-k 5` |
| (c) rotation only | top-1 (no rerank), chunk rotated by the fitted yaw | `--rerank-k 1` |

Note on (a): the branch always rotates when reranking. For (a) we ran with a small local switch, not pushed, that skips `apply_padded_prior` and steers with the stored chunk. Everything else is identical to (b).

## Online success (100 paired episodes)

| Arm | Success | 95% interval | vs base: only arm / only base | p | vs cMass: only arm / only cMass | p |
|---|---:|---|---:|---:|---:|---:|
| Base | 0.32 | 0.24–0.42 | | | | |
| Plain (earlier) | 0.36 | 0.27–0.46 | 25 / 21 | 0.66 | | |
| **cMass, scale-invariant (earlier)** | **0.49** | 0.39–0.59 | 32 / 15 | 0.019 | | |
| (a) rerank only | 0.35 | 0.26–0.45 | 22 / 19 | 0.76 | 11 / 25 | **0.029** |
| (b) rerank + rotation | 0.28 | 0.20–0.37 | 16 / 20 | 0.62 | 12 / 33 | **0.002** |
| (c) rotation only | 0.23 | 0.16–0.32 | 11 / 20 | 0.15 | 7 / 33 | **< 0.001** |

Isolating each idea (McNemar, exact):

| Comparison | Isolates | Only first / only second | p |
|---|---|---:|---:|
| (a) vs (b) | rotation, given rerank | 20 / 13 | 0.30 |
| (b) vs (c) | rerank, given rotation | 17 / 12 | 0.46 |
| (c) vs cMass | rotation, no rerank | 7 / 33 | < 0.001 |
| (a) vs cMass | rerank, no rotation | 11 / 25 | 0.029 |

## What worked and what didn't

1. **Rotation hurts.** Added on its own to cMass top-1, it drops success from 0.49 to 0.23, below base. Within one task the demos are already in the robot's frame, so a fitted yaw mostly adds error.
2. **Reranking against the unsteered plan doesn't help either.** Re-picking among cMass's top 5 loses most of cMass's gain (0.49 → 0.35, about plain level). The unsteered plan fails about 68% of the time on this task, so matching memories to it pulls retrieval toward the plan we are trying to correct.
3. **Plain cMass top-1 retrieval is still the best arm on this task.**

## Agreement with Xing's runs

| Question | Xing's result | Ours | Agree? |
|---|---|---|---|
| Does rotating retrieved memories help? | Path-invariant with the rotation head 0.20 (insert) and 0.00 (unplug). Removing the head brings it back to plain: 0.26 insert, 0.71 unplug (`6a5b2bd`). | Analytical yaw rotation: 0.28 and 0.23, both below cMass. | **Yes.** Learned and analytical rotation both hurt. |
| Does scale-invariant cMass generalize to the shared 35-task bank? | 0.520 vs 0.559 default (`cmass_ema_compare.md`). | Retrained v2: 0.522 vs 0.559 (`shared_compressors.md`). | **Yes.** Same loss of about 4 points. |
| Does reranking memories against the policy's plan help at full memory weight? | Direction reranking at weight 1, replan 20, prefix 5 (8 tasks × 30): 54.2% vs 50.4% unsteered, 38 / 29, p = 0.33 (`bounded_steering.md`, cross-task-residual-memory). | cMass rerank at weight 1, full chunk: 0.35 vs 0.32, 22 / 19, p = 0.76. | **Yes.** Neither is distinguishable from base at full weight. |
| Does it help when steering is gentle? | Yes: weight 0.5 gives 56.2%, 27 / 13, p = 0.038. | Not tested. | Open. |

So every overlapping measurement agrees. The one combination nobody has run is cMass reranking under Xing's gentle schedule (prefix 5, weight 0.5, replan 20). That is the fair last test for the reranking idea: about 2.5 h on one GPU.

## Files

The per-episode results are in `results/action_invariance/peg_cmass_scale_invariant_last_h/online/`:

```
last_h_m50_rerank_norot_k5_h16_w1_r1_c1_scaleinv.{json,jsonl}   (a)
last_h_m50_rerank_yaw_k5_h16_w1_r1_c1_scaleinv.{json,jsonl}     (b)
last_h_m50_rerank_yaw_k1_h16_w1_r1_c1_scaleinv.{json,jsonl}     (c)
```

Reproduce (b) and (c) from the repo root:

```bash
RUN=results/action_invariance/peg_cmass_scale_invariant_last_h
python scripts/eval_kv_steering.py --config configs/kv_compressor.yaml --task peg-insert-side-v3 \
  --dataset data/tasks/peg-insert-side-v3 --checkpoint $RUN/checkpoints/last_h_cmass_invariant.pt \
  --bank $RUN/banks/last_h_cmass_invariant/m50.npz --run $RUN --methods last_h --memory-sizes 50 \
  --result-dir $RUN/online --device cuda --example-videos 0 --resume-episodes \
  --rerank-cmass-weight 1 --rerank-horizon 16 --rerank-k 5   # --rerank-k 1 for (c)
```
