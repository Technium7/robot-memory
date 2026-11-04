# Trajectory-level geometric correction

The correction head predicts one XYZ translation and one Z rotation from the frozen Last-H embeddings of the current query and the retrieved memory. It does not add that translation to every delta. Meta-World clips each XYZ command to [-1, 1] and moves the mocap by `0.01 m` per unit (`SawyerXYZEnv.action_scale`). The head rotates the cumulative displacement of the chunk and spreads the translation with a smoothstep, then converts the path back into deltas. The gripper is unchanged. Padding that repeats the last action is left alone.

Supervision is the demonstrated end-effector path in `agent_pos.npy`, relative to each window's start. The query future is a training target only. Pairs are the nearest same-task memory from another episode, preferring progress within 0.15 and the same gripper state. The compressor and its EMA mean stay frozen. Bounds are 0.25 m per axis and ±π/2 rad. A saturated bound, a raw command past 12, or a correction that moves the command endpoint by more than 1.5 m falls back to the original chunk. No rollout in this run hit that fallback.

Plots of query, memory, and corrected paths are in `reports/ema_geometric_correction/plots/`.

## Offline alignment

Held-out `compressor_val` pairs. Errors are meters of end-effector displacement. The oracle is a least-squares translation plus a gridded Z rotation on the same pair. It is not used in rollout.

| Head | Path error before | After | Final error before | After | Oracle path error | Mean \|translation\| | Mean \|rotation\| | Commands outside [-1, 1] before → after | Phase mismatch |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| C uncentered, XYZ+Z | 0.0203 | 0.0203 | 0.0342 | 0.0338 | 0.0119 | 0.007 m | 0.023 rad | 0.271 → 0.272 | 0.052 |
| D EMA, XYZ+Z | 0.0200 | 0.0198 | 0.0337 | 0.0333 | 0.0116 | 0.008 m | 0.022 rad | 0.272 → 0.274 | 0.057 |
| E EMA, XYZ only | 0.0200 | 0.0197 | 0.0337 | 0.0332 | 0.0116 | 0.006 m | 0 | 0.272 → 0.272 | 0.057 |
| F EMA, Z only | 0.0200 | 0.0199 | 0.0337 | 0.0335 | 0.0116 | 0 | 0.021 rad | 0.272 → 0.275 | 0.057 |

Every val pair has cosine in [0.95, 1], so there is no cosine bin in which correction quality changes. The oracle removes about 8 mm of the 20 mm path error. The trained heads remove well under 1 mm. Predicted commands stay inside the same clip rate as the original demonstrations. Offline validity passed for all four heads, with no saturated outputs and no fallbacks.

## Online steering

Same 100 peg-insert episodes (`peg-insert-side-v3-000330` through `000429`), the same 200-episode windows, top-1 cosine, `beta = 1`, and `gamma(t) = t^0.5`. A and B are the existing runs. C–F re-embed nothing new: they use the uncentered bank or the EMA bank already built for those compressors. Rescued and lost are against that row's uncorrected compressor.

| Model | Compressor | Correction | Successes | 95% Wilson | Mean steps | Rescued | Lost |
|---|---|---|---:|---|---:|---:|---:|
| A | Uncentered | None | 55/100 | [0.452, 0.644] | 300 | — | — |
| B | EMA | None | 56/100 | [0.462, 0.653] | 296 | — | — |
| C | Uncentered | XYZ + Z | 40/100 | [0.309, 0.498] | 346 | 13 | 28 |
| D | EMA | XYZ + Z | 47/100 | [0.375, 0.567] | 330 | 10 | 19 |
| E | EMA | XYZ only | 56/100 | [0.462, 0.653] | 296 | 8 | 8 |
| F | EMA | Z only | 39/100 | [0.300, 0.488] | 354 | 11 | 28 |

Against the uncentered baseline, D rescues 15 and loses 23. E rescues 14 and loses 13. Mean top-1 cosine stays 0.986–0.988, so retrieval itself does not move. During rollout the heads predict about 3–4 cm of translation when translation is enabled, and 0.07–0.13 rad of rotation when rotation is enabled. Nothing saturates the 0.25 m or π/2 bounds, and nothing falls back.

D succeeds on 10 episodes that B misses: `000341`, `000347`, `000352`, `000358`, `000363`, `000388`, `000395`, `000401`, `000403`, `000418`. It loses 19 that B solves, including `000332`, `000333`, `000337`, `000339`, and 15 others through `000423`. The losses outnumber the rescues.

## Answers

1. Geometric correction does not improve on the EMA baseline of 56/100. XYZ and Z rotation together score 47/100. Translation alone stays at 56/100. Z rotation alone falls to 39/100.

2. The EMA representation is a better input to this head than the uncentered one: 47/100 versus 40/100 under the same architecture and the same pair-sampling procedure. Both are below their own uncorrected compressors. EMA does not make the correction worth using.

3. XYZ translation contributes the success that remains. It matches the uncorrected EMA run. Z rotation accounts for the drop: the rotation-only head is the worst condition, and adding rotation to translation moves 56/100 down to 47/100.

4. It does not close the gap to the same-scene expert. On these peg episodes the scripted expert at `gamma(t) = t^0.5` is 79/100 (`reports/multitask/results.md`). The corrected runs sit at 39–56, at or below the uncorrected memory prior.

5. The remaining gap is not a few centimeters of rigid alignment that this head failed to apply. Offline, an oracle rigid alignment only reduces path error from 2.0 cm to 1.2 cm, and the learned head captures almost none of that. Phase mismatch on the unconstrained neighbor is about 6%. Retrieval cosine is still about 0.99, and the correction does not change which memory is retrieved. The failures that correction adds come from rotating the retrieved action chunk. The failures that remain without correction are the retrieved chunk being the wrong prior for `t^0.5` steering, not a missing rigid transform of the end-effector path.

Joint training of the compressor and this head is not supported. The frozen head does not beat the EMA compressor it conditions on.
