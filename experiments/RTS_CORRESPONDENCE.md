# Retrieve-then-Steer correspondence

Audit of the SmolVLA adapter in this repository against the paper and the official release. No calibration rollouts and no new evaluations were run for this note. The method code was not changed.

`docs/publication-experiments.md` is a byte copy of the publication spec.

## Sources

| Source | What was read |
|---|---|
| Paper | arXiv 2605.10094v1, HTML at `https://arxiv.org/html/2605.10094v1`. Sections 4.2–4.3 and Appendix E. |
| Official repo | `https://github.com/ZJC25127/Retrieve-then-Steer`, commit `c65a25f8fdb65345742d657356f60894eaf425da`. That is the commit named in `src/robot_memory/retrieve_then_steer.py`. |
| Official retrieval | `experiments/scripts/memory_policy.py` at that commit: `DEFAULT_CONFIG`, `visual_key`, `dtw_consistency`, `adaptive_t0`, `SuccessfulMemory.retrieve`, `MemoryAdapter.sample`, `sample_actions`. |
| Released LIBERO config | `experiments/resources/memory_configs/pi05_memory_dtw.json` at that commit. |
| VLAC path | `experiments/vlac/README.md` and `licenses/VLAC.txt` at that commit. |
| This repo | `src/robot_memory/retrieve_then_steer.py`, `src/robot_memory/rts_steering.py`, `scripts/eval_holdout10_retrieve_then_steer.py`. SmolVLA flow is `FlowConvention.NOISE_AT_ONE` in `third_party/lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py` and `euler_integrate` in `lerobot/policies/common/flow_matching.py`. |

The published holdout run is protocol `holdout10-retrieve-then-steer`, label “RtS-adapted (PCA-8, fixed guidance)”. Its own provenance file already says it is not a reproduction of the published system. Logged ten-task macro 0.652. That run is left as it is.

## License

The official repository `LICENSE` is the Apache License 2.0. `NOTICE` says the retrieval and sampling code builds on OpenPI, also Apache-2.0, and that LIBERO and VLAC notices are kept under `licenses/`. `licenses/VLAC.txt` is the MIT license, copyright Shanghai AI Lab, VLAC Team. VLAC source in the official tree is commit `0f302d020555e320347c55b09431afe17ef5cdd4` of InternRobotics/VLAC. The critic weights are a separate download (`InternRobotics/VLAC-8b`) and are not in this repository.

`dtw_consistency`, `retrieval_confidence`, and `adaptive_t0` in `src/robot_memory/retrieve_then_steer.py` follow the official functions. The file names the upstream repository and commit. It does not carry the Apache-2.0 notice or a statement that the file was changed. Apache-2.0 redistribution asks for the license, a change notice, and retained attribution. This audit does not edit that file. A later change that keeps distributing the port should add the notice. VLAC itself was not copied.

## Three official configurations, plus ours

The paper, the code default, and the released LIBERO json are not the same settings. The SmolVLA holdout run is a fourth setting.

| Knob | Paper | `DEFAULT_CONFIG` | `pi05_memory_dtw.json` | Holdout adapter `HOLDOUT_RTS` |
|---|---|---|---|---|
| Top-k | 10 | 10 | 10 | 10 |
| Similarity threshold | 0.9992 | 0.9991 | 0.9992 | none |
| Softmax temperature τ | 0.05 | 0.05 | 0.0002 | 0.05 |
| DTW filter | on, in the method | off | on | on |
| DTW drop fraction | not numeric in the main text | 0.5 | 0.3 | 0.5 |
| Phase filter | not in the main retrieval equations | on, window 10 | off | flag is false, and the adapter does not implement it |
| Adaptive t0 | on | on | on | off |
| t_min | symbol only | 0.75 | 0.42 | unused |
| t_max | 1 in equation 9 | 1.0 | 1.0 | unused |
| Fixed t0 | unused when adaptive | 0.75 | 0.85 | 0.6 |
| Sampler steps | not fixed in the text | 10 | 8 | 10 |
| Fallback if t0 ≥ 0.98 | fall back to the original sampler | implemented | implemented | not implemented |
| Memory admission | VLAC progress peak, η = 0.95 | whole episode if `success` is true | same code path | fixed expert bank, no writer |
| Keys | visual tokens from the frozen VLA | SigLIP / PaliGemma image tokens, 2×2 pool | `feature_layer: projected` | pooled VLM prefix, then PCA-8 |
| Rotation aggregate | geodesic mean on SO(3) | on when the action is at least 7-D | `so3` | off; Meta-World actions are 4-D |
| Replan | LIBERO client logs `replan_steps=5` | 5 in the logged parameters | 5 | 20, matching this repo’s eval |

`RTS-Published` in the spec should start from `pi05_memory_dtw.json` where the architecture allows it, and should say where it had to follow `DEFAULT_CONFIG` or the paper instead. The holdout adapter is neither of those.

## Component correspondence

### Visual features and normalization

Official `visual_key` encodes the real cameras with `PaliGemma.img`. The default layer is the projected patch tokens. A square grid is pooled 2×2 by mean (or resized if the side is not divisible by the pool). Views are concatenated. Per-view L2 is off unless `view_normalize` is set. A wrist view can be scaled by `wrist_weight` (default 1). Optional proprioception is clipped to [−3, 3], scaled, and concatenated. On insert, each key is L2-normalized. At query time the key is L2-normalized again before the dot product.

Ours runs `pooled_prefix_output`: masked mean of the SmolVLA VLM prefix residual after the final RMSNorm, 960-D, then the frozen PCA-8 map and L2 normalization (`apply_pca`). One Meta-World camera, not a multi-view SigLIP grid. No wrist scaling and no state concatenation. Cosine is the same operation. The vectors are not the official keys, so a threshold of 0.9992 does not mean the same thing.

### Cosine retrieval and top-k

Both sides rank by cosine and keep the top k, with k = 10 in every official default and in the holdout run. Official `retrieve` uses `argpartition` then a sort of those k. Ours uses a full `argsort`. The kept set is the same. Order among exact ties can differ.

### Similarity threshold

Official `retrieve` drops candidates with cosine below `threshold`. If none remain, `MemoryAdapter.sample` does not build a prior (`reason = below_threshold`) and the call uses the original sampler. `retrieve_shortlist` in our file implements that gate. `plan_elite_action` and `RetrieveThenSteerAdapter` do not call it. The holdout config sets `threshold` to null. Every replan injects a prior.

### Pairwise DTW

The recurrence matches. Both use Euclidean local cost, unrestricted monotone paths, both endpoints, median distance to the other candidates, and a similarity tie-break via `lexsort((-similarities, scores))`. The fraction kept is `ceil(count * (1 - drop_fraction))`, at least one, and only when the shortlist is at least `dtw_min_candidates` (3). Official DTW uses the first 7 action dimensions (LIBERO padding stripped). Ours uses the first 4 (`n_action`), the Meta-World xyz and gripper. The paper’s method includes DTW. `DEFAULT_CONFIG` leaves `dtw_filter` false. The released json turns it on and drops 30 percent, not 50. The holdout run turns it on and drops 50 percent.

### Elite aggregation

Equation 4 is a max-shifted softmax. Official code uses that weight, then `aggregate_actions`. If the chunk is at least 7-D and more than one candidate survives, positions and gripper stay linear and dimensions 3:6 are a geodesic SO(3) mean. Ours always uses the linear weighted sum. SmolVLA Meta-World chunks are 4-D, so the SO(3) branch would not run on these actions even in the official function (`actions.shape[-1] < 7` returns the linear mean). The omission is the right one for this action space. It would matter on a 7-D pose action.

Temperature: paper and `DEFAULT_CONFIG` use τ = 0.05. The released json uses τ = 0.0002, which is nearly a hard max. The holdout run uses 0.05.

### Confidence-adaptive initialization

Paper equation 6: `x_t0 = (1 - t0) * a_elite + t0 * ε`. Our `mix_start_state` is that formula. Official `MemoryAdapter.sample` writes `t0 * eps + (1 - t0) * prior`. Same expression.

Paper equation 9: `t0 = t_min + (1 - t_min) * σ(-γ c)`, with `c = α * s_tilde - β * σ_DTW`. The code uses `t_min + (t_max - t_min) / (1 + exp(γ c))`. Those agree when `t_max` is 1, which it is in both official configs. `s_tilde` is the clipped `(statistic - s_ref) / s_scale` with clip ±5. The statistic is the mean similarity unless `t0_stat` is `max`. Our `adaptive_t0` and `retrieval_confidence` follow that code. The holdout adapter never calls them. It passes a constant `t0 = 0.6` into `mix_start_state`.

A smaller t0 is stronger guidance in both the paper and the code. The holdout value 0.6 is stronger than the code-default floor 0.75 and weaker than the released floor 0.42.

### Flow time, direction, and remaining steps

The paper integrates from t = 1 (noise) to t = 0 (action). Equation 10 is `x_{t-Δt} = x_t - Δt * v`, with Δt positive.

Official `sample_actions` sets `dt = -1/num_steps`, starts at `start_time`, and updates `x_t + dt * velocity` while `time >= -dt/2` (unless `exact_endpoint`, which stops at `time > 1e-6`). The released json leaves `exact_endpoint` false.

SmolVLA trains with `FlowConvention.NOISE_AT_ONE`: `x_t = t * noise + (1 - t) * actions` and velocity target `noise - actions`. `euler_integrate` uses `dt = -1/num_steps` and starts at time 1. That is the same direction as π0 in the official file: noise at t = 1, action at t = 0, step `x + dt * v` with negative dt. Some other policies in this LeRobot tree use `NOISE_AT_ZERO`. SmolVLA does not. The adapter’s `integrate_from_start_time` copies the official loop, including the `-dt/2` stop, and calls SmolVLA `denoise_step` with that time. The sign is consistent. It is not a reversed SmolVLA schedule.

Remaining denoiser calls are the number of Euler steps from t0 down to the stop, not `round(t0 * num_steps)` by a separate rule. With `num_steps = 10` and `dt = -0.1`, t0 = 0.6 takes 6 calls, t0 = 0.75 takes 8, and t0 = 1 takes 10. The released config uses 8 steps in the full sampler, so the same t0 does not land on the same grid as a 10-step SmolVLA. The spec allows RTS its native schedule and asks for the eval count to be reported. The holdout run forced 10, which matches SmolVLA’s `num_steps` and the code default, not the released json’s 8.

### Fallback

Official injection happens only when the memory is non-empty, the caller did not pass noise, at least one candidate survives the threshold and DTW, and `adaptive_t0` returns a value strictly below 0.98. Otherwise the original sampler runs from t = 1. The holdout adapter always mixes a prior at t0 = 0.6. An empty shortlist raises. There is no rejection path and no logged rejection rate.

### Memory, and the absence of VLAC

The paper’s memory is online. A VLAC critic scores frame pairs against one reference video per task. The episode is kept if the maximum accumulated progress is at least η = 0.95, and only the prefix up to the progress peak is stored. The official non-VLAC server does something weaker: `finish(success)` stores every chunk buffered during the episode when the environment says success, and stores nothing otherwise. It does not cut at a progress peak. The VLAC evaluator is a separate entry point (`experiments/vlac/scripts`, or `run_libero.py --method vlac`) and needs the VLAC-8B checkpoint on a second process.

This repository does not run VLAC. The holdout RTS banks are nested seed-0 expert demonstrations, E50, frozen during eval. Environment success is not consulted at retrieval time. The finished ten-task continual run is a different method: it inserts environment-verified successes into our steering memory. It is not an RTS memory, and this audit does not rerun it. A later online RTS comparison has to say which admission rule it uses. Environment success is not VLAC progress calibration.

### What the holdout run actually did

`scripts/eval_holdout10_retrieve_then_steer.py` builds PCA-8 E50 banks with the same nested seed-0 draw as our method, installs `RetrieveThenSteerAdapter`, and rolls out the published 100-episode online-eval lists. Replan is 20. Chunk is 50. The steering mask, velocity guidance, and intention rerank stay off. That is the right shape for an initialization-only baseline, and it is not `RTS-Published` or `RTS-Calibrated`.

## What a closer port still cannot match

SmolVLA is not π0.5. The camera and the token pooling differ, so official cosine thresholds should be treated as a starting point and then calibrated, which is what the spec’s RTS-Calibrated arm is for. Meta-World actions have no SO(3) block. The comparison protocol in the spec fixes replan at 20 executed actions for every method, including RTS, so a faithful comparison will not use the official replan of 5. Those are documented limits, not silent deletions.

## GPU-hours for steps 2–7

No step 2–7 job was started. The hours below use wall times already measured on this machine. Holdout-10 unsteered episodes average 2.627 s (`sync20_mask25/*/base_a20.jsonl`, 1,000 episodes). The other 25 tasks average 3.352 s, from the 35-task mean 3.145 s on 3,500 episodes after removing those 1,000. Continual acquisition averages 2.815 s (1,685 attempts). One SmolVLA plan in the PCA-8 E50 logs is about 0.118 s. RTS with a shorter flow does not get a discount: the simulator dominates an episode, and the estimate uses the unsteered episode time.

Reusable and therefore not counted: the ten-task unsteered logs, and PCA-8 E50 (`holdout10_representation_ablation/eval/pca8/n50`, ten jsonl files). There is no PCA-8 eval jsonl for n = 1, 5, or 10. The existing RtS-adapted 0.652 run is not reused as RTS-Published or RTS-Calibrated.

| Step | What is counted | Episodes or plans | GPU-hours |
|---|---|---:|---:|
| 2. RTS calibration | 25 non-holdout tasks, 30 episodes, 11 staged configs | 8,250 | 7.7 |
| 3. Ten-task fixed memory, E50 | 4 new methods × 10 × 100. Base and Ours-PCA8 reused | 4,000 | 2.9 |
| 3. Low memory | sizes 1, 5, 10 × 3 seeds × 5 memory methods × 10 × 100 | 45,000 | 32.8 |
| 4. Perturbation checks | a few paired renders through the policy camera | — | 0.1 |
| 5. Sensitivity | 10 tasks × 200 frames × 10 conditions × 3 representations, one plan each | 60,000 plans | 2.0 |
| 6. 30-episode screen | 5 tasks × 6 conditions × 4 methods × 30 | 3,600 | 2.6 |
| 7. Online, object color | PCA-8, 3 colors, 5 tasks, 3 seeds, 30-episode checkpoints; plus one 960-D frozen-vs-continual color | see below | 34.7 |
| **Steps 2–7** | | | **82.8** |

Step 2 is staged, not a Cartesian product. The 11 configs are: the released json once; three extra thresholds (off, 0.99, 0.9995) around the released 0.9992; top-k 5 and 20; DTW off and drop 0.5; fixed t0 at 0.5, 0.75, and 0.9. Adaptive t0, k = 10, and DTW drop 0.3 stay in the released cell. Each cell is a fresh rollout because the sampler changes. A 100-episode validation pass would multiply step 2 by about 3.

Step 7, per color, PCA-8: three acquiring methods run 100 attempts and six checkpoints (0, 5, 10, 25, 50, 100) of 30 episodes; three frozen methods run one 30-episode eval. That is 4,500 acquisition attempts and 9,450 eval episodes per color, 10.4 hours, times three colors. The 960-D repeat is Ours-Frozen and Ours-Continual on one color, 3.5 hours. Checkpoints are 30 episodes because step 8, not step 7, is the expansion to 100. Frozen methods are not re-evaluated at every budget.

Steps 8–10 are outside this total: the 100-episode expansion, the steering-only ablation, retention, and the 35-task RTS run. The low-memory arm is 32.8 of the 82.8 hours. Dropping it, against the spec’s F4, would leave about 50 hours.
