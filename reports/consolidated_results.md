# Consolidated experiments and results

Status as of November 30, 2026. This page is a snapshot of the earlier learned-compressor branches. It is not the paper default.

The paper default is frozen SmolVLA with PCA-8 intention top-3 velocity steering. Numbers, sources, and re-run commands: `reports/FINAL_RESULTS.md`, `reports/REPRODUCIBILITY.md`, `configs/pca8_default.yaml`. Two protocol differences matter if you compare a number on this page with a paper table: this snapshot clips the steering exponent at 2 and often replans every 50 steps; the paper default clips at 4 and replans every 20. The original shared-memory compressor benchmark stays here and is not a headline result.

Each section below names the branch and report that hold the full tables, per-episode logs, and commands.

| Branch | What lives there |
|---|---|
| `general-task-benchmark` | 35-task benchmark, EMA compressor conditions, random-memory control, twin conflict, steering videos |
| `cross-task-residual-memory` | Steering horizon, realistic replan-20 steering, reranking, few-shot and autonomous memory |
| `held-out-experiments` | Held-out borrowing: cross-task and twin-aware keys, VLA-plan rerank, gating, no early steering |
| `raw-prefix-retrieval` | Raw-prefix key, cosine cutoff and direction gate |
| `nidhi-dev` | Action-invariant compressors (cMass, path-invariant), reranking and rotation |

## 1. Setup used by the branches below

**Policy.** SmolVLA (`lerobot/smolvla_metaworld`), frozen throughout. No fine-tuning and no gradient steps at test time.

**Steering.** At each replan, the VLM prefix (960-D, masked-mean pooled) is compressed to a 64-D key and the top-1
memory window is retrieved by cosine. Retrieval uses the shared EMA compressor, `Linear(960, 256) → GELU →
Linear(256, 64)`, trained with a same-task contrastive loss and EMA centering. The flow-matching velocity is then
blended toward the retrieved 50-step action chunk:

```
v = (1 − γ) · v_VLA + γ · v_memory,    γ(t) = β · t^α,    α = clip(r / cosine, 0.05, 2)
```

Here `r` is the task's unsteered success rate (calibration split) and `β` is the memory weight (1 unless stated).

**Memory.** 50 successful scripted demos per task, cut into 50-step action windows (`memory_pool` split). Scenes used
for evaluation (`online_eval`) are never in any bank.

**Metric.** Environment success flag. Results are macro-averaged over tasks, with paired McNemar tests on rescued
vs lost episodes. Every arm uses the same scenes, seeds and flow noise as its baseline.

### Task roster

The tiers were frozen from a two-stage survey of the unsteered VLA, before any steering run. The 15 easy tasks train
the compressor and are not evaluated.

| Tier | Tasks | Unsteered success (replan 50) | Tasks |
|---|---:|---:|---|
| Medium | 16 | 48.9% | hand-insert, plate-slide, stick-push, sweep-into, drawer-open, bin-picking, coffee-push, disassemble, push, sweep, window-open, assembly, door-lock, reach-wall, push-back, push-wall |
| Hard | 13 | 23.7% | box-close, handle-pull, peg-insert-side, stick-pull, basketball, dial-turn, faucet-close, hammer, shelf-place, coffee-pull, peg-unplug-side, pick-place-wall, plate-slide-back |
| Very hard | 6 | 8.8% | handle-pull-side, pick-out-of-hole, soccer, lever-pull, pick-place, reach |
| Easy (training only) | 15 | — | button presses, door open/close/unlock, drawer-close, faucet-open, handle presses, plate-slide sides, window-close |

### Settings

| Setting | Memory available | Replan every | Question |
|---|---|---|---|
| Own task | Shared bank of 50 demos × 35 tasks, own task included | 50 steps | Does a demo of this task help on a new scene? |
| Realistic | Own-task demos; steer only the first 5 of 50 steps at β = 0.5 | 20 steps | Does it survive closed-loop replanning? |
| Held out | Shared bank with the task's own demos removed | 25 or 50 steps | Can memory transfer from other tasks? |

Baselines:

- **Unsteered VLA at the same replan interval.** Replanning alone raises the base: about 32.7% at replan 50, 44.7% at
  replan 25 and 47.9% at replan 20 on the 35 tasks.
- **Random own-task memory.**
- **Other tasks only.**
- **Oracle:** the expert chunk from the live simulator state.

### Choices we varied

| Choice | Options tried | Kept |
|---|---|---|
| Retrieval key | Raw VLM prefix; EMA compressor (same-task loss); cross-task loss; twin-aware batches | EMA (own task); raw prefix or cross-task (held out) |
| Bank size | 50 or 300 demos per task | 50 default; 300 is better |
| Strength α | Constant t^0.5; base rate r; r / cosine | r / cosine, clipped |
| Steered span | Full 50-step chunk; first 5, 10 or 16 steps | First 5 when replanning often |
| Memory weight β | 1, 0.75, 0.5, 0.25 | 0.5 when replanning often |
| Candidate rerank | Top 3 / 5 / 50 by direction agreement with the VLA's own plan | Top 3 (own task), top 5 (held out) |
| Gating | Cosine cutoff; direction gate; no steering in the first 50 steps | All three (held out) |
| Compressor action distance | DTW; cMass (rotation- and scale-invariant); path-invariant with rotation head | Plain DTW |

## 2. Own-task steering (35 tasks × 100 scenes, replan 50)

Source: `general-task-benchmark`, `reports/general_task_benchmark/ema_conditions.md`; per-episode logs in
`results/general_task_benchmark/ema_conditions/`.

| Tier | Unsteered | Steered (default m50) | Gain |
|---|---:|---:|---:|
| Medium (16) | 48.9% | 71.5% | +22.6 |
| Hard (13) | 23.7% | 52.6% | +28.9 |
| Very hard (6) | 8.8% | 21.5% | +12.7 |
| **All 35 (macro)** | **32.7%** | **55.9%** | **+23.2** |

- 1,089 episodes rescued vs 275 lost, out of 3,500 paired (p ≈ 1e-114).
- 24 of 35 tasks are significantly better on their own (p < 0.05). None are significantly worse.
- The largest gains are stick-push (8 → 94), plate-slide-back (13 → 94) and faucet-close (28 → 93).
- The only real drop is reach (29 → 17, p = 0.07).

### Bank and strength variants (same 3,500 episodes)

| Variant | Macro success |
|---|---:|
| 300 demos per task | 63.6% |
| 50 per task (default) | 55.9% |
| Own task only, 50 | 55.4% |
| Constant strength t^0.5 | 51.2% |
| Unsteered | 32.7% |
| Other tasks only (own demos removed) | 13.0% |

With its own demos in the shared bank, retrieval nearly always picks them, so restricting to own task changes nothing.
More demos help.

## 3. Realistic replanning (replan 20)

Source: `cross-task-residual-memory`, `reports/autonomous_continual_learning/expert_vs_autonomous_memory.md`,
`reports/cross_task_residual/steering_horizon.md` and `reports/cross_task_intent_retrieval/bounded_steering.md`.

The setting:

- Own-task memory, picked among the top 3 by five-step direction agreement with the VLA's plan.
- Steer only the first 5 steps of each chunk, at β = 0.5, replanning every 20 steps.
- `online_eval[0:30]`, 3 memory subsets.
- Medium, hard and very-hard tasks only.

| Memory per task | Tasks | Unsteered | Steered | Gain |
|---|---:|---:|---:|---:|
| 1 expert demo | 25 | 33.1% | 49.0% | +15.9 |
| 5 expert demos | 21 | 38.2% | 59.3% | +21.1 |
| 1 own successful rollout | 25 | 33.1% | 47.8% | +14.7 |
| 5 own successful rollouts | 21 | 38.2% | 57.9% | +19.7 |

The VLA's own successful rollouts work nearly as well as expert demos.

**Why steering has to be gentle.** This was measured on 8 development tasks × 30 scenes with memory held out, replan
50:

| Arm | Success |
|---|---:|
| Unsteered | 33.8% |
| Steer the full 50-step chunk | 15.8% |
| Steer the first 10 steps | 47.5% |
| Oracle, full chunk | 29.2% |
| Oracle, first 10 steps | 60.8% |

At replan 20 on the same 8 tasks, direction rerank at β = 1 scores 54.2% vs 50.4% unsteered (p = 0.33). At β = 0.5 it
scores 56.2% (27 rescued / 13 lost, p = 0.04).

## 4. Random-memory control (35 tasks × 50 scenes, replan 50)

Source: `general-task-benchmark`, `reports/general_task_benchmark/random_memory_control.md`.

All arms use the same steering strength and only the task's own demos. Only how the memory is chosen changes.

| Arm | Success | vs unsteered (rescued / lost) |
|---|---:|---|
| Retrieved, learned key | 55.0% | 520 / 140 |
| Unsteered | 33.3% | |
| Random own-task demo at the matched timestep | 24.7% | 204 / 353 (worse, p ≈ 1e-10) |
| Random own-task window | 8.3% | 58 / 495 (worse, p ≈ 1e-87) |

Retrieved vs random at the matched timestep: 616 / 87 (p ≈ 1e-99). The right task and even the right phase are not
enough. The memory has to match this scene, and the learned key is what finds it.

## 5. Held-out transfer (own demos removed)

Sources:

- `held-out-experiments`, `reports/heldout_rerank/README.md`
- `raw-prefix-retrieval`, `reports/raw_vs_compressed/held_out_summary.md`
- `cross-task-residual-memory`, `reports/broad_cross_task_evaluation/benchmark_replan20.md`

**Better keys narrow the loss but do not close it** (35 tasks × 30 scenes, replan 50):

| Arm | Success |
|---|---:|
| Unsteered | 31.8% |
| Same-task EMA key | 12.7% |
| Cross-task key | 18.5% |
| Cross-task key + rerank (top 5 by agreement with the VLA plan) | 21.3% |
| Twin-aware key + rerank | 21.3% |

Each step up is significant (p < 0.01) except the twin-aware key. At replan 20, direction rerank with borrowed memory
scores 49.1% vs 47.9% unsteered (81 / 68, p = 0.33).

**Gating gets above the unsteered VLA** (replan 25, twin-aware key + rerank):

| Arm | Success | vs unsteered |
|---|---:|---|
| Unsteered, replan 25 | 44.7% | |
| Gated (cosine cutoff + direction gate) | 40.5% | 62 / 106, p = 0.001 |
| **Gated + no steering in the first 50 steps** | **46.1%** | **31 / 16, p = 0.04** |

- Only 18% of chunks are steered.
- 552 of the 553 never-steered episodes end exactly as without memory.
- The 50-step cutoff was chosen after seeing the failures. A confirmation on fresh scenes 31–60 is queued.

**Raw-prefix cosine gating** (10 tasks × 30, replan 25):

| Filter | Success |
|---|---:|
| Unsteered | 0.49 |
| Cutoff + direction gate | 0.47 |
| Cutoff only | 0.40 |
| Gate only | 0.38 |
| No filter | 0.26 |

Only both filters together reach the unsteered VLA.

The VLA was trained on all 50 tasks, so "held out" means held out from the memory bank, not from the policy.

## 6. Opposite twins

Sources:

- `general-task-benchmark`, `reports/general_task_benchmark/twin_conflict.md`
- `held-out-experiments`, `reports/heldout_rerank/README.md`

Three pairs share a scene but move in opposite directions: plate-slide and plate-slide-back, coffee-push and
coffee-pull, push and push-back.

| Task (30 scenes) | Unsteered | Normal memory | Both twins | Own-task picks | Wrong twin only |
|---|---:|---:|---:|---:|---:|
| plate-slide | 15 | 30 | 30 | 100% | 10 |
| plate-slide-back | 6 | 28 | 28 | 99% | 0 |
| coffee-push | 20 | 23 | 25 | 89% | 2 |
| coffee-pull | 6 | 9 | 10 | 68% | 1 |
| push | 20 | 24 | 24 | 95% | 9 |
| push-back | 13 | 22 | 20 | 98% | 0 |
| **Total (180)** | **80** | **136** | **137** | | **22** |

- With both twins in the bank, retrieval picks the right one and success matches normal steering.
- With only the wrong twin, success drops from 80 to 22 (p ≈ 7e-13). The memory, not the VLA, sets the direction.
- In the held-out setting the same-task EMA key picks the opposite twin 84–100% of the time. The twin-aware key cuts
  twin borrowing from 45% to 26%, but success does not change.

Seven side-by-side videos (rescues, harms, wrong twin) are in `general-task-benchmark` under `results/videos/`.

## 7. Action-invariant retrieval (peg-insert-side, 100 paired scenes)

Sources:

- `nidhi-dev`, `reports/action_invariance/peg_insert_side_ablations.md` and `rerank_rotation.md`
- `nidhi-dev`, `reports/action_invariance/shared_compressors.md`

| Compressor / arm | Success |
|---|---:|
| Unsteered | 32% |
| Plain DTW | 36% |
| **cMass, scale-invariant** | **49%** (p = 0.02 vs unsteered) |
| cMass, keep scale | 29% |
| Path-invariant + learned rotation | 20% |
| cMass + analytic yaw rotation | 23% |
| cMass + rerank of top 5 (full steering) | 35% |
| cMass + rerank, gentle (prefix 5, β 0.5, replan 20) | 50% |
| cMass top-1, gentle | 50% |

- Scale invariance helps where retrieval is hard, as on peg-insert-side. It does nothing where retrieval is easy:
  peg-unplug-side scores 68–71% in every arm.
- Across 35 tasks with a shared bank, scale-invariant cMass loses about 4 points: 52.0% vs 55.9% (p ≈ 1e-5).
- Rotating retrieved memories hurts every time, whether the rotation is learned or analytic.
- Under gentle steering, rerank and top-1 tie. The replan-20 unsteered baseline for those two arms is still running.

## 8. Negative results

| Tried | Result | Compared with |
|---|---|---|
| Constant strength t^0.5 | 51.2% | 55.9% (strength from base rate) |
| Steering the full chunk | 15.8% | 33.8% unsteered; 47.5% first 10 steps |
| Scaling strength by cosine, no on/off gate (held out) | 14–15% | 41% unsteered |
| Twin-aware key | 21.3%, twin picks halved | 21.3% cross-task key |
| Language verb filter on borrowed tasks | plan agreement 0.73 → 0.50 | unfiltered (offline) |
| Warping memories by object offset | paths 3.8 → 5.5 cm from truth | unwarped (offline) |
| Rotating retrieved memories | 20–28% | 49% cMass |
| Scale-invariant cMass, 35 tasks | 52.0% | 55.9% plain DTW |
| Endpoint, direction or gripper filters | do not separate wins from losses | gate alone |

## 9. In progress

**LIBERO-Long** (`smolvla_libero`, frozen, replan 25, 20 scenes per task). Own-task memory comes from the LIBERO demos.

| Task | Unsteered |
|---|---:|
| Two moka pots on the stove | 13/20 |
| Alphabet soup + cream cheese in basket | 16/20 |
| Cream cheese + butter in basket | 19/20 |
| White mug left plate, yellow mug right plate | 7/20 |
| White mug on plate, pudding right of plate | 8/20 |

- The gentle arm (first 5 steps, β 0.5) has started: white mug left 8/20; mug + pudding 3 of 9 so far.
- Full-steering arms with 5 and 50 demos follow.
- LIBERO-90 is not usable as a benchmark: `smolvla_libero` was never trained on it, and the unsteered policy scores
  0/63.

**Out-of-distribution scenes.** On objects and goals placed outside the training range (all solvable by the scripted
expert), the unsteered VLA scores 17.4% (182 / 1,043). On normal scenes it scores 44.7% (35 tasks, replan 25).
Steering these scenes with in-distribution memories is next.

**Queued:**

- the twin-aware key with own demos, online;
- the fresh-scene check of the held-out 50-step cutoff;
- skip-early-steering follow-ups.

## 10. Takeaways and limitations

**Findings**

1. Retrieved demos lift a frozen VLA from 32.7% to 55.9% on 35 tasks, with gains on every difficulty tier.
2. The gain comes from retrieval: random demos of the right task drop success to 8–25%.
3. The gain survives replanning every 20 steps when steering is gentle (+16 to +21 points). The VLA's own successful
   rollouts work nearly as well as expert demos.
4. The memory sets the motion: the wrong twin drops success from 80 to 22 of 180.

**Limitations**

1. Transfer across tasks is unsolved: the best gated arm reaches 46.1% vs 44.7%.
2. Everything runs in simulation with one policy family, and the VLA saw every task in training.
3. The gentle-steering settings were tuned on 8 development tasks.
4. LIBERO and out-of-distribution steering are still running.
