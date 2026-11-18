# Held-out-task steering: what we know so far

**Setting.** Frozen SmolVLA on Meta-World, steered toward a retrieved 50-step action chunk. Bank: the shared
50-episode-per-task bank for all 35 tasks, **with the evaluated task's own memories removed**, so every memory
is borrowed from another task. Test scenes (`online_eval`) are never in any bank.

## Summary

![Gated borrowing summary](held_out_share.png)

- **Own-task memory works; borrowed memory hurts.** Steering with the task's own memories lifts success from 0.33 to
  0.54. With only other tasks' memories it falls to 0.12–0.15, and opposite-direction twins (coffee-push ←
  coffee-pull, assembly ↔ disassemble, plate-slide ↔ plate-slide-back) are near 0.
- **No similarity score separates good from bad borrows,** but two hard filters together do most of the job:
  steer only when the retrieval cosine is at least 0.965 *and* the memory's direction agrees with the VLA's own plan.
  With both filters, borrowing is **level with no steering** (0.47 vs 0.49, p = 0.60): no net gain, no net loss.
  Inside that average, stick-push gains +0.40 and coffee-push loses −0.67, because its twin passes both filters.
- **Replanning every 25 steps instead of 50 helps the plain VLA by itself** (+0.08), so it is the baseline from now on.
- **The raw VLM prefix is the retrieval key, not the EMA compressor.** It beat the compressor in every head-to-head
  (section 7).

## 1. Borrowing from other tasks hurts on average

![Success by condition](held_out_summary_success.png)

- With its own memories, steering lifts success from 0.33 to 0.54. Without them, it falls to 0.12–0.15.
- The raw-prefix key beats the EMA compressor (0.121 vs 0.084 on 20 paired tasks), but both stay far below base.
- Neither exponent rule rescues it. The cosine-only rule protects weak tasks but wrecks strong ones (sweep 0.63 → 0).
  Xing's r/b rule does the reverse.

## 2. A few borrows help; most hurt; opposite twins are the worst

![Borrow map](borrow_map.png)

Each held-out episode is credited to the task that supplied at least 60% of its steering memories (2,380 of 3,367
episodes). Of 58 target ← source pairs with at least 5 episodes, **7 help and 33 hurt**: the 95% interval lies
entirely above or below the target's base rate.

**Helpful borrows share the motion.** Sweep-into and hand-insert both push an object into a target. Pick-place-wall
is pick-place with a wall to go around.

| Target ← borrowed from | Episodes | Success | Base |
|---|---:|---:|---:|
| stick-push ← stick-pull | 150 | 0.50 | 0.08 |
| sweep-into ← hand-insert | 120 | 0.68 | 0.39 |
| hand-insert ← sweep-into | 55 | 0.35 | 0.15 |
| pick-place-wall ← pick-place | 24 | 0.42 | 0.12 |
| window-open ← dial-turn | 17 | 0.76 | 0.46 |
| pick-place-wall ← push-wall | 9 | 1.00 | 0.12 |
| pick-place ← pick-place-wall | 6 | 0.33 | 0.04 |

**Opposite-direction twins are the worst.** Same objects and scene, so the prefix looks nearly identical, but the
motion goes the other way. Both keys fall for it: the EMA compressor picked the same wrong twin 84–100% of the time.

| Target ← borrowed from | Episodes | Success | Base |
|---|---:|---:|---:|
| disassemble ← assembly | 46 | 0.00 | 0.61 |
| coffee-push ← coffee-pull | 88 | 0.01 | 0.56 |
| plate-slide ← plate-slide-back | 50 | 0.00 | 0.47 |
| coffee-pull ← coffee-push | 30 | 0.00 | 0.35 |
| assembly ← disassemble | 104 | 0.00 | 0.34 |
| plate-slide-back ← plate-slide | 50 | 0.00 | 0.13 |

- **Borrowing is not symmetric.** Stick-push ← stick-pull works (0.08 → 0.50), but stick-pull ← stick-push does not
  (0.06 → 0.03). It is the one twin pair that helps, and only in one direction.
- **The two keys often borrow from different tasks.** For sweep-into, the raw prefix borrowed from hand-insert while
  the compressor did so only 11% of the time. That is much of why raw beat it there (0.56 vs 0.16).
- **Caveat:** which task gets borrowed from is decided by retrieval from the scene, not assigned at random, so a
  "good" pair may partly reflect easier scenes. Pairs under about 15 episodes are tentative. The large ones (stick-push,
  sweep-into, coffee-push, assembly, disassemble) are solid.

Full tables: [borrow_map.md](borrow_map.md).

## 3. Nothing we can compute before acting separates good from bad borrows

| Signal tried (offline) | Result |
|---|---|
| Retrieval cosine (raw or EMA) | Helpful and harmful pairs overlap: 0.95–0.98 for both |
| Instruction-aware keys: image only, language only, image + language, language filter | Twins still retrieved (79–95%); language weighting loses the good borrows (99% → 28–41%). The twin is also the nearest instruction. |
| Closeness to the base VLA's plan | The VLA's own chunk is closer to the expert (error 0.30) than any borrowed memory (0.94+). A closeness gate would block stick-push ← stick-pull, the biggest win. |
| Mirroring the twin's motion | Only plate-slide is a clean mirror (error 1.05 → 0.62); coffee and assembly are not. |

Details: [intent_keys_offline.md](intent_keys_offline.md), [vla_veto_offline.md](vla_veto_offline.md).

## 4. The one signal that helps: direction agreement over time

The base VLA knows which way to go even when it fails: direction match with the expert is 0.89–0.99 on every
task, including tasks at 4–8% success. Twins agree with the VLA only during the shared approach, then diverge.
Helpful borrows keep agreeing.

![Divergence](held_out_summary_divergence.png)

## 5. Divergence gate, and the effect of replanning on its own

**The gate.** At every replanning step, the VLA's unsteered chunk is sampled with the same noise. The steered chunk is
executed only if the memory's direction agrees with it (cosine of summed xyz over the first 25 steps ≥ 0.4).
Otherwise the unsteered chunk is executed. Ten tasks: twins, collapsed tasks, good borrows. Raw key, r/b rule, α
capped at 4. Script: `scripts/eval_borrow_gate.py`.

**The control.** The gate runs replan every 25 steps instead of 50, so we also ran base and ungated steering at both
replanning rates to separate the two effects.

![Replanning and gate](held_out_summary_replan.png)

| Paired test (pooled over 10 tasks) | Only first arm succeeds vs only second | p (McNemar) |
|---|---:|---:|
| Base: replan 25 vs replan 50 (30 eps/task) | 47 vs 24 | 0.009 |
| Ungated: replan 25 vs replan 50 (30 eps/task) | 23 vs 10 | 0.035 |
| Replan 25: gated vs ungated (30 eps/task) | 45 vs 9 | < 0.001 |
| Replan 50: gated vs ungated (20 eps/task) | 28 vs 6 | < 0.001 |
| Gated replan 25 vs base replan 50 (50 eps/task) | 97 vs 114 | 0.27 |
| Gated replan 25 vs base replan 25 (30 eps/task) | 40 vs 74 | 0.002 |

- **Replanning every 25 steps helps the plain VLA by itself:** about +0.08 (0.42 → 0.49–0.52). Plate-slide goes
  from 0.50 to 1.00 with no memory at all.
- **The gate is real:** it recovers about +0.11 over ungated steering at either replanning rate.
- **Gated borrowing still trails base at the same replanning rate** (0.38 vs 0.52). It only looked level with base
  when compared against base at the slower rate. Only stick-push and pick-place-wall gain from gated borrowing.
- Other gated arms at replan 25: EMA key 0.265, cosine-only rule 0.21. Both are worse than raw r/b (0.38).
- No gate threshold fixes this offline. The coffee-push, assembly and disassemble twins agree with the VLA about as
  much as good borrows do (+0.56 to +0.87 vs +0.88), so a threshold that blocks them also blocks stick-push.

## 6. Adding a hard cosine cutoff brings gated borrowing level with base

**The cutoff.** On top of the gate, skip steering for a chunk whenever the raw key's top-1 retrieval cosine is below
0.965 (`--min-cosine 0.965`). Offline, a cutoff near 0.96 kept 77% of steering from helpful borrows but only 32% from
harmful ones, and it blocks a different set of twins than the gate does. Same 10 tasks, 30 paired episodes each, replan 25.

| Arm (replan 25) | Success |
|---|---:|
| Base (no steering) | 0.490 |
| **Cosine cutoff 0.965 + gate** | **0.470** |
| Gate only | 0.377 |
| No gate | 0.257 |

| Paired test | Only first arm succeeds vs only second | p (McNemar) |
|---|---:|---:|
| Cutoff + gate vs base replan 25 | 42 vs 48 | 0.60 |
| Cutoff + gate vs gate only | 39 vs 11 | < 0.001 |
| Cutoff + gate vs base replan 50 | 67 vs 50 | 0.14 |

| Task | Base | Gate only | Cutoff + gate | Chunks steered |
|---|---:|---:|---:|---:|
| stick-push | 0.07 | 0.47 | **0.47** | 91% |
| pick-place-wall | 0.23 | 0.27 | **0.33** | 39% |
| coffee-pull | 0.23 | 0.00 | **0.30** | 28% |
| sweep-into | 0.30 | 0.37 | 0.33 | 50% |
| assembly | 0.50 | 0.23 | **0.50** | 15% |
| disassemble | 0.67 | 0.33 | 0.57 | 22% |
| sweep | 0.70 | 0.70 | 0.70 | 17% |
| door-lock | 0.50 | 0.40 | 0.50 | 0% |
| plate-slide | 1.00 | 0.97 | 0.97 | 20% |
| **coffee-push** | **0.70** | 0.03 | **0.03** | 83% |

- **No detectable difference from base** (0.47 vs 0.49), and +0.09 over the gate alone. It keeps the stick-push gain
  and repairs assembly, disassemble and coffee-pull.
- **Coffee-push is the one remaining failure.** Its coffee-pull twin passes both filters, as offline predicted. This
  one task costs about 0.07 of the mean; without it, cutoff + gate is ahead of base.
- **Steering strength is not the lever.** Cosine-only α with the EMA cosine, whose range is wider (0.60–0.96 vs
  0.89–0.98 raw), scored 0.147 vs 0.137 for raw cosine (8 vs 5, p = 0.58) and far below base (0.413 at replan 50,
  p < 10⁻¹⁰). Scaling α never switches steering off, so twins are still followed. Only a yes/no decision to steer helps.

## 7. Raw prefix vs EMA compressor as the retrieval key

Both keys come from the same VLM prefix. The raw key uses it directly; the EMA key passes it through Xing's trained
compressor. Every comparison below uses the same bank and the same episodes.

| Comparison | Raw prefix | EMA compressor |
|---|---:|---:|
| Held out, no gate, r/b rule (20 paired tasks) | **0.121** | 0.084 |
| Held out, gate, replan 25 (10 tasks × 30) | **0.38** | 0.265 |
| Sweep-into, held out | **0.56** | 0.16 |
| Cosine range of top-1 picks (5th–95th pct) | 0.89–0.98 | 0.60–0.96 |
| Cosine-only α rule, held out (10 tasks × 30) | 0.137 | 0.147 (p = 0.58) |

**Why we use the raw key:**

1. **It wins every outcome comparison.** It is ahead with and without the gate.
2. **It finds the helpful borrows more often.** On sweep-into the raw key borrowed from hand-insert, a helpful
   source, while the compressor did so only 11% of the time. The compressor also fell for the same opposite twin
   84–100% of the time.
3. **The compressor's wider cosine range does not carry more information.** We expected the spread (0.60–0.96 vs
   0.89–0.98) to make the cosine a better steering-strength signal. Using it changed nothing (0.147 vs 0.137).
4. **It needs no training.** Nothing has to be retrained as tasks or memories are added.

The 0.965 cutoff in section 6 is tuned for the raw key's cosine scale. The EMA key would need its own threshold.

## Takeaways

1. Memory helps when it comes from the same task. Borrowing is a cold-start aid at best.
2. No single signal separates helpful from harmful borrows, but two hard filters together (retrieval cosine ≥ 0.965
   and direction agreement with the VLA's plan) bring borrowing level with base, with large gains on a few tasks.
   Twins that pass both filters (coffee-push ← coffee-pull) still need outcome feedback.
3. Replanning every 25 steps is a free gain for the base VLA, so it should be the baseline from now on. The
   own-task steering gains (0.33 → 0.54) were measured at 50 steps and should be rechecked at 25.
4. Next: bootstrap own-task memory from the robot's own successes at replan 25, with cutoff + gate as the
   cold-start policy.

All numbers use the raw-prefix key unless noted. Episodes: 50 per task (cosine-only), 20–100 elsewhere. Gate and cutoff results in `results/general_task_benchmark/ema_conditions_raw/borrow_gate/`; EMA-cosine run in `exclude_task_m50_cosine_ema/`.
Caveat: in the borrow map, which task gets borrowed from is decided by retrieval, not randomly assigned.
