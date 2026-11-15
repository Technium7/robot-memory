# Held-out-task steering: what we know so far

**Setting.** Frozen SmolVLA on Meta-World, steered toward a retrieved 50-step action chunk. Bank: the shared
50-episode-per-task bank for all 35 tasks, **with the evaluated task's own memories removed**, so every memory
is borrowed from another task. Test scenes (`online_eval`) are never in any bank.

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

## 4. The one signal that works: direction agreement over time

The base VLA knows which way to go even when it fails: direction match with the expert is 0.89–0.99 on every
task, including tasks at 4–8% success. Twins agree with the VLA only during the shared approach, then diverge.
Helpful borrows keep agreeing.

![Divergence](held_out_summary_divergence.png)

**Now running:** a gate that executes the memory-steered chunk only while it agrees with the VLA's own plan
(direction cosine ≥ 0.4), and otherwise executes the VLA's unsteered chunk. It also replans every 25 steps
instead of 50, so a diverging twin is cut off sooner. Four arms on 10 tasks (twins, collapsed, good borrows),
20 episodes each, α capped at 4. Script: `scripts/eval_borrow_gate.py`.

## Takeaways

1. Memory helps when it comes from the same task. Borrowing is a cold-start aid at best.
2. Retrieval similarity of any kind cannot tell a helpful borrow from a harmful one. Only outcomes, or agreement
   with the VLA's own plan over time, can.
3. Next: bootstrap own-task memory from the robot's own successes, and use gated borrowing only to reach the first
   successes on hard tasks.

All numbers use the raw-prefix key unless noted. Episodes: 50 per task (cosine-only), 20–100 elsewhere.
Caveat: in the borrow map, which task gets borrowed from is decided by retrieval, not randomly assigned.
