# Borrow map: which tasks' memories help which

From the raw-prefix rollouts with the evaluated task's own memories removed from the shared 50-episode bank
(`ema_conditions_raw/exclude_task_m50` with Xing's `clip(r / b, 0.05, 2)` exponent and `exclude_task_m50_cosine_raw` with the cosine-only
exponent; 3367 episodes). Each episode is credited to the source task that supplied at least 60%
of its steering retrievals (2380 episodes, 71%). A pair counts as **helps** or **hurts** when the 95%
Wilson interval of its success rate lies entirely above or below the target's unsteered base rate.

Caveat: the source is chosen by retrieval from the scene, not assigned at random, so a pair can partly reflect
which scenes lead to that source. Small pairs (under about 15 episodes) are tentative.

![Borrow map](borrow_map.png)

**58 pairs** with at least 5 episodes: 7 help, 33 hurt, 18 unclear.

## Pairs that help

| Target ← source | Episodes | Success | Base | Change | 95% interval | Raw cosine |
|---|---:|---:|---:|---:|---|---:|
| pick-place-wall ← push-wall | 9 | 1.00 | 0.12 | +0.88 | 0.70–1.00 | 0.974 |
| stick-push ← stick-pull (twin) | 150 | 0.50 | 0.08 | +0.42 | 0.42–0.58 | 0.976 |
| window-open ← dial-turn | 17 | 0.76 | 0.46 | +0.30 | 0.53–0.90 | 0.948 |
| pick-place-wall ← pick-place | 24 | 0.42 | 0.12 | +0.30 | 0.24–0.61 | 0.960 |
| sweep-into ← hand-insert | 120 | 0.68 | 0.39 | +0.29 | 0.60–0.76 | 0.972 |
| pick-place ← pick-place-wall | 6 | 0.33 | 0.04 | +0.29 | 0.10–0.70 | 0.960 |
| hand-insert ← sweep-into | 55 | 0.35 | 0.15 | +0.20 | 0.23–0.48 | 0.968 |

Helpful sources share the target's motion: pushing an object into a slot (sweep-into ↔ hand-insert), the same
tool use (stick-push ← stick-pull), or the same pick with an added obstacle (pick-place-wall ← pick-place).

## Opposite-direction twins

Same objects and scene, opposite motion. The prefix (and the compressor) see them as near-identical, so they are
retrieved first, and they almost always hurt. The one exception is stick-push ← stick-pull, and only in that
direction: stick-pull ← stick-push does not help. Grasping the stick is most of both tasks, which may be why.

| Target ← source | Episodes | Success | Base | Change | 95% interval | Raw cosine |
|---|---:|---:|---:|---:|---|---:|
| disassemble ← assembly (twin) | 46 | 0.00 | 0.61 | -0.61 | 0.00–0.08 | 0.948 |
| coffee-push ← coffee-pull (twin) | 88 | 0.01 | 0.56 | -0.55 | 0.00–0.06 | 0.976 |
| plate-slide ← plate-slide-back (twin) | 50 | 0.00 | 0.47 | -0.47 | 0.00–0.07 | 0.958 |
| coffee-pull ← coffee-push (twin) | 30 | 0.00 | 0.35 | -0.35 | 0.00–0.11 | 0.971 |
| assembly ← disassemble (twin) | 104 | 0.00 | 0.34 | -0.34 | 0.00–0.04 | 0.952 |
| plate-slide-back ← plate-slide (twin) | 50 | 0.00 | 0.13 | -0.13 | 0.00–0.07 | 0.956 |
| stick-pull ← stick-push (twin) | 118 | 0.03 | 0.06 | -0.03 | 0.01–0.07 | 0.966 |
| stick-push ← stick-pull (twin) | 150 | 0.50 | 0.08 | +0.42 | 0.42–0.58 | 0.976 |

## Pairs that hurt

| Target ← source | Episodes | Success | Base | Change | 95% interval | Raw cosine |
|---|---:|---:|---:|---:|---|---:|
| push-wall ← reach-wall | 13 | 0.00 | 0.78 | -0.78 | 0.00–0.23 | 0.965 |
| sweep ← push-back | 39 | 0.00 | 0.63 | -0.63 | 0.00–0.09 | 0.977 |
| disassemble ← assembly (twin) | 46 | 0.00 | 0.61 | -0.61 | 0.00–0.08 | 0.948 |
| door-lock ← sweep | 40 | 0.00 | 0.60 | -0.60 | 0.00–0.09 | 0.956 |
| push ← push-back | 16 | 0.00 | 0.58 | -0.58 | 0.00–0.19 | 0.967 |
| push ← reach | 15 | 0.00 | 0.58 | -0.58 | 0.00–0.20 | 0.968 |
| coffee-push ← coffee-pull (twin) | 88 | 0.01 | 0.56 | -0.55 | 0.00–0.06 | 0.976 |
| drawer-open ← peg-insert-side | 7 | 0.00 | 0.54 | -0.54 | 0.00–0.35 | 0.958 |
| bin-picking ← stick-push | 26 | 0.00 | 0.53 | -0.53 | 0.00–0.13 | 0.959 |
| push-back ← sweep | 46 | 0.00 | 0.49 | -0.49 | 0.00–0.08 | 0.940 |
| push-back ← disassemble | 16 | 0.00 | 0.49 | -0.49 | 0.00–0.19 | 0.972 |
| hammer ← peg-insert-side | 50 | 0.00 | 0.47 | -0.47 | 0.00–0.07 | 0.957 |
| plate-slide ← plate-slide-back (twin) | 50 | 0.00 | 0.47 | -0.47 | 0.00–0.07 | 0.958 |
| box-close ← push-back | 7 | 0.00 | 0.44 | -0.44 | 0.00–0.35 | 0.929 |
| peg-unplug-side ← peg-insert-side | 9 | 0.00 | 0.42 | -0.42 | 0.00–0.30 | 0.956 |
| sweep-into ← stick-pull | 16 | 0.00 | 0.39 | -0.39 | 0.00–0.19 | 0.900 |
| peg-insert-side ← coffee-push | 28 | 0.00 | 0.37 | -0.37 | 0.00–0.12 | 0.953 |
| coffee-pull ← coffee-push (twin) | 30 | 0.00 | 0.35 | -0.35 | 0.00–0.11 | 0.971 |
| coffee-pull ← push-back | 12 | 0.00 | 0.35 | -0.35 | 0.00–0.24 | 0.963 |
| assembly ← disassemble (twin) | 104 | 0.00 | 0.34 | -0.34 | 0.00–0.04 | 0.952 |
| push-wall ← pick-place-wall | 26 | 0.46 | 0.78 | -0.32 | 0.29–0.65 | 0.960 |
| faucet-close ← push | 74 | 0.00 | 0.28 | -0.28 | 0.00–0.05 | 0.940 |
| faucet-close ← disassemble | 11 | 0.00 | 0.28 | -0.28 | 0.00–0.26 | 0.937 |
| reach-wall ← reach | 50 | 0.34 | 0.61 | -0.27 | 0.22–0.48 | 0.962 |
| peg-unplug-side ← sweep | 20 | 0.20 | 0.42 | -0.22 | 0.08–0.42 | 0.936 |
| shelf-place ← peg-insert-side | 50 | 0.00 | 0.21 | -0.21 | 0.00–0.07 | 0.944 |
| pick-out-of-hole ← reach | 51 | 0.00 | 0.14 | -0.14 | 0.00–0.07 | 0.884 |
| plate-slide-back ← plate-slide (twin) | 50 | 0.00 | 0.13 | -0.13 | 0.00–0.07 | 0.956 |
| pick-place-wall ← reach-wall | 40 | 0.00 | 0.12 | -0.12 | 0.00–0.09 | 0.961 |
| basketball ← peg-insert-side | 104 | 0.00 | 0.11 | -0.11 | 0.00–0.04 | 0.944 |
| hand-insert ← sweep | 60 | 0.05 | 0.15 | -0.10 | 0.02–0.14 | 0.950 |
| handle-pull ← sweep | 65 | 0.00 | 0.09 | -0.09 | 0.00–0.06 | 0.934 |
| handle-pull ← door-lock | 41 | 0.00 | 0.09 | -0.09 | 0.00–0.09 | 0.936 |

## Similarity does not tell them apart

Mean raw-prefix cosine of the retrievals: helpful pairs 0.965 (range 0.948–0.976), harmful pairs 0.951 (range 0.884–0.977). The ranges overlap almost completely. Offline tests on the
regenerated per-token prefix (`intent_keys_offline.md`) show the instruction tokens do not separate twins either, and
the base VLA's own plan is closer to the expert motion than any borrowed memory (`vla_veto_offline.md`), yet
stick-push ← stick-pull still lifts success from 0.08 to 0.50 online. Which borrows help is only visible from outcomes.
