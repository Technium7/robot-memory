# Held-out borrowing: cross-task key and VLA-plan rerank

**Question.** When a task's own memories are removed from the bank, every memory is borrowed from another task. Can a
better key, or a check against the VLA's own plan, make that borrowing help?

**Short answer.** Both help, but ungated borrowing still loses to no steering. Gating which chunks are steered, and
not steering during the first 50 steps, gives the first held-out arm above no steering (0.461 vs 0.447 at replan 25,
p = 0.04; see "Gating, and not steering during the approach"). Without the gate, the cross-task key beats the original EMA key,
and the rerank adds 3 more points on top of it. Held-out steering is still 0.10 below the unsteered VLA, because the
key keeps proposing memories from opposite-direction twin tasks.

## Setup

- **Protocol:** Xing's `ema_conditions` steering on `general-task-benchmark` (commit `1dd5325`). Velocity blend toward
  the retrieved 50-step chunk, `p = clip(r / b, 0.05, 2)`, flow weight 1, replanning every 50 steps.
- **Bank:** the shared 50-episode bank for all 35 tasks, with the evaluated task's own episodes removed.
- **Episodes:** all 35 evaluation tasks, the first 30 `online_eval` episodes of each, so 1,050 episodes.
  Every arm runs the same episodes with the same seeds. Comparisons are paired McNemar tests.
- **No steering:** the published base rollouts on the same 1,050 episodes.

## Results

| Arm | Key | Success | vs the row it improves on (only this arm / only the other) | p |
|---|---|---:|---|---:|
| No steering | — | **0.318** | | |
| Original EMA key (`ema_conditions/exclude_task_m50`) | EMA, same-task loss | 0.127 | | |
| Cross-task key, top-1 | EMA, cross-task loss | 0.185 | vs original EMA: 147 / 86 | 8e-5 |
| **Cross-task key + rerank (top 5)** | EMA, cross-task loss | **0.213** | vs top-1: 76 / 46 | 0.008 |
| Rerank with the free first-step plan | EMA, cross-task loss | 0.208 | vs full-plan rerank: 24 / 30 | 0.5 |
| Rerank, `b` only (`r` fixed) | EMA, cross-task loss | 0.176 | vs rerank: 38 / 77 | 4e-4 |
| Twin-aware key v1 + rerank | EMA, cross-task loss, twin batches | 0.204 | vs rerank: 116 / 126 | 0.56 |
| Twin-aware key v2 + rerank | same, less noisy model selection | 0.213 | vs rerank: 112 / 112 | 1.0 |

Against no steering, the best arm still loses: 108 episodes succeed only with rerank, 218 only without steering
(p = 1e-9). With rerank, 13 of 35 tasks match or beat their base.

### The rerank

At each replan, sample one unsteered chunk from SmolVLA as the **plan**. Take the key's top 5 memories and keep the
one whose first 25 steps of xyz motion point most nearly the same way as the plan's (cosine of summed xyz). Steer
toward that memory as usual, with `b` set to the chosen memory's own retrieval cosine.

| Per steered chunk (8,866 chunks) | Key's top-1 | After rerank |
|---|---:|---:|
| Direction agreement with the plan | 0.49 | 0.65 |
| Memory points the opposite way (agreement < 0) | 19% | 11% |

The rerank replaced the top-1 in 78% of chunks.

- **The plan costs nothing extra with the free variant.** The steered sample's first denoising step already gives an
  unsteered estimate, `noise − v(noise, t = 1)`. Using it as the plan gives the same result as a separate sample
  (0.208 vs 0.213, p = 0.5), with no second diffusion.
- **`b` only is worse.** Fixing `r` and scaling by the retrieval cosine alone lowers success to 0.176.

### Where it changes outcomes

![Borrow map with rerank](borrow_map_cross_task_rerank5.png)

The borrow map credits each episode to the source task that supplied at least 60% of its steered chunks.

- **Helps:** plate-slide-back ← drawer-open (0.90 vs base 0.13), and stick-push ← stick-pull (0.72 vs 0.08).
- **Hurts most:** opposite-direction twins. plate-slide ← plate-slide-back 0.00 (base 0.47), coffee-push ← coffee-pull
  0.19 (base 0.56), assembly ← disassemble 0.00 (base 0.34).
- **Largest per-task gains over top-1** (successes out of 30): sweep 12 vs 7, pick-place 6 vs 2, reach-wall 15 vs 11.

Top-1 borrow map: [borrow_map_cross_task.png](borrow_map_cross_task.png).

## Why the key still picks the wrong direction

The cross-task loss keeps other-task pairs in the contrastive softmax, so tasks with similar motion move closer. It
does not push opposite-direction twins apart:

- Twins rarely share a training batch (batches hold 4 of 50 tasks).
- The loss target treats a twin like any other non-matching task.
- The VLM prefix inputs of twins barely differ.

**Twin-aware batches** pair each task with its nearest other tasks (by raw-prefix centroid) in the same batch, so about
a quarter of batches contain a twin pair. Offline, with own memories removed:

| Key | Twin share* | Agreement with true motion | Opposite | L2 to true chunk |
|---|---:|---:|---:|---:|
| Raw prefix | 0.91 | 0.39 | 23% | 1.54 |
| Original EMA | 0.92 | 0.34 | 29% | 1.52 |
| Cross-task EMA | 0.49 | 0.66 | 11% | 1.15 |
| Twin-aware v1 (best epoch 8) | 0.50 | 0.70 | 9% | 1.13 |
| Twin-aware v2 (best epoch 95) | 0.29 | 0.73 | 6% | 1.07 |

\*For the 8 tasks that have an opposite-direction twin (coffee push/pull, assembly/disassemble, plate-slide/back,
stick push/pull), the share of top-1 picks taken from that twin. The other columns average all 35 tasks.

v1 stopped at epoch 8 because its validation was noisy; v2 was retrained with less noisy model selection (128 query ×
512 reference validation, 5-epoch moving average, patience 30). Online, both tied the cross-task rerank: v1 0.204,
v2 0.213 (112 / 112 episodes vs cross-task + rerank, p = 1.0). v2's rerank still cleaned up direction (agreement 0.53 →
0.70 per chunk, opposite 15% → 7%), but that did not raise success.

### Opposite-twin borrowing online

Successes out of 30 on the 8 twin tasks, and the share of steered chunks taken from the opposite twin.

| Task | Base | Cross-task top-1 | Cross-task + rerank | Twin v1 + rerank | Twin v2 + rerank |
|---|---:|---|---|---|---|
| coffee-push | 20 | 7 · 54% | 10 · 58% | 12 · 51% | 9 · 19% |
| coffee-pull | 6 | 1 · 15% | 0 · 10% | 2 · 15% | 3 · 4% |
| assembly | 14 | 0 · 60% | 0 · 65% | 0 · 75% | 0 · 4% |
| disassemble | 17 | 10 · 22% | 9 · 28% | 9 · 21% | 8 · 10% |
| plate-slide | 15 | 0 · 100% | 0 · 100% | 17 · 57% | 22 · 30% |
| plate-slide-back | 6 | 27 · 9% | 27 · 7% | 0 · 20% | 8 · 82% |
| stick-push | 2 | 15 · 50% | 18 · 65% | 3 · 62% | 0 · 36% |
| stick-pull | 0 | 1 · 32% | 1 · 24% | 1 · 22% | 1 · 21% |
| **Total successes · mean twin share** | **80** | 61 · 43% | **65** · 45% | 44 · 40% | 51 · 26% |

The original same-task EMA run did not log chunk sources (offline, 92% of its top-1 picks come from the twin); it
scores 23 of 240 on these tasks.

- **Twin v2 cuts twin borrowing** (45% → 26%; assembly 65% → 4%), but success does not follow: assembly stays 0/30.
- **Some twin borrowing helps.** stick-push ← stick-pull (18/30 vs base 2) is the biggest gain in the held-out set, and
  v2 loses it. Each key moves the helpful memories between the two tasks of a pair instead of fixing both.

Borrow map: [borrow_map_cross_twin2_rerank5.png](borrow_map_cross_twin2_rerank5.png).

## Offline checks that ruled out other fixes

These replay retrieval on the bank, using each window's true 25-step motion as the plan (optionally noised).

- **More candidates:** rerank over the top 20 instead of the top 5 adds only 0.02 agreement.
- **Same-task-loss key with rerank:** agreement rises from 0.34 to 0.44 with a realistic plan. That is still below the
  cross-task key without rerank (0.67), so the key's candidate set matters more than the rerank.
- **Adding the 15 easy tasks to the bank:** net zero. They bring new opposite twins (window-close, faucet-open,
  handle-press-side); only plate-slide gains.
- **Agreement gate on top of rerank** (steer only when agreement is high): the strictest threshold (0.9) simulates
  0.294, never above no steering (0.318).
- **Previous executed action as the plan** (no extra sample): agreement 0.70 vs 0.69. The past 25 steps agree with the
  next 25 steps only 0.41, so past motion is a weak plan.

- **Rerank with the task's own memories in the bank** (the normal, not held-out, setting): all three keys already pick
  the own task 100% of the time with 0.96–0.97 direction agreement, and the rerank adds nothing (`code/rerank_sim_fullbank.py`).
- **Rerank on top of twin v2:** offline it still lifts agreement 0.73 → 0.79 and halves opposite picks (6% → 3%) with a
  realistic plan (`code/rerank_sim_twin2.py`). Online, that did not change success.

## Takeaways

1. With own memories removed, borrowing from other tasks still costs about 0.10 on average.
2. The cross-task key and the rerank each help. Use the free first-step plan: it costs nothing and is as good.
3. Better direction does not convert to success: twin v2 halves twin borrowing and opposite picks and still ties
   (0.213). Key and rerank changes have plateaued at about 0.21; the next lever is deciding *when* to borrow.

## Twin v2 without the rerank

Twin v2 top-1 scores 0.180, no better than cross-task top-1 (0.185; 116 / 121, p = 0.8). The rerank adds the whole
gain on either key: twin v2 0.180 → 0.213 (91 / 56, p = 0.005). Twin v2's better offline direction agreement did not
carry over online.

## Gating, and not steering during the approach

All arms below replan every 25 steps and use the twin v2 key + rerank. The **cosine cutoff** skips steering when the
chosen memory's cosine is below 0.955, a threshold that passes 43% of held-out chunks, the same share as the raw key's
0.965. The **direction gate** skips steering when the memory's first 25 steps disagree with the VLA's own unsteered
chunk (agreement < 0.4). Same 1,050 episodes; the baseline is no steering at replan 25.

| Arm | Success | Chunks steered | Only arm / only no steering | p |
|---|---:|---:|---|---:|
| No steering, replan 25 | 0.447 | — | | |
| Gated r/b | 0.405 | 31% | 62 / 106 | 0.001 |
| Gated b-only (r fixed at 0.3266) | 0.398 | 31% | 74 / 125 | 0.0004 |
| **Gated, no steering in the first 50 steps** | **0.461** | 18% | **31 / 16** | **0.04** |

- Replanning every 25 steps alone lifts the unsteered VLA from 0.318 to 0.447.
- **Most borrows are rejected, and the more a task is steered, the more it loses** (Spearman −0.35, p = 0.04 across
  tasks). In the gated r/b arm the cosine cutoff blocks 66% of chunks and the direction gate only 3%, because the
  rerank already picks plan-agreeing memories.
- **Assembly, hammer and push** account for 30 of the gated arm's 44 lost episodes. Their memories pass on direction
  (agreement 0.80–0.93) but are steered from the first chunk, while the unsteered VLA solves these tasks within
  62–97 steps. Not steering in the first 50 steps restores them exactly (27 → 57 of 90, the same as no steering).
- **The no-early-steering win comes from the episodes the VLA is struggling with.** 553 episodes are never steered,
  and 552 of them end exactly as with no steering. In the 497 steered episodes, where no steering succeeds only 29%
  of the time, the arm gains 30 and loses 16.
- b-only ≈ r/b (29 / 36, p = 0.46), so the task's own base rate is not needed once the gate is on.
- The 50-step cutoff was chosen after seeing the failures. Done: it did not replicate on fresh episodes 31–60 (see the follow-up below).

### Plan-level checks that do not separate good borrows from bad

These steered chunks come from the no-early-steering arm, grouped by episode outcome compared with no steering:

| Outcome | Chunks | Endpoint gap / plan length | 50-step direction | Gripper gap |
|---|---:|---:|---:|---:|
| Won (only this arm succeeds) | 77 | 0.55 | +0.68 | 0.07 |
| Lost (only no steering succeeds) | 156 | 0.45 | +0.87 | 0.13 |

Memories in lost episodes agree with the VLA's plan *more* than those in won episodes, so endpoint, direction and
gripper filters would block the helpful borrows.

## By difficulty tier

These are the roster's tiers from the VLA survey: very hard < 0.2 (6 tasks), hard 0.2–0.5 (13), medium (16). Each cell
gives arm success vs no steering on the first 30 episodes per task; \* marks paired McNemar p < 0.05.

| Key / arm | Very hard | Hard + very hard | Medium |
|---|---|---|---|
| Raw prefix, cosine-only (replan 50) | 0.161 vs 0.100 | 0.112 vs 0.186\* | 0.183 vs 0.475\* |
| Original EMA | 0.033 vs 0.100\* | 0.044 vs 0.186\* | 0.225 vs 0.475\* |
| Cross-task + rerank | 0.083 vs 0.100 | 0.151 vs 0.186 | 0.287 vs 0.475\* |
| Twin v2 + rerank | 0.061 vs 0.100 | 0.116 vs 0.186\* | 0.329 vs 0.475\* |
| Gated, no early steering (replan 25) | 0.167 vs 0.189 | 0.339 vs 0.328 | 0.606 vs 0.588 |

No key helps the weakest tasks. The raw cosine-only gain on the very-hard tier is almost all pick-out-of-hole (23 vs 8
of 50). The policy was trained on all 50 Meta-World tasks, so these "held-out" tasks are new only to the memory bank,
not to the VLA.

## Offline checks of RAGu-style fixes

- **Language category filter** (borrow only from tasks whose instruction shares a verb): direction agreement drops
  from 0.73 to 0.47–0.54 for twin v2, and it removes only the coffee twin pair. Meta-World verbs do not encode
  direction (push and push-back are both "push"). `code/category_filter.py`.
- **Warping by object offset:** we replayed every bank episode in the simulator to get real hand paths
  (`code/replay_hand_paths.py`). Warping makes the paths further from the true motion, not closer: held-out 3.8 → 5.5 cm
  over 25 steps, own task 1.5 → 1.8 cm. Across tasks, "the object" is a different thing in each scene.
  `code/warp_offline.py`.

## Finished since

- **Gated, no early steering, fixed rate 0.3266** (b-only, episodes 1–30): 45.5% vs 44.7% with no memory (rescued 27 /
  lost 18, p = 0.23).
- **Fresh-scene check of the first-50-steps rule** (episodes 31–60): did not replicate; see the follow-up section below.
- **Twin v2 key with own memories in the bank, online** (`code/eval_own_twin2.py`; 33 of the 35 tasks × 30 = 990
  episodes, `drawer-open` and `plate-slide-back` not run): 51.5% vs 52.5% with the default key (rescued 99 / lost 109,
  p = 0.53) and 53.7% with the cross-task key (89 / 111, p = 0.14), same episodes; no memory 31.7%. In rollouts the twin
  v2 key picked the task's own memories 81% of the time (offline: 99.9%). The per-episode files are not committed.
- **Own-task random memory** (35 × 50, `code/eval_own_random.py`): at the default arm's steering strength, a random
  own-task memory scores 8.3% and a random own-task episode at the matched timestep 24.7%, both below no steering
  (33.3%). The learned key scores 55.0%. Write-up: `reports/general_task_benchmark/random_memory_control.md` on
  `general-task-benchmark`.
- **Twin v2 key with own memories in the bank, offline** (`data/twin2_vs_default_offline.json`, 35 tasks, 10,431
  rollout queries): twin v2 picks an own-task memory 99.9% of the time, the default key 100%. The two keys pick the same
  episode 43% of the time and the same window 39%. So the cross-task key keeps using the task's own memories, but
  often different ones.

## Files

- `results/general_task_benchmark/heldout_borrowing/<arm>/exclude/<task>.jsonl`: per-episode results. Each row logs the
  source task of every steered chunk and, for rerank arms, the rank chosen and the plan agreement.
- `code/report_numbers.py`: recomputes every number in the results tables from those files.
- `code/eval_heldout_borrowing.py`, `code/build_shared_bank.py`, `code/report_heldout_borrow_map.py`: the eval, bank and
  borrow-map scripts. They run on `general-task-benchmark`, not on this branch.
- `code/twin_batches.patch`: the twin-aware batch sampler, as a diff against `general-task-benchmark` `1dd5325`.
- `results/general_task_benchmark/compressor_ema_cross_task_twin_v2/checkpoints/`: the twin v2 key (best epoch 95).
- `code/twin_borrow_compare.py`: the opposite-twin table. `code/rerank_sim_twin2.py`, `code/rerank_sim_fullbank.py`,
  `code/cutoff_calib.py`: the offline checks.
- `scripts/eval_borrow_gate.py` (this branch): the gate, with `--rerank-k`, `--fixed-rate`, `--compressor`,
  `--skip-first`, `--offset`, and per-chunk plan logging.
- `code/gate_and_tier_tables.py`: recomputes the gating and tier tables.

## Follow-up: the first-50-steps rule did not replicate

35 held-out tasks, 30 scenes each, replan 25. Each arm is compared with no memory on the same episodes (paired McNemar).
This section updates the "queued" notes and the 0.461 result above.

| Scenes | Arm | Success | No memory | Rescued / lost | p |
|---|---|---:|---:|---:|---:|
| 1–30 | Gated, skip first 50 steps | 46.1% | 44.7% | 31 / 16 | 0.04 |
| **31–60 (fresh)** | **Gated, skip first 50 steps** | **43.9% (461/1050)** | **43.6% (458/1050)** | **16 / 13** | **0.71** |
| 1–30 | Skip + fixed rate 0.3266 | 45.5% | 44.7% | 27 / 18 | 0.23 |
| 1–30 | Skip + prefix 5, beta 0.5 | 44.8% | 44.7% | 10 / 9 | 1.0 |
| 1–30 | Gated, no skip | 40.5% | 44.7% | 62 / 106 | 0.001 |

- The skip rule was chosen after trying several things on scenes 1–30.
- On scenes 31–60 the task-bootstrap 95% interval for the difference is −1.1 to +1.5 points. It did not replicate.
- **Conclusion:** borrowed memory gives no reliable gain on held-out tasks.
- **Per-episode files:** `results/general_task_benchmark/ema_conditions_raw/borrow_gate/`. The no-memory rows for scenes
  1–60 are in `raw_rb_cap4_gate1.01_replan25`. The new skip-arm rows (including scenes 31–60) are committed
  (commit `3116fce`), in the `*_skip2*rerank5` directories there.

## Held-out key with a shared 35-task bank

A related test with the own task's memories **in** the bank: Xing's key trained without 10 tasks, searching all 35
tasks. It scored 69.7% vs 58.1% with no memory and 68.4% own-task only (10 tasks x 100 scenes), with 91.6% of picks from
the own task. Details and limits: [holdout_key_shared_bank.md](holdout_key_shared_bank.md).
