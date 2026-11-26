# Held-out borrowing: cross-task key and VLA-plan rerank

**Question.** When a task's own memories are removed from the bank, every memory is borrowed from another task. Can a
better key, or a check against the VLA's own plan, make that borrowing help?

**Short answer.** Both help, but borrowing still loses to no steering. The cross-task key beats the original EMA key,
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

## Runs in progress

| Run | Setup | Why |
|---|---|---|
| Twin v2, top-1 (`heldout_borrowing/cross_twin2`) | Same protocol as the table above, no rerank | Whether the key alone already does the rerank's job |
| No steering, replan 25 (`borrow_gate/raw_rb_cap4_gate1.01_replan25`) | Filled from 23 to all 35 tasks × 30 | Control for the gated arms below |
| Twin v2 + rerank + gate + cutoff, r/b | `eval_borrow_gate.py --key ema --rerank-k 5 --gate 0.4 --min-cosine 0.955 --replan 25`, cap 4 | The cutoff + gate tied no steering with the raw key on 10 tasks (0.47 vs 0.49); first test on all 35 with the new key |
| Same, b only | `--fixed-rate 0.3266` (mean base rate over the 35 tasks) | Needs nothing from the new task, as for a truly novel task |

The rerank plan in the gated arms is the gate's own unsteered chunk (same noise), so it costs nothing extra. The
cutoff 0.955 passes the same share of held-out chunks (43%) as the raw key's 0.965 (`code/cutoff_calib.py`). Queue:
`code/run_twin2_top1.sh`, then `code/run_gate_twin2.sh`.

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
- `scripts/eval_borrow_gate.py` (this branch): the gate, with `--rerank-k`, `--fixed-rate` and `--compressor`.
