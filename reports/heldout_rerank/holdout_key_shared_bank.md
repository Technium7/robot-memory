# Held-out key with a shared 35-task bank

**Question.** Xing trained a 40-task EMA Last-H key without 10 tasks. Does it still find, and benefit from, one of those
tasks' memories when the bank holds all 35 tasks?

**Short answer.** In rollouts, 91.6% of picks come from the task's own memories, and success (69.7%) is above no memory
(58.1%) and not distinguishable from an own-task-only bank (68.4%). This does not show that the held-out key itself is
what finds them (see Limits).

## Setup

- **Key:** `results/general_task_benchmark/ema_compressor_holdout10/compressor/checkpoints/general_last_h_ema.pt` on
  `origin/main` (sha256 starts `f6cb93f628b958c566ad`).
- **Protocol:** Xing's E50 compressor arm (`intention_k3`, replan 20, steer 25, weight 1.0). Only the bank changed.
- **Bank:** 35 tasks, each with its nested seed-0 50 episodes from its m300 pool: 1,750 episodes, 31,185 windows. The
  target task's 50 are exactly the own-only arm's set.
- **Episodes:** 10 held-out tasks, 100 `online_eval` scenes each.
- **Run:** Dec 4 2026 on an RTX 5070 Laptop GPU, code from `origin/main` at `006d215`.

## Success

| Arm | Success (1,000 episodes) | Source |
|---|---:|---|
| No memory | 58.1% | Xing's published `sync20_mask25` base |
| Own task only | 68.4% | Xing's E50 compressor |
| Shared 35-task bank | 69.7% | this run |

Paired McNemar on the same episodes:

| Shared bank vs | Rescued / lost | p |
|---|---:|---:|
| No memory | 188 / 72 | 4e-13 |
| Own task only | 42 / 29 | 0.15 |

## Per task

Successes out of 100. Own picks are the share of rollout picks taken from the task's own memories (10,113 of 11,046
overall).

| Task | Shared bank | Own only | Own picks | Main other sources |
|---|---:|---:|---:|---|
| dial-turn | 37 | 35 | 98.9% | |
| disassemble | 74 | 75 | 98.1% | |
| drawer-open | 87 | 84 | 78.3% | handle-pull 21% |
| hammer | 75 | 72 | 91.0% | |
| handle-pull | 51 | 51 | 99.6% | |
| plate-slide-back | 100 | 100 | 99.7% | |
| plate-slide | 100 | 100 | 100% | |
| push-wall | 88 | 86 | 76.3% | pick-place-wall 10%, sweep 9% |
| reach | 33 | 32 | 99.5% | |
| sweep-into | 52 | 49 | 68.8% | bin-picking 15%, sweep 6%, hand-insert 5% |

## Offline check

Expert `retrieval_test` windows of the 10 tasks (6,150 queries, no rollouts). Top-1 and top-3 come from the query's own
task 100% of the time, for **both** the held-out key and raw pooled Last-H with no compressor.

This check used `banks/shared_m50.npz` (35 tasks, 1,750 episodes, 31,261 windows), which is not the rollout bank: the
two share 350 episodes.

## Limits

- The held-out key cannot be credited alone. Raw features also pick the own task offline, and they were not run in
  rollouts with this bank.
- The no-memory and own-only numbers come from Xing's runs on different hardware. Own-only was not rerun because the
  shared-bank result was within 3 points of it.
- The 10 tasks are held out from key training only. The VLA saw them.

## Files

- `results/general_task_benchmark/holdout10_shared_bank/<task>.jsonl`: one row per episode, with success and the source
  task counts of its picks.
- `code/eval_holdout10_shared_bank.py`: the eval. It runs on top of `origin/main` (`006d215`), from `scripts/`. The bank
  file it builds is not committed.
- `code/holdout_shared_pickcheck.py`: the offline check. It imports `load_key` from `scripts/eval_libero_steering.py`,
  which is not committed.
- `data/holdout_shared_pickcheck.json`: per-task offline results.
