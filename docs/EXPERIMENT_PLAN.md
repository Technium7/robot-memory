# Cursor task: statistical rigor, controls, and a real RtS comparison

Paste this whole file as the first message (or save it as `docs/EXPERIMENT_PLAN.md` and point Cursor at it). Work in **Plan mode first**: read the repo, answer the Phase 0 questions, report estimated compute, and only then run long jobs.

## 0. Context

The repo implements a **training-free episodic memory that steers a frozen SmolVLA policy** (`lerobot/smolvla_metaworld`) on Meta-World:

- Keys: PCA-8 of the policy's 960-D vision-language prefix features.
- Retrieval: top-3 nearest windows, then direction reranking using the first flow-matching prediction.
- Steering: velocity-field blending throughout sampling.
- Banks: `E{n}` = n scripted-expert demos per task; `A{n}` = n autonomously acquired successful episodes per task; `E10+A100` = ten expert seed demos plus 100 own successes.
- Eval roster: 35 tasks, with a 10-task held-out subset not used to fit the PCA projection. 100 episodes per task.

The current evidence is **one seed, one memory draw, one acquisition stream**. Reference numbers from the manuscript (use them only as reproduction checks, never as targets to tune toward):

| Condition | 35 tasks | 10 held-out |
|---|---|---|
| Unsteered | 46.3 | 58.1 |
| E50, direction rerank (default) | 57.3 | 69.0 |
| E10 | – | 54.9 |
| E10 + A50 (887 attempts) | – | 67.0 |
| E10 + A100 (1,685 attempts) | – | 69.5 |
| E100 | – | 70.2 |
| RtS-adapted (stripped baseline) | – | 65.2 |

## 1. Ground rules (apply to every phase)

1. **Read before writing.** Discover the actual module names, config system, and entry points. The names in this file are placeholders. Do not refactor method code. Do not change any method hyperparameter.
2. **No tuning on evaluation data.** Define three disjoint seed ranges and enforce them with assertions:
   - `TUNE_SEEDS`: used for any RtS hyperparameter tuning.
   - `EVAL_SEEDS`: the fixed episode set shared by every condition (so comparisons are paired).
   - `CONFIRM_SEEDS`: a fresh episode set, touched once, at the end, with a frozen config committed and git-tagged first.
3. **Independent random factors.** Keep these as separate seeds: `memory_seed` (which expert demos are drawn), `acq_seed` (autonomous rollouts: env resets and sampling noise), `eval_seed` (evaluation episodes), and `calib_seed` (the 60 per-task calibration rollouts used for r_q).
4. **Log per episode, to disk, append-only, resumable.** One JSONL row per episode with: `run_id, method, bank_spec, memory_seed, acq_seed, calib_seed, eval_seed, task, episode_idx, env_seed, success, steps, latency_ms, flow_evals, bank_eps, bank_windows, git_commit, timestamp`. All tables come from these logs only. **Never type a number into a table by hand.** If a run crashes, it must resume without redoing finished episodes.
5. **Report everything**, including conditions where the method loses. Do not drop seeds or tasks after seeing results.
6. **Ambiguity:** make the most conservative choice, document it in `experiments/ASSUMPTIONS.md`, and continue. Put blocking questions in `experiments/QUESTIONS.md`.
7. **Compute check:** before any long job, time a 5-episode probe and print an estimated total wall-clock and cost. Stop and report if it exceeds 48 GPU-hours.

## 2. Pre-registered analysis (write this to `experiments/ANALYSIS_PLAN.md` before running anything)

Primary comparisons, each reported as a paired mean difference with 95% CI:

- **P1:** E50 minus unsteered, macro-average over 35 tasks.
- **P2 (matched size):** E10+A100 minus E110, and E10+A50 minus E60, on the 10 held-out tasks.
- **P3 (cold start):** A100-only minus E10+A100, and A100-only minus unsteered, on the 10 held-out tasks.
- **P4:** ours minus full RtS at E50, on 35 tasks and on the 10 held-out tasks.

Secondary: per-task seed standard deviation, number of tasks improved or degraded with CI, share of net gain from the top-3 tasks, total experience cost (calibration plus acquisition attempts).

Statistics:

- Hierarchical (cluster) bootstrap over seeds, then tasks, then episodes, 10,000 resamples, paired across conditions via shared `eval_seed`s.
- Also report the across-seed mean ± t-interval (n = number of seeds) for the macro-average.
- McNemar's test is only for single-seed paired episodes. The headline uncertainty is the seed-level interval.

## 3. Phase 0: reconnaissance and reproduction (stop and report after this)

1. Map the repo: how banks are built, where acquisition happens, whether evaluation writes to memory (keep behavior identical; if eval is frozen, keep it frozen), and how the "RtS-adapted" baseline is implemented.
2. Write `experiments/RECON.md`: entry points, config keys, current seed handling, and every place where a seed is implicit (e.g. `np.random.seed(0)`). Fix implicit seeds by threading explicit seeds through. This is the one allowed refactor, and it must not change behavior under the old default seed. Prove it by reproducing a prior result bit-for-bit or within one episode.
3. Reproduce at least these reference points with the existing seed and report the deltas against the table in section 0: unsteered (10 held-out), E50 (10 held-out), E10+A50 acquisition yield.
4. Report the estimated compute for sections 4 to 6.

## 4. Phase 1: multi-seed with confidence intervals

- **Seeds:** K = 5 (minimum 3). For each seed, re-draw the memory bank and re-run acquisition from scratch.
- **Nested banks per seed** (assert nestedness in a unit test): E10 ⊂ E50 ⊂ E100 and E10 ⊂ E60 ⊂ E110, with the same ordering within a seed. The A50 checkpoint must be a prefix of the A100 stream (record the attempt index of each success).
- **Conditions per seed**, 10 held-out tasks: unsteered (shared across seeds, run once on `EVAL_SEEDS`), E10, E50, E100, E60, E110, E10+A50, E10+A100, A-only checkpoints from section 5.
- **Fixed-bank 35-task result:** E50 per seed (3,500 episodes per seed per method). Unsteered once.
- **Rough budget:** about 9,000 episodes per seed for the 10-task matrix (about 45,000 for 5 seeds) and 17,500 per method for the 35-task E50 run. Replace with the measured estimate.
- **r_q calibration:** re-draw the 60 rollouts per task per seed with `calib_seed` and count them toward experience cost.

## 5. Phase 2: matched-size and cold-start controls

**B1, matched stored size.** For each seed compare, on identical memory draws:

| Autonomous arm | Matched expert arm |
|---|---|
| E10 + A50 (60 stored episodes) | E60 |
| E10 + A100 (110 stored episodes) | E110 |

Log both episode count and window count per bank. Windows may differ; report the matched comparison on episodes and show windows alongside.

**B2, cold start (no expert data).** Start with an **empty bank**. Roll out the policy, and insert each successful episode into the bank online, so steering switches on as soon as the bank is non-empty. Checkpoint at 50 and 100 successes. Cap attempts at 1,000 per task. If the cap is hit first, evaluate with the bank as it stands and set `reached_target=false`. Report the attempts needed and which tasks never bootstrapped. Use the same evaluation protocol as every other arm.

**B3, optional if time allows:** (a) seed-size sweep E ∈ {0, 1, 3, 5, 10} followed by A100; (b) a success-filtering control that fills the bank with unfiltered rollouts of the same count instead of successes only.

## 6. Phase 3: a real RtS comparison

The RtS implementation is public (`https://github.com/ZJC25127/Retrieve-then-Steer`, paper arXiv 2605.10094). The existing "RtS-adapted" baseline omits progress filtering, confidence-adaptive initialization, and the online success memory, so it is not a comparison against the published system.

1. Read the RtS paper and repo. Check their license. Produce `experiments/RTS_COMPONENTS.md`: a checklist of every component of the published system, what the current repo baseline implements, and what is missing. Check which policy and benchmark the official code targets (it may be a different VLA and benchmark from ours).
2. Vendor their code under `third_party/rts/` at a **pinned commit hash**, with attribution and license. Do not copy it into method code silently.
3. **Route A (do first):** implement full RtS on SmolVLA + Meta-World, following the paper and their code, with each component as a toggle: progress filtering, adaptive initialization, online success memory. Report three variants: full RtS, RtS-adapted (as in the current paper), and ours.
4. **Fairness:** same banks (E50 fixed; and the expanding E10 → autonomous protocol, where each method fills its own bank from its own successful rollouts). Same replan schedule and `EVAL_SEEDS`. **Equal tuning budget** for both methods on `TUNE_SEEDS` only. Record the grid and the winning config before touching `EVAL_SEEDS`.
5. **Route B (only if A is done and compute allows):** run the official RtS code unmodified on its native benchmark first to verify the reproduction against their reported numbers. State plainly if the reproduction does not match. Then port ours to their stack and compare there.
6. Document every deviation from the published RtS in `experiments/RTS_DEVIATIONS.md`. If anything cannot be implemented faithfully, say so; do not approximate silently.

## 7. Deliverables

- `experiments/configs/` (one config per condition, committed before runs)
- `experiments/logs/*.jsonl` (raw, untouched after writing)
- `experiments/analysis/aggregate.py` and `stats.py` (read logs only)
- `experiments/results/`:
  - `T1_headline_ci.csv`: unsteered vs E50 on 35 and 10 tasks, with CIs.
  - `T2_expanding_bank_matched.csv`: E10, E10+A50/A100, E60/E110, A-only, E50/E100, with CIs and attempts.
  - `T3_rts_comparison.csv`: full RtS, RtS-adapted, ours.
  - `T4_per_task_seed_std.csv`
  - `F1_forest_plot.pdf`: paired differences P1 to P4 with 95% CIs.
- `experiments/REPORT.md`: numbers computed from the logs, plus LaTeX table snippets I can paste. A short "what changed versus the single-seed claims" section. Do **not** edit `main.tex`.

## 8. Acceptance checks (all must pass)

- Reproduction within noise of the section 0 reference numbers, or a documented explanation.
- Unit tests pass: seed-range disjointness, bank nestedness (expert and autonomous prefixes), shared `eval_seed`s across conditions, resume-without-duplication.
- A smoke run (2 tasks × 5 episodes × 2 seeds) completes end to end and produces every table.
- Every reported number traces to rows in `logs/`.
- The `CONFIRM_SEEDS` evaluation is run once, at the end, with a git-tagged frozen config, and reported separately from the `EVAL_SEEDS` results.
