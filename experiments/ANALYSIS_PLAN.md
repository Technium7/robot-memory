# Pre-registered analysis

Written before any multi-seed job. Phases 1–3 are not run: the section 4–6 estimate is about 149 GPU-hours and exceeds the 48-hour cap (`experiments/RECON.md`). This file is the analysis that those phases would have used. No table below is filled from a new run.

All numbers come from episode jsonl. Do not type a rate into a table by hand.

## Primary comparisons

Each one is a paired mean difference with a 95% interval.

- **P1.** E50 minus unsteered, macro-average over the 35 eval tasks.
- **P2, matched stored size.** On the 10 held-out tasks: E10+A100 minus E110, and E10+A50 minus E60.
- **P3, cold start.** On the 10 held-out tasks: A100-only minus E10+A100, and A100-only minus unsteered.
- **P4.** Ours minus full RtS at E50, on the 35 tasks and on the 10 held-out tasks.

## Secondary

- Per-task standard deviation across seeds.
- Number of tasks improved and number degraded, with an interval.
- Share of the net gain that comes from the three tasks with the largest gain.
- Experience cost: calibration rollouts plus acquisition attempts. Report the attempt count, not only the number of stored successes.

Report conditions where the method loses. Do not drop a seed or a task after seeing the result.

## Statistics

Hierarchical bootstrap, 10,000 resamples. Resample seeds, then tasks, then episodes. Pair conditions on the shared `eval_seed` so the same evaluation episodes are compared.

Also report the across-seed mean and a t interval for the macro-average. The sample size of that interval is the number of seeds, not the number of episodes.

McNemar's test is only for a single seed's paired episodes. The headline uncertainty is the seed-level interval.

The current logs are one seed. They can support a McNemar comparison and a within-task bootstrap. They cannot support the seed-level interval. Do not present the one-seed interval as if it were the multi-seed interval.

## What is not claimed from the existing logs

The section 0 table matches the committed one-seed jsonl (delta 0 on unsteered, E50, and E10+A50 for the 10 held-out tasks). That is a reproduction check. It is not P1–P4, and it is not a noninferiority result. No acceptable loss was pre-specified.
