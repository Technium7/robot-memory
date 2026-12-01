# Random-memory control for own-task steering

Does steering help because it retrieves the right memory, or because any expert action from the right task pushes the
policy in a useful direction? This control keeps everything in `default_m50` fixed and changes only how the memory is
chosen.

**Setting.** Frozen SmolVLA, the EMA compressor, and the shared 50-episode bank. Steering uses flow weight 1 over the
full chunk with replan 50. Each run covers the first 50 `online_eval` episodes of all 35 evaluation tasks, 1,750
episodes per arm. Every arm uses the same episode ids and noise seeds as base and `default_m50`, so all comparisons are
paired.

| Arm | How the memory is chosen at each replan |
|---|---|
| Base | no steering |
| Default (`default_m50`) | top-1 by EMA cosine over the whole shared bank |
| Same task (`same_task_m50`) | top-1 by EMA cosine, restricted to the task's own 50 episodes |
| Random, matched timestep (`random_own_matched_m50`) | a random own-task episode, at the window whose timestep is nearest the current rollout step |
| Random, any timestep (`random_own_any_m50`) | a uniformly random own-task window: random episode, random timestep |

The random arms fix the exponent at the default arm's nominal value, `p = steering_exponent(r)`. The default arm divides
by the retrieval cosine, but its own-task cosines are about 0.99, so steering strength matches. Only the choice of
memory differs.

## Result

| Arm | Success | vs base: rescued / lost | p (McNemar) |
|---|---:|---:|---:|
| Base | 33.3% | | |
| **Default** | **55.0%** | 520 / 140 | 3e-52 |
| Same task | 54.4% | | |
| Random, matched timestep | 24.7% | 204 / 353 | 3e-10 (worse) |
| Random, any timestep | 8.3% | 58 / 495 | 2e-87 (worse) |

Head to head:

| Comparison | Only first / only second succeeds | p |
|---|---:|---:|
| Default vs random, matched timestep | 616 / 87 | 5e-99 |
| Default vs random, any timestep | 847 / 30 | 9e-209 |
| Same task vs random, matched timestep | 604 / 85 | 3e-97 |
| Random matched vs random any | 356 / 68 | 4e-48 |

## Takeaways

1. **Choosing the right memory is what helps.** With the same steering strength, a random window from the correct task
   drops success from 33% to 8%. On 14 of the 35 tasks it reaches at most 1 of 50.
2. **Matching the phase is not enough either.** A random own-task episode at the matched timestep recovers part of the
   loss (8% → 25%) but stays below base. The retrieved memory also has to match this episode's scene (object and goal
   positions), and the learned key is what finds that episode.
3. **Default and same-task retrieval are equal** (55.0% vs 54.4%). With the task's own memories in the bank, cosine
   retrieval nearly always picks them.
4. **Reach is the exception.** Default steering hurts there (7/50 vs 17/50 base), and random matched-timestep steering
   hurts less (14/50). This fits the earlier reading that default retrieval on reach picks demos whose goal is elsewhere.

## Per task (successes out of 50, sorted by base)

| Task | Base | Default | Same task | Random, matched | Random, any |
|---|---:|---:|---:|---:|---:|
| handle-pull-side | 0 | 20 | 20 | 2 | 3 |
| dial-turn | 1 | 7 | 7 | 5 | 2 |
| lever-pull | 1 | 4 | 4 | 1 | 0 |
| stick-pull | 1 | 23 | 24 | 0 | 0 |
| soccer | 2 | 13 | 12 | 4 | 2 |
| pick-place | 3 | 7 | 8 | 3 | 0 |
| basketball | 4 | 13 | 13 | 0 | 0 |
| stick-push | 4 | 46 | 46 | 27 | 4 |
| handle-pull | 5 | 16 | 15 | 1 | 0 |
| pick-place-wall | 7 | 29 | 29 | 10 | 1 |
| pick-out-of-hole | 8 | 10 | 10 | 4 | 0 |
| plate-slide-back | 10 | 46 | 47 | 31 | 2 |
| hand-insert | 11 | 20 | 19 | 6 | 3 |
| shelf-place | 11 | 12 | 11 | 0 | 0 |
| faucet-close | 12 | 46 | 47 | 37 | 9 |
| coffee-pull | 13 | 20 | 20 | 10 | 2 |
| reach | 17 | 7 | 6 | 14 | 10 |
| window-open | 17 | 23 | 23 | 14 | 15 |
| sweep-into | 18 | 28 | 28 | 2 | 5 |
| box-close | 20 | 26 | 24 | 18 | 0 |
| assembly | 21 | 35 | 34 | 7 | 0 |
| peg-unplug-side | 21 | 35 | 35 | 8 | 4 |
| peg-insert-side | 22 | 14 | 14 | 0 | 0 |
| push-back | 23 | 29 | 28 | 13 | 1 |
| plate-slide | 24 | 50 | 50 | 36 | 8 |
| hammer | 27 | 36 | 35 | 19 | 2 |
| sweep | 27 | 46 | 46 | 10 | 4 |
| bin-picking | 28 | 39 | 38 | 3 | 0 |
| drawer-open | 28 | 32 | 32 | 31 | 8 |
| disassemble | 31 | 42 | 42 | 21 | 0 |
| coffee-push | 32 | 40 | 39 | 14 | 11 |
| door-lock | 32 | 44 | 46 | 13 | 14 |
| push | 32 | 35 | 31 | 9 | 5 |
| reach-wall | 32 | 29 | 29 | 30 | 22 |
| push-wall | 37 | 40 | 40 | 30 | 8 |

## Reproduce

```bash
python scripts/eval_own_random.py --limit 50 --workers 4 --worker $W   # W = 0..3, one process each
```

Output goes to `results/general_task_benchmark/ema_conditions/random_own_{any,matched}_m50/<task>.jsonl`. Base, default
and same-task rows are the existing `online/<task>/base.jsonl` and `ema_conditions/{default,same_task}_m50` logs,
restricted to the same 50 episode ids.
