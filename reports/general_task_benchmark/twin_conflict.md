# Opposite-twin memory conflict

Three task pairs share a scene but move the object in opposite directions:

- plate-slide ↔ plate-slide-back
- coffee-push ↔ coffee-pull
- push ↔ push-back

Two questions:

1. If both twins are in memory, does retrieval follow the right one?
2. If only the wrong twin is available, does its memory drag the arm the wrong way?

**Setting.** This is the `default_m50` protocol unchanged:

- EMA compressor, shared 50-episode bank, top-1 retrieval.
- `p = clip(r / cosine, 0.05, 2)`, flow weight 1, replan 50.
- Episodes: the first 30 `online_eval` episodes of each task, with the same ids and noise seeds as base and `default_m50`.

Only the memory filter changes:

| Condition | Memory available |
|---|---|
| Default | all 35 tasks in the shared bank |
| Both twins | the task and its opposite twin only |
| Wrong twin only | the opposite twin only |

## Result (successes out of 30)

| Task | Base | Default | Both twins | Own-task picks (both) | Wrong twin only |
|---|---:|---:|---:|---:|---:|
| plate-slide | 15 | 30 | 30 | 100% | 10 |
| plate-slide-back | 6 | 28 | 28 | 99% | 0 |
| coffee-push | 20 | 23 | 25 | 89% | 2 |
| coffee-pull | 6 | 9 | 10 | 68% | 1 |
| push | 20 | 24 | 24 | 95% | 9 |
| push-back | 13 | 22 | 20 | 98% | 0 |
| **Total (180)** | **80** | **136** | **137** | | **22** |

"Own-task picks" is the mean fraction of steered chunks whose memory came from the task itself.

Paired over all 180 episodes:

| Comparison | Only first / only second succeeds | p (McNemar) |
|---|---:|---:|
| Both twins vs default | 5 / 4 | 1.0 |
| Both twins vs base | 68 / 11 | 4e-11 |
| Wrong twin only vs base | 7 / 65 | 7e-13 |

## Takeaways

1. **With both twins available, retrieval picks the right one.** Own-task picks are 89–100% on five tasks, and success
   matches default steering (137 vs 136).
2. **Coffee-pull is the weak case.** Only 68% of its picks are its own, the lowest of the six, and it gains least from
   steering in any condition (6 → 9–10 of 30).
3. **Wrong memory actively hurts.** With only the opposite twin, success falls from 80 to 22 of 180, well below no
   steering. Plate-slide-back and push-back go to 0 of 30.

This is direct evidence that the retrieved memory drives the arm's motion: change the memory and the arm follows it,
even when that is wrong.

## Videos

`scripts/render_steering_pairs.py` re-renders a logged episode twice, unsteered and steered, from the same scene and
flow noise. It writes a side-by-side mp4. The steered panel is annotated per chunk with the memory's source task, demo
episode, timestep, retrieval cosine and exponent. Seven clips are in `results/videos/`, indexed in `index.json`:

- three rescues: stick-push, faucet-close, handle-pull-side;
- two harms: reach, box-close;
- two wrong-twin episodes: plate-slide-back steered by plate-slide, coffee-pull steered by coffee-push.

Six of the seven re-render the logged outcome. The exception is box-close: in the logged run base succeeds in 251
steps, but in the re-render it fails. GPU reruns are not bit-exact, and long episodes drift the most.

## Reproduce

```bash
python scripts/eval_twin_conflict.py --device cuda            # both conditions, 6 tasks x 30
python scripts/render_steering_pairs.py --device cuda \
  --pair stick-push-v3 stick-push-v3-000580 default rescue \
  --pair plate-slide-back-v3 plate-slide-back-v3-000580 only:plate-slide-v3 wrong_twin
```

Results go to `results/general_task_benchmark/twin_conflict/{both,twin_only}/<task>.jsonl`. Each row logs the source
task of every steered chunk.
