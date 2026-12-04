# Assembly and peg-insert candidate failures

This note uses held-out expert windows. It is not the live rollout comparison. The action path here sees the expert displacement, which is the ceiling for a perfect intention. Live states, the one-shot VLA intention, and whether the global-oracle memory actually raises success are still open.

On assembly, visual top-50 contains no near-oracle memory in these 100 windows. The expert-direction top-50 is closer than visual top-50 on 72 windows, and the 50+50 union DTW falls from 0.391 to 0.172 against a global DTW of 0.143. The missing assembly memories are outside the visual shortlist and are recoverable from the five-step direction when that direction is known exactly.

On peg-insert-side, the median global-oracle rank is 140, so many expert windows already place the nearest memory inside a few hundred visual neighbors. The best visual-200 and the 50+50 union have almost the same DTW, 0.696 and 0.700, against a global DTW of 0.478. Direction search does not close that remaining gap. Expert-window rank is also a poor proxy for the earlier online result, where the top-50 oracle scored 0/30 while the global oracle scored 19/30.

| Task | Median rank | Visual 50 | Action 50 | Union 50+50 | Visual 200 | Global |
|---|---:|---:|---:|---:|---:|---:|
| assembly-v3 | 2292 | 0.391 | 0.269 | 0.172 | 0.282 | 0.143 |
| peg-insert-side-v3 | 140 | 0.987 | 0.925 | 0.700 | 0.696 | 0.478 |

## Development rollouts

With the expert choosing inside the candidate set, assembly goes from 0/30 at visual top-50 to 19/30 in the 50+50 union. The global oracle is 21/30. The visual selections are dominated by `disassemble-v3`. The union selections shift to `push-v3`, `hand-insert-v3`, and `peg-unplug-side-v3`.

Peg-insert stays below its baseline of 15/30 in the action union (10/30 at 50+50). Visual top-1000 matches the global oracle at 19/30. The live comparison is in `online_candidate_oracles.md`.

