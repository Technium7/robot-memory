# Online candidate oracles

Development episodes, the original thirty per task. The expert action selects the memory inside each candidate set and is never executed. Memory weight is 1. These are not deployable retrieval methods. `B20` and `OG` are the published baseline and global oracle. `O50` is the earlier visual top-50 oracle.

| Candidates | Success | 95% interval | Rescued | Lost | McNemar p | Mean steps | Retrieval ms | Episode DTW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 50.4% | 45.0–55.8% | 0 | 0 |  | 288 | 0 |  |
| Visual 50 | 54.2% | 50.0–58.3% | 51 | 42 | 0.407 | 268 | 15.0 | 1.769 |
| Union 25+25 | 65.0% | 59.6–70.4% | 55 | 20 | 6.5e-5 | 228 | 5.0 | 0.873 |
| Action 50 | 60.8% | 55.0–66.7% | 40 | 15 | 0.0010 | 246 | 0.1 | 1.152 |
| Union 50+50 | 68.3% | 63.3–73.3% | 60 | 17 | 8.9e-7 | 211 | 5.0 | 0.821 |
| Visual 100 | 62.5% | 57.5–67.5% | 55 | 26 | 0.0017 | 238 | 14.9 | 0.969 |
| Visual 500 | 72.5% | 67.9–77.5% | 65 | 12 | 5.9e-10 | 195 | 15.1 | 0.673 |
| Visual 1000 | 73.3% | 67.9–78.8% | 65 | 10 | 5.2e-11 | 193 | 15.3 | 0.636 |
| Global oracle | 75.0% | 70.0–80.4% | 67 | 8 | 1.0e-12 | 186 | 22.2 | 0.270 |

A 25+25 union has about the same number of candidates as visual top-50 and gains 10.8 points. A 50+50 union beats visual top-100, 68.3% against 62.5%. The action path is adding memories, not just a longer visual list. Visual top-1000 reaches 73.3%, 1.7 points below the global oracle. Searching a thousand candidates adds about 15 ms, close to the visual top-50 cost.

| Task | Base | Visual 50 | Union 25+25 | Action 50 | Union 50+50 | Visual 100 | Visual 500 | Visual 1000 | Global |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stick-push | 9 | 22 | 19 | 17 | 25 | 25 | 28 | 24 | 22 |
| sweep-into | 6 | 11 | 10 | 11 | 9 | 7 | 8 | 12 | 15 |
| hand-insert | 11 | 22 | 23 | 19 | 24 | 23 | 26 | 24 | 25 |
| pick-place-wall | 10 | 28 | 26 | 16 | 28 | 28 | 27 | 27 | 26 |
| coffee-push | 22 | 17 | 18 | 22 | 19 | 17 | 21 | 22 | 22 |
| assembly | 18 | 0 | 17 | 18 | 19 | 9 | 17 | 18 | 21 |
| plate-slide | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 |
| peg-insert-side | 15 | 0 | 13 | 13 | 10 | 11 | 17 | 19 | 19 |

Assembly is the dual-path result. Visual top-50 scores 0/30. The 50+50 union scores 19/30, next to the global oracle at 21/30. Action-only top-50 already returns to the baseline, 18/30. On those rollouts the visual oracle's selected memories are dominated by `disassemble-v3`. The union instead selects `push-v3`, `hand-insert-v3`, and `peg-unplug-side-v3`. The missing assembly memories are motion-compatible and visually unlike the query, including the opposite-direction twin.

Peg-insert does not follow that pattern. The action union stays at 10/30 to 13/30, below the baseline of 15/30. Visual top-1000 matches the global oracle at 19/30. Peg's usable memories are in the visual bank once the shortlist is large. Fifty action candidates do not find them.

Stick-push's 50+50 union scores 25/30, above the global oracle's 22/30. The expert-distance choice is not the success-maximizing choice on every task. Sweep-into stays short of the oracle at every restricted set, 12/30 at visual top-1000 against 15/30 globally. Coffee-push's global oracle only ties the baseline, and the shorter visual lists lose successes.

The expert chunk was complete on every logged replan in these arms. Realistic selection, without that expert, is the remaining measurement. Direction and L2 selection inside the 50+50 union are running at memory weight 0.5. Compressor training stays deferred: a visual shortlist of 1000 already reaches 73.3% when the expert may choose inside it, and the open question is whether a non-privileged score can pick that memory.
