# Realistic selection inside the candidate union

Development episodes, thirty per task. No scripted expert is used to choose the memory. Memory weight is 0.5. `S_I1_50` is the existing visual top-50 list reranked by intention direction, the previous best realistic method.

| Method | What it selects | Success | 95% interval | Rescued | Lost | McNemar p | Mean steps |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline | unsteered | 50.4% | 45.0–55.8% | 0 | 0 |  | 288 |
| Direction, visual 50 | existing reranker | 56.2% | 50.4–62.5% | 27 | 13 | 0.0385 | 263 |
| Direction, union 50+50 | `RD50` | 40.0% | 35.4–44.6% | 16 | 41 | 0.0013 | 331 |
| L2, union 50+50 | `RL50` | 46.2% | 41.2–51.7% | 20 | 30 | 0.203 | 304 |
| Direction, action 50 | `RA50` | 36.3% | 31.7–40.8% | 12 | 46 | 8.2e-6 | 344 |
| L2, visual 500 | `RV500` | 44.6% | 39.6–50.0% | 20 | 34 | 0.076 | 308 |

The same 50+50 union reaches 68.3% when the expert chooses inside it. Direction selection on that union falls to 40.0% and is worse than the unsteered policy. L2 selection on the union, and L2 selection inside the visual top 500, also stay below the baseline. The visual top 500 reaches 72.5% only when the expert makes the choice. The candidate sets contain useful memories. None of these scores can pick them.

Direction selection almost ignores the visual half of the union: 3,995 of 4,011 replans keep an action-path memory, and 16 keep a visual one. The action path was already the top direction matches, so sorting the union again by direction returns the action-path top-1. That is why `RD50` behaves like action-only retrieval. L2 does use both paths, 1,658 visual and 2,048 action, and is the least harmful of the new arms. It still does not beat the baseline.

| Task | Base | Direction visual 50 | Direction union | L2 union | Direction action | L2 visual 500 |
|---|---:|---:|---:|---:|---:|---:|
| stick-push | 9 | 12 | 3 | 10 | 10 | 15 |
| sweep-into | 6 | 9 | 11 | 8 | 0 | 0 |
| hand-insert | 11 | 15 | 6 | 14 | 6 | 16 |
| pick-place-wall | 10 | 16 | 6 | 15 | 6 | 14 |
| coffee-push | 22 | 20 | 24 | 22 | 24 | 21 |
| assembly | 18 | 19 | 0 | 0 | 0 | 0 |
| plate-slide | 30 | 30 | 30 | 30 | 30 | 30 |
| peg-insert-side | 15 | 14 | 16 | 12 | 11 | 11 |

Assembly is the clearest failure. The expert finds a useful memory in this union and scores 19/30. Every realistic score scores 0/30. Sweep-into is the one task where union direction helps, 11/30 against a baseline of 6/30, and action-only direction scores 0/30 there. Coffee-push rises to 24/30 under direction selection. Those task gains do not offset the assembly collapse.

Retrieval stays near 5 ms. The new arms are rougher than the existing direction reranker: union direction has RMS action difference 0.322 and replan-boundary gap 0.660, against 0.272 and 0.446 for visual top-50 direction reranking.

The existing visual top-50 direction reranker remains the best realistic method, at 56.2% on these episodes and 57.1% on the fresh validation slice. A larger candidate set raises the restricted oracle and does not raise realistic success. The missing piece is a selector that is not the direction score already used to build the action list.
