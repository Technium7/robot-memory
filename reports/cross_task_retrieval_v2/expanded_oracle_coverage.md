# Expanded visual oracle coverage

Same expert windows and five-step DTW. These rows use only the visual compressor.

| Shortlist | DTW | Recovery | Near oracle |
|---|---:|---:|---:|
| 50 | 0.374 | 0.638 | 0.362 |
| 100 | 0.328 | 0.731 | 0.450 |
| 200 | 0.295 | 0.794 | 0.529 |
| 500 | 0.262 | 0.862 | 0.624 |
| 1000 | 0.240 | 0.909 | 0.765 |
| 2000 | 0.227 | 0.957 | 0.844 |
| 5000 | 0.218 | 0.985 | 0.955 |

Global oracle DTW: 0.210. Visual top-5000 reaches 0.218, so a very large visual shortlist nearly closes the expert-window distance gap. Top-1000 is the first shortlist whose mean DTW is within 0.03 of the oracle.

On the development rollouts, with the expert choosing inside the shortlist, visual top-100 succeeds on 62.5% of episodes, top-500 on 72.5%, and top-1000 on 73.3%. The global oracle is 75.0%. The episode-level numbers are in `online_candidate_oracles.md`.

Expert-window coverage is not rollout success. Assembly's median global-oracle rank is in the thousands, and its visual top-50 near-oracle count is zero. Peg-insert's expert-window rank is much better, while its earlier online top-50 oracle still scored 0/30. A larger shortlist has to be tested on live states before it is treated as a substitute for a new representation.

