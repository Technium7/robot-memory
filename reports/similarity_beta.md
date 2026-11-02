# Cosine similarity as the steering weight

The proposal sets `beta = max(0, cos(z_now, z_r))` and `gamma(t) = beta * s_flow(t)`. The retrieved chunk `A_c` is unchanged. The cosine scales how strongly the flow field points at that chunk. The first table uses `s_flow(t) = t^2`. The baseline there uses `beta = 1` on the same top-1 retrieval.

| Condition | Successes | Rate | 95% Wilson interval | Mean beta |
|---|---:|---:|---|---:|
| Last-H top-1, beta = 1 | 85/100 | 0.850 | [0.767, 0.907] |  |
| Last-H top-1, beta = max(0, cosine) | 82/100 | 0.820 | [0.733, 0.883] | 0.988 |
| Full H top-1, beta = 1 | 81/100 | 0.810 | [0.722, 0.875] |  |
| Full H top-1, beta = max(0, cosine) | 82/100 | 0.820 | [0.733, 0.883] | 0.982 |

Retrieved cosines on these banks are usually above 0.9, so `beta` stays close to 1. A rate inside the other condition's Wilson interval is not a separated difference on 100 episodes.

## Last-H schedule with beta = max(0, cosine)

Same Last-H top-1 bank, same 100 episodes, and the same per-chunk cosine beta. Only `s_flow(t)` changes. `sqrt` is `t^0.5`, `early` is `t`, and `square` is `t^2`.

| Schedule | gamma | Successes | Rate | 95% Wilson interval |
|---|---|---:|---:|---|
| sqrt | t^0.5 | 80/100 | 0.800 | [0.711, 0.867] |
| early | t | 82/100 | 0.820 | [0.733, 0.883] |
| square | t^2 | 82/100 | 0.820 | [0.733, 0.883] |

Relative to `t^2`: `sqrt` succeeds where `t^2` fails in 7 episodes and fails where `t^2` succeeds in 9; `early` succeeds where `t^2` fails in 6 episodes and fails where `t^2` succeeds in 6. Overlapping Wilson intervals mean 100 episodes do not separate these schedules.
