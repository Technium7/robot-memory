# Cosine in the steering exponent

These two Last-H top-1 runs are the baselines for later comparisons. They retrieve the same chunk. The fixed-square baseline uses `beta = 1` and `gamma(t) = t^2`. The cosine-exponent baseline uses `gamma(t) = t^(1 + max(0, cosine))` and does not multiply by `beta`. A cosine of 1 reproduces `t^2`. A cosine of 0 reproduces `t`.

| Condition | Successes | Rate | 95% Wilson interval |
|---|---:|---:|---|
| Last-H top-1, beta = 1, gamma = t^2 | 85/100 | 0.850 | [0.767, 0.907] |
| Last-H top-1, gamma = t^(1+max(0, cosine)) | 84/100 | 0.840 | [0.756, 0.899] |

The cosine-exponent run gains 1 episode the base case misses and loses 2 the base case solves. Mean exponent over retrieved chunks is 1.975, so the schedule stays close to `t^2`.
