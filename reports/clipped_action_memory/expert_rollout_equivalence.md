# Expert rollout equivalence

Each pair resets the same seed and runs the scripted expert. One rollout steps the raw command. The other steps the explicitly clipped command. Rendering is not compared.

| Task | Seed | Steps | Success | Max EE abs | Max object abs | Max reward abs |
|---|---:|---:|---|---:|---:|---:|
| stick-push-v3 | 50580 | 500/500 | False/False | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| assembly-v3 | 50580 | 500/500 | True/True | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| plate-slide-v3 | 50580 | 500/500 | True/True | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| peg-insert-side-v3 | 50364 | 500/500 | False/False | 0.000e+00 | 0.000e+00 | 0.000e+00 |

Explicit clipping reproduces the raw rollout on these episodes.
