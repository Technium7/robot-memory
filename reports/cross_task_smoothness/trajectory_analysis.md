# Trajectory diagnostics

Representative episodes are paired with the baseline at the same replan interval. Rescued episodes succeed only with memory. Lost episodes succeed only without it. Object positions are stored for offline inspection and are not inputs to retrieval or steering.

Figures are under `figures/`. Oracle replans store a memory index and a source task. They do not store a source episode id, so the episode-switch cell for those arms is left blank.

| Arm | Variance | Effective candidates | Rejected | Task switch | Episode switch | Index Jaccard | Plan change |
|---|---:|---:|---:|---:|---:|---:|---:|
| A3 | 0 | 1 | 0 | 0.403 | 0.6919 | 0.2389 | 1.01 |
| A5 | 0 | 1 | 0 | 0.4357 | 0.7335 | 0.2125 | 0.7413 |
| A6 | 0 | 1 | 0 | 0.4575 | 0.7571 | 0.1938 | 0.7158 |
| A8 | 0.5037 | 3 | 0 | 0.4702 | 0.7484 | 0.1949 | 0.7364 |
| A9 | 0.5032 | 2.993 | 0 | 0.4744 | 0.7571 | 0.189 | 0.737 |
| O1 | — | — | — | 0.6895 | — | 0.1579 | 0.6081 |
| O2 | — | — | — | 0.7615 | — | 0.1114 | 0.885 |
