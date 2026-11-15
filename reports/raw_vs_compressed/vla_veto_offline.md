# Direction veto from the base VLA's intent, offline

14 tasks, held-out setting (own task removed from the bank). Bank 10764 windows,
queries 4206 windows from 20 `retrieval_test` episodes per task. The VLA chunk is the unsteered
SmolVLA sample at the same observation. Direction is the summed xyz motion over the first H steps.

## 1. Does the base VLA point the right way?

Direction cosine between the VLA's chunk and the true expert chunk (1 = same way, -1 = opposite).

| Task | Base success | H=10 | H=25 | H=50 | Share pointing the wrong way (H=25) |
|---|---:|---:|---:|---:|---:|
| push-wall | 0.78 | 0.96 | 0.98 | 0.98 | 0% |
| reach-wall | 0.61 | 0.89 | 0.94 | 0.97 | 0% |
| disassemble | 0.61 | 0.93 | 0.96 | 0.92 | 0% |
| coffee-push | 0.56 | 0.96 | 0.97 | 0.93 | 0% |
| plate-slide | 0.47 | 0.99 | 0.98 | 1.00 | 0% |
| sweep-into | 0.39 | 0.97 | 0.99 | 0.99 | 0% |
| coffee-pull | 0.35 | 0.98 | 0.99 | 0.99 | 0% |
| assembly | 0.34 | 0.96 | 0.98 | 0.98 | 0% |
| hand-insert | 0.15 | 0.92 | 0.95 | 0.94 | 0% |
| plate-slide-back | 0.13 | 0.96 | 0.97 | 0.98 | 0% |
| pick-place-wall | 0.12 | 0.93 | 0.98 | 0.98 | 0% |
| stick-push | 0.08 | 0.98 | 0.99 | 0.99 | 0% |
| stick-pull | 0.06 | 0.81 | 0.89 | 0.90 | 1% |
| pick-place | 0.04 | 0.93 | 0.94 | 0.89 | 0% |

## 2. Retrieval with a direction veto (H=25, held out)

Rates other than abstain are over the queries the rule steers. `oracle_*` vetoes with the true chunk: the best a
perfect intent signal could do.

| Rule | Abstain | Error | Direction | Twin queries: from twin | Twin queries: abstain | Good-borrow queries: from good source | Good-borrow queries: abstain |
|---|---:|---:|---:|---:|---:|---:|---:|
| scene | 0% | 1.114 | 0.36 | 95% | 0% | 99% | 0% |
| agree_10 | 0% | 1.005 | 0.43 | 93% | 0% | 99% | 0% |
| agree_20 | 0% | 0.973 | 0.44 | 92% | 0% | 98% | 0% |
| veto_0_10 | 14% | 1.116 | 0.50 | 92% | 28% | 99% | 0% |
| veto_0_50 | 11% | 1.129 | 0.49 | 92% | 25% | 99% | 0% |
| veto_0.5_10 | 30% | 0.940 | 0.59 | 90% | 37% | 99% | 9% |
| veto_0.5_50 | 22% | 0.997 | 0.58 | 90% | 33% | 98% | 3% |
| oracle_0_10 | 14% | 1.116 | 0.50 | 92% | 27% | 99% | 0% |
| oracle_0_50 | 11% | 1.128 | 0.49 | 92% | 25% | 99% | 0% |
| oracle_0.5_10 | 30% | 0.938 | 0.60 | 91% | 38% | 99% | 10% |
| oracle_0.5_50 | 22% | 0.989 | 0.59 | 90% | 34% | 98% | 3% |

Reference: the base VLA's own chunk has error 0.303 against the true chunk (first 4 dimensions, the
Meta-World action; bank chunks are zero beyond them, so their errors above are already 4-dimensional).
