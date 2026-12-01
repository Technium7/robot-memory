# Holdout EMA target-task memory sizes

Same 10 seed-42 holdout tasks. Compressor is the 40-task EMA Last-H. Method `intention_k3` is the better one-memory retrieval from `ema_holdout10_one_memory`. Nested same-task prefixes from the re-embedded m300 pools, seed 0. Replan 20. Frozen SmolVLA.

| Task | Tier | n=1 | n=5 | n=10 | n=50 | n=100 |
|---|---|---:|---:|---:|---:|---:|
| `dial-turn-v3` | hard | 38/100 | 37/100 | 34/100 | 35/100 | 38/100 |
| `disassemble-v3` | medium | 63/100 | 63/100 | 76/100 | 75/100 | 83/100 |
| `drawer-open-v3` | medium | 64/100 | 75/100 | 81/100 | 84/100 | 81/100 |
| `hammer-v3` | hard | 17/100 | 53/100 | 63/100 | 72/100 | 63/100 |
| `handle-pull-v3` | hard | 1/100 | 28/100 | 32/100 | 51/100 | 63/100 |
| `plate-slide-back-v3` | hard | 87/100 | 100/100 | 100/100 | 100/100 | 100/100 |
| `plate-slide-v3` | medium | 92/100 | 100/100 | 99/100 | 100/100 | 100/100 |
| `push-wall-v3` | medium | 38/100 | 65/100 | 81/100 | 86/100 | 85/100 |
| `reach-v3` | very_hard | 20/100 | 34/100 | 35/100 | 32/100 | 32/100 |
| `sweep-into-v3` | medium | 37/100 | 36/100 | 42/100 | 49/100 | 51/100 |

Macro: n=1 0.457, n=5 0.591, n=10 0.643, n=50 0.684, n=100 0.696.
Gains vs n=1: n=5 +0.134, n=10 +0.186, n=50 +0.227, n=100 +0.239.

