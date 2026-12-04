# Intention t≤0.1-off on remaining holdout-10 (PCA-8 E50)

Nested PCA-8 E50, frozen SmolVLA, `intention_k3` (cosine top-3, five-step direction, steer-25 mask, weight 1.0), velocity steering with gamma=0 at t≤0.1. The three diffusion-ablation tasks reuse the existing `intention_steer_t01` jsonl. RtS-adapted is the existing cosine top-10 + DTW elite softmax + t0=0.6 eval, not a re-run and not a published VLAC reproduction.

| Task | Split | Base A20 | Ours PCA-8 | RtS-adapted | t≤0.1 off |
|---|---|---:|---:|---:|---:|
| `dial-turn-v3` | ablation | 33/100 | 27/100 | 34/100 | 27/100 |
| `disassemble-v3` | remaining | 46/100 | 72/100 | 70/100 | 69/100 |
| `drawer-open-v3` | remaining | 85/100 | 87/100 | 88/100 | 93/100 |
| `hammer-v3` | ablation | 66/100 | 75/100 | 62/100 | 65/100 |
| `handle-pull-v3` | remaining | 7/100 | 59/100 | 23/100 | 49/100 |
| `plate-slide-back-v3` | remaining | 92/100 | 100/100 | 100/100 | 99/100 |
| `plate-slide-v3` | remaining | 100/100 | 100/100 | 100/100 | 100/100 |
| `push-wall-v3` | remaining | 79/100 | 91/100 | 85/100 | 88/100 |
| `reach-v3` | ablation | 44/100 | 27/100 | 44/100 | 39/100 |
| `sweep-into-v3` | remaining | 29/100 | 52/100 | 46/100 | 49/100 |

Macro over the remaining seven: Base A20 0.626, Ours PCA-8 0.801, RtS-adapted 0.731, Intention t≤0.1 off 0.781.
Macro over the all ten: Base A20 0.581, Ours PCA-8 0.690, RtS-adapted 0.652, Intention t≤0.1 off 0.678.

