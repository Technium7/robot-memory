# Intention diffusion ablations (PCA-8 E50)

Tasks where nested PCA-8 intention or RtS-adapted lagged unsteered Base A20. New arms keep `intention_k3` (cosine top-3, five-step direction, steer-25 mask, weight 1.0) on nested PCA-8 E50. `intention_rts_init` replaces velocity steering with RtS t0=0.6 mixing and 6 unsteered Euler steps (plus one t=1 intention evaluation). `intention_steer_t02` / `intention_steer_t01` keep velocity steering but set gamma=0 at t≤0.2 or t≤0.1 (10 Euler evals; the chain then lands at t=0). `rts_top10_dtw` is cosine top-10 + DTW elite softmax on PCA-8, with our velocity steering (no t0 mix, no intention rerank).

| Task | Base A20 | Ours PCA-8 | RtS-adapted | Intention+RtS init | t≤0.2 off | t≤0.1 off | Top-10 DTW + steer |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dial-turn-v3` | 33/100 | 27/100 | 34/100 | 31/100 | 29/100 | 27/100 | 27/100 |
| `hammer-v3` | 66/100 | 75/100 | 62/100 | 60/100 | 62/100 | 65/100 | 62/100 |
| `reach-v3` | 44/100 | 27/100 | 44/100 | 44/100 | 37/100 | 39/100 | 33/100 |

Macro over these three tasks: Base A20 0.477, Ours PCA-8 0.430, RtS-adapted 0.467, Intention+RtS init 0.450, Intention t≤0.2 off 0.427, Intention t≤0.1 off 0.437, Top-10 DTW + steer 0.407.

