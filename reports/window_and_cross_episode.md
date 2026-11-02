# DTW window and cross-episode loss

The training base remains horizon 16 with same-episode pairs allowed. Horizon 20, horizon 50, and the cross-episode loss are comparisons, not replacements. Both columns use Last-H top-1 on the same 856 stored chunks and the same 100 episodes. The fixed-square baseline is `beta = 1`, `gamma = t^2`. The cosine-exponent baseline is `gamma = t^(1 + max(0, cosine))`. Horizon 20 and horizon 50 change only the future-action length inside the DTW loss. Windows without that many future steps are dropped: horizon 20 keeps 3135/3335 training windows, and horizon 50 keeps 1640/3335. Cross-episode training keeps the 16-step window and removes every same-episode pair from the soft target and the embedding softmax. The deployed action chunk stays 50 steps.

| Training | Fixed square | Cosine exponent |
|---|---|---|
| Horizon 16, same-episode pairs allowed | 85/100 [0.767, 0.907] | 84/100 [0.756, 0.899] |
| Horizon 20 | 85/100 [0.767, 0.907] | 86/100 [0.779, 0.915] |
| Horizon 50 | 79/100 [0.700, 0.858] | 79/100 [0.700, 0.858] |
| Horizon 16, cross-episode loss | 80/100 [0.711, 0.867] | 83/100 [0.745, 0.891] |

Horizon 20: validation DTW 0.1030 at epoch 32, tau_A 2.1529.
Horizon 50: validation DTW 0.0837 at epoch 44, tau_A 0.6027.
Horizon 16, cross-episode loss: validation DTW 0.0872 at epoch 30, tau_A 2.3408.

A new rate inside both baseline intervals is not a separated gain on 100 episodes.
