# Realistic clipping ablation

Development episodes `[0:30]`. This is the memory-held-out protocol, not strict unseen-task transfer. Visual top-50, one selected memory, memory weight 0.5, replan 20, steering prefix 5, horizon 50, and 10 flow steps. The one-shot intention reranks the visual shortlist. No expert information is used at deployment.

R-RR is the existing bounded-intention method. The other arms change the intention comparison, the steering prior, or both. Clipped intention denormalizes the one-shot estimate, clips the four command dimensions to `[-1, 1]`, and compares that direction with candidates transformed the same way. The flow state and the intermediate velocities are not clipped.

Paired counts use the published unsteered B20 baseline, 50.4% on these seeds.

| ID | Intention | Prior | Success | 95% CI | Rescued | Lost | McNemar p | Mean steps |
|---|---|---|---:|---|---:|---:|---:|---:|
| RRR | Raw direction | Raw | 57.9% | 52.1%–64.2% | 30 | 12 | 0.00792 | 256 |
| RCR | Clipped direction | Raw | 55.8% | 50.4%–62.1% | 24 | 11 | 0.041 | 264 |
| RRC | Raw direction | Clipped | 55.0% | 49.2%–60.8% | 26 | 15 | 0.117 | 267 |
| RCC | Clipped direction | Clipped | 55.0% | 49.6%–60.8% | 20 | 9 | 0.0614 | 268 |
| RL2C | Clipped L2 | Clipped | 56.7% | 51.2%–62.9% | 26 | 11 | 0.0201 | 261 |

Against the matched raw method, none of the clipped arms improves success:

| Comparison | Episodes gained | Episodes lost | McNemar p |
|---|---:|---:|---:|
| RCR vs RRR | 10 | 15 | 0.424 |
| RRC vs RRR | 5 | 12 | 0.143 |
| RCC vs RRR | 7 | 14 | 0.189 |
| RL2C vs RRR | 11 | 14 | 0.690 |

R-RR itself differs from the earlier published 56.2% run on 12 of 240 episodes (8 gained, 4 lost, p=0.388). The first selected memory matches that run on 39 of 240 episodes. The one-shot intention depends on the flow sample, so the matched comparison is the one inside this run.

| Task | B20 | RRR | RCR | RRC | RCC | RL2C |
|---|---:|---:|---:|---:|---:|---:|
| stick-push-v3 | 9/30 | 14/30 | 13/30 | 12/30 | 11/30 | 13/30 |
| sweep-into-v3 | 6/30 | 8/30 | 8/30 | 10/30 | 8/30 | 11/30 |
| hand-insert-v3 | 11/30 | 17/30 | 16/30 | 14/30 | 15/30 | 14/30 |
| pick-place-wall-v3 | 10/30 | 16/30 | 15/30 | 15/30 | 14/30 | 15/30 |
| coffee-push-v3 | 22/30 | 21/30 | 22/30 | 22/30 | 22/30 | 21/30 |
| assembly-v3 | 18/30 | 18/30 | 20/30 | 18/30 | 20/30 | 19/30 |
| plate-slide-v3 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 |
| peg-insert-side-v3 | 15/30 | 15/30 | 10/30 | 11/30 | 12/30 | 13/30 |

Clipping the direction helps assembly by two episodes and costs peg-insert-side five episodes under a raw prior. The macro does not move.

Episode-macro motion summaries stay close together. Lower action magnitude is not treated as an improvement.

| Arm | RMS Δa | RMS Δ²a | Replan boundary | RMS jerk | Path length (m) |
|---|---:|---:|---:|---:|---:|
| RRR | 0.273 | 0.403 | 0.454 | 323 | 0.828 |
| RCR | 0.270 | 0.400 | 0.442 | 321 | 0.857 |
| RRC | 0.274 | 0.406 | 0.456 | 329 | 0.851 |
| RCC | 0.269 | 0.398 | 0.446 | 328 | 0.846 |
| RL2C | 0.272 | 0.404 | 0.432 | 329 | 0.835 |
