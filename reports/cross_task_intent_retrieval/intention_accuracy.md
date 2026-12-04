# Intention accuracy on rollout states

The probe executes the frozen VLA with memory weight zero. At each replan it compares the one-shot clean action, `x_1 - v(x_1, t=1)`, with the scripted expert rolled from the current simulator state. Invalid expert chunks are omitted. The first four episodes of each task also record a full 10-step denoising of the same noise, and four extra noise samples on the first replan. Full-denoise columns therefore cover that subset only.

| Task | Median first-20 L2 vs B20 | Used |
|---|---:|---|
| assembly-v3 | 0.034 | yes |
| coffee-push-v3 | 0.000 | yes |
| hand-insert-v3 | 0.057 | yes |
| peg-insert-side-v3 | 0.080 | yes |
| pick-place-wall-v3 | 0.043 | yes |
| plate-slide-v3 | 0.035 | yes |
| stick-push-v3 | 0.056 | yes |
| sweep-into-v3 | 0.096 | yes |

### First replan of each episode

| Horizon | Queries | XYZ L2 | Displacement error | Magnitude error | Direction | Gripper | Full-denoise direction |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 240 | 0.324 | 0.324 | 0.365 | 0.769 | 0.123 | 0.617 |
| 5 | 240 | 0.281 | 1.284 | 1.533 | 0.830 | 0.104 | 0.759 |
| 10 | 240 | 0.250 | 1.942 | 2.739 | 0.872 | 0.098 | 0.806 |
| 16 | 240 | 0.234 | 2.187 | 3.372 | 0.917 | 0.143 | 0.891 |
| 25 | 240 | 0.237 | 2.612 | 3.384 | 0.935 | 0.159 | 0.943 |

### Later replans, one mean per episode so a long failure does not dominate

| Horizon | Queries | XYZ L2 | Displacement error | Magnitude error | Direction | Gripper | Full-denoise direction |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 240 | 1.087 | 1.087 | 1.810 | 0.445 | 0.832 | 0.634 |
| 5 | 240 | 1.062 | 5.220 | 8.748 | 0.493 | 0.836 | 0.620 |
| 10 | 240 | 1.023 | 9.830 | 16.453 | 0.523 | 0.833 | 0.609 |
| 16 | 240 | 1.000 | 14.773 | 24.389 | 0.523 | 0.813 | 0.567 |
| 25 | 240 | 0.953 | 20.785 | 31.856 | 0.505 | 0.771 | 0.537 |

The later-replan table collapses 3179 replans to 240 episode means before averaging.

Across 32 first replans with extra flow-noise samples, five-step direction std is 0.035 and displacement-magnitude std is 0.284.

Expert chunks rejected on the retained tasks: 121 of 3540 replans (3.4%).

