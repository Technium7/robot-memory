# Oracle distance and steering-prior ablation

Development episodes `[0:30]`, memory weight 1.0, replan 20, steering prefix 5, horizon 50, and 10 flow steps. The global oracle selects an existing memory. The live expert action is never executed. O-RR uses the original raw normalized commands for both the distance and the steering prior.

Paired counts use the published unsteered B20 baseline on the same seeds.

| ID | Distance | Prior | Success | 95% CI | Rescued | Lost | McNemar p | Mean steps | Mean distance |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| ORR | Raw DTW | raw prior | 72.9% | 67.5%–78.3% | 64 | 10 | 8.96e-11 | 193 | 0.399 |
| OCR | Clipped DTW | raw prior | 74.2% | 68.8%–79.2% | 67 | 10 | 1.7e-11 | 189 | 0.115 |
| ORC | Raw DTW | clipped prior | 74.2% | 68.8%–79.2% | 66 | 9 | 7.66e-12 | 189 | 0.389 |
| OCC | Clipped DTW | clipped prior | 77.1% | 71.7%–82.1% | 70 | 6 | 6.31e-15 | 176 | 0.114 |
| OL2C | Clipped L2 | clipped prior | 76.2% | 70.8%–81.7% | 66 | 4 | 1.65e-15 | 181 | 0.025 |

## Per-task success

| Task | B20 | ORR | OCR | ORC | OCC | OL2C |
|---|---:|---:|---:|---:|---:|---:|
| stick-push-v3 | 9/30 | 22/30 | 20/30 | 20/30 | 23/30 | 23/30 |
| sweep-into-v3 | 6/30 | 14/30 | 16/30 | 19/30 | 19/30 | 19/30 |
| hand-insert-v3 | 11/30 | 24/30 | 24/30 | 24/30 | 25/30 | 23/30 |
| pick-place-wall-v3 | 10/30 | 26/30 | 27/30 | 26/30 | 26/30 | 25/30 |
| coffee-push-v3 | 22/30 | 21/30 | 26/30 | 22/30 | 25/30 | 25/30 |
| assembly-v3 | 18/30 | 19/30 | 16/30 | 19/30 | 19/30 | 21/30 |
| plate-slide-v3 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 |
| peg-insert-side-v3 | 15/30 | 19/30 | 19/30 | 18/30 | 18/30 | 17/30 |

O-CR changes only the retrieval metric. O-RC changes only the steering prior. O-CC uses clipped commands for both. O-L2C replaces DTW with time-aligned squared L2 on the clipped normalized command. Mean distance is the episode-pooled retrieval distance in that arm's own units, so L2 is not comparable to DTW.

Against the matched raw oracle, clipped DTW alone rescues 16 episodes and loses 13 (p=0.711). A clipped prior with raw DTW rescues 13 and loses 10 (p=0.678). Using clipped commands for both rescues 20 and loses 10 (p=0.099). Clipped L2 rescues 22 and loses 14 (p=0.243). The point estimate favors executable commands on both the distance and the prior, and the paired test does not clear 0.05.

O-RR selects the same memory as the published global oracle on the first replan of all 240 episodes, and the first-replan DTW matches exactly. Later replans diverge on 102 episodes and success differs on 9, for a net of five fewer successes than the earlier 75.0% run. The factorial comparison above is the matched one.

