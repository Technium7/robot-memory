# Action saturation

The migrated bank has 31261 windows of length 50. XYZ entries outside [-1, 1] are 0.2196 of stored commands. Gripper entries outside [-1, 1] are 0.0000. Steps with any clipped command dimension are 0.5752. Five-step prefixes containing a clipped command are 0.6851.

The absolute clipping correction has mean 0.4026 and max 23.6199. The raw XYZ 99th percentile is 10.000. After clipping, the largest absolute command is 1.000.

Step saturation by window phase: early 0.589, middle 0.578, late 0.560.

On five-step prefixes with both sides moving, the median direction cosine is 0.9995 and the median angle change is 1.87 degrees. The 90th percentile angle change is 25.8 degrees and the mean is 9.92 degrees. Clipping makes 0 moving prefixes stationary. Longer horizons move the median angle to 4.23 degrees at 10 steps, 5.15 at 16, and 7.63 at 50. The 90th percentile at 50 steps is 53.9 degrees.

Five-step normalized DTW nearest-neighbor distance changes from 0.210 to 0.106 on 800 cross-task queries. The same nearest neighbor is kept on 0.405 of queries. Mean Spearman correlation of the distance vectors is 0.752. Top-10 overlap is 0.443 and top-50 overlap is 0.489.

| Task | Raw NN DTW | Clipped NN DTW | Same NN | Top-50 overlap |
|---|---:|---:|---:|---:|
| assembly-v3 | 0.143 | 0.103 | 0.830 | 0.821 |
| peg-insert-side-v3 | 0.478 | 0.089 | 0.370 | 0.593 |
| stick-push-v3 | 0.108 | 0.080 | 0.210 | 0.286 |
| plate-slide-v3 | 0.135 | 0.121 | 0.100 | 0.200 |

Normalization statistics were not refit. The original bank file is unchanged.
