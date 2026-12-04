# Cross-task prefix steering and motion smoothness

The frozen SmolVLA, the existing cross-task EMA compressor, and the shared 50-episode bank were not retrained. Memory from the evaluated task is excluded. Environment and flow-noise seeds match across arms. The duty cycle is the fraction of executed positions inside the steering mask. The action expert still attends across the whole 50-step chunk, so the remaining positions are not independent of the steered ones.

Results: `results/cross_task_smoothness`.

## Success

| Arm | Replan | Prefix | Retrieval | Duty cycle | Macro | Bootstrap 95% | Mean steps | Episodes |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| A3 | 20 | 10 | top1 | 50.0% | 36.3% | 31.2%–41.2% | 342 | 240 |
| A5 | 20 | 5 | top1 | 25.0% | 40.4% | 35.8%–45.4% | 325 | 240 |
| A6 | 20 | 4 | top1 | 20.0% | 45.8% | 40.8%–50.8% | 303 | 240 |
| A8 | 20 | 5 | uniform | 25.0% | 46.2% | 41.2%–51.7% | 301 | 240 |
| A9 | 20 | 5 | softmax | 25.0% | 46.2% | 41.2%–51.7% | 301 | 240 |
| B20 | 20 | 0 | none | 0.0% | 50.4% | 45.0%–55.8% | 288 | 240 |
| O1 | 20 | 5 | oracle | 25.0% | 75.0% | 70.0%–80.4% | 186 | 240 |
| O2 | 20 | 10 | oracle | 50.0% | 68.3% | 63.7%–73.3% | 211 | 240 |

## Reading

Shortening the directly steered prefix raises success from 36.3% at 10 steps to 40.4% at 5 and 45.8% at 4. The unsteered 20-step VLA is at 50.4%. Coverage of each chunk is part of the loss, and the gain is monotonic in this range. It is not the whole loss. The 4-step arm is still below the frozen VLA, and its paired test does not separate the two. The 10-step and 5-step top-1 arms are significantly worse than the baseline.

Uniform and cosine-weighted top-3 both reach 46.2%, above top-1 at the same 5-step prefix (40.4%) and below the baseline (50.4%). The top-3 cosine spread averages about 0.004, so a temperature of 0.05 is effectively uniform and the temperature grid from 0.01 to 0.2 would not change the blend. The three chunks still disagree: prefix variance is about 0.50 and the effective number of candidates stays near 3. Blending lowers the replanning-boundary jump and the direction-reversal rate relative to top-1. That is a real reduction in retrieval jitter, and it is not enough to beat the frozen VLA. The residual gap is compatibility of the retrieved motion, not the averaging arithmetic.

Oracle retrieval at a 5-step prefix reaches 75.0%, and the 10-step oracle reaches 68.3%. Both beat the frozen VLA. A compatible prior helps even when it covers half of the executed positions, so the failure of realistic 10-step steering is not explained by prefix length alone. Mean exponents are about 0.51 for realistic retrieval and 0.50 for the oracle, because the top cosine is about 0.94. The gap from 40.4% to 75.0% at the same prefix is retrieval quality, not the steering schedule. The matched-exponent rerun is not needed to see that.

The gain is also task-specific. Sweep-into and hand-insert improve under realistic memory. Assembly, peg-insert-side, and coffee-push lose successes, and plate-slide is already solved by the baseline. A macro that hides that split is not a reason to scale the same retrieval to all 35 tasks.

What this leaves closed: the 35-task evaluation, a temperature sweep, and smooth masks. The mask-boundary jump is smaller than the replanning-boundary jump, so the hard cutoff is not the discontinuity that tracks the loss. The justified next blending test is consensus filtering, because tied cosines are being averaged across incompatible XYZ displacements. Sparse intervention is a secondary question about timing. It does not address the oracle gap.

This rerun records trajectories the earlier screen did not save. On the same 240 episodes the unsteered result is 50.4%, against 47.9% in the published replan-20 screen, and the 10-step top-1 result is 36.3%, against 37.5%. Ten baseline episodes and eleven steered episodes disagree, including a few successes whose lengths differ, which is consistent with nondeterministic GPU kernels rather than a protocol change. Comparisons below use this rerun, because every arm shares its seeds and its code path.

A smoother policy that loses successes is not an improvement. No realistic arm beats the matched 20-step VLA, so the 35-task evaluation stays closed.
