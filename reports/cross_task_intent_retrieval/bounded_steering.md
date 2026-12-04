# Bounded steering strength

The prior weight is \(\lambda_m m_k t^a\). The exponent \(a\) is the task base rate. \(\lambda_m\) scales that schedule. Zero is the unsteered policy, already matched by the probe. One is the existing masked steerer, which is the I1 and global-oracle rows. The new runs change only \(\lambda_m\).

Direction reranking uses the top 50. The oracle row selects from the whole cross-task bank. Replan 20, steering prefix 5, eight tasks, 30 development episodes.

| Arm | \(\lambda_m\) | Macro | Bootstrap 95% | Rescued | Lost | McNemar p |
|---|---:|---:|---:|---:|---:|---:|
| Unsteered | 0 | 50.4% | 45.0%–55.8% | — | — | — |
| Direction, full | 1 | 54.2% | 48.3%–60.0% | 38 | 29 | 0.328 |
| Direction | 0.25 | 54.6% | 48.8%–60.4% | 18 | 8 | 0.0755 |
| Direction | 0.50 | 56.2% | 50.4%–62.5% | 27 | 13 | 0.0385 |
| Direction | 0.75 | 56.2% | 50.8%–62.1% | 33 | 19 | 0.0704 |
| Global oracle | 1 | 75.0% | 70.0%–80.4% | 67 | 8 | 1.01e-12 |
| Global oracle | 0.50 | 67.5% | 62.1%–72.9% | 47 | 6 | 5.81e-09 |

| Task | Base | I1 | 0.25 | 0.50 | 0.75 | Oracle | Oracle 0.50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| stick-push-v3 | 9 | 12 | 12 | 12 | 13 | 22 | 16 |
| sweep-into-v3 | 6 | 12 | 7 | 9 | 7 | 15 | 9 |
| hand-insert-v3 | 11 | 17 | 15 | 15 | 18 | 25 | 21 |
| pick-place-wall-v3 | 10 | 18 | 13 | 16 | 17 | 26 | 23 |
| coffee-push-v3 | 22 | 18 | 22 | 20 | 18 | 22 | 22 |
| assembly-v3 | 18 | 12 | 19 | 19 | 18 | 21 | 20 |
| plate-slide-v3 | 30 | 30 | 30 | 30 | 30 | 30 | 30 |
| peg-insert-side-v3 | 15 | 11 | 13 | 14 | 14 | 19 | 21 |

## Reading

Halving the memory weight is the first realistic setting that beats the unsteered baseline on the paired test: 56.2%, 27 rescues and 13 losses, p = 0.038. Full-strength direction reranking rescued more episodes (38) and lost more (29), and the net was not distinguishable from the baseline. Weight 0.25 preserves coffee-push and assembly and gives up most of the sweep-into gain. Weight 0.75 keeps more of the hand-insert and pick-place-wall gains and loses more baseline successes.

The global oracle moves the other way. Cutting its weight from 1 to 0.5 drops success from 75.0% to 67.5%. A correct memory benefits from the full schedule. A memory chosen by the current intention does better with a lighter one.

The gap to the full oracle is still 18.8 points at the best realistic weight. Bounded steering changes how hard a retrieved memory pushes. It does not put the missing assembly and peg memories into the candidate list.
