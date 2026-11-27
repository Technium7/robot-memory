# Online comparison

Development episodes `[0:30]`, memory weight 0.5, replan 20, steering prefix 5, horizon 50, and 10 flow steps. The selector reranks the frozen visual top-50. The asymmetric retriever returns its own top-1. Neither method uses the expert at deployment. Paired counts use the published unsteered B20 baseline. The matched raw-direction run from the clipping study, RRR, is the realistic reference at 57.9%.

| Method | Success | 95% CI | Rescued | Lost | McNemar p | Mean steps | Versus RRR |
|---|---:|---|---:|---:|---:|---:|---|
| Distilled selector | 54.2% | 48.8%–60.0% | 26 | 17 | 0.222 | 272 | 10 gained, 19 lost, p=0.136 |
| Asymmetric top-1 | 52.1% | 46.2%–57.5% | 28 | 24 | 0.678 | 281 | 17 gained, 31 lost, p=0.0595 |

| Task | B20 | Direction | Selector | Asymmetric |
|---|---:|---:|---:|---:|
| stick-push-v3 | 9/30 | 14/30 | 9/30 | 9/30 |
| sweep-into-v3 | 6/30 | 8/30 | 7/30 | 10/30 |
| hand-insert-v3 | 11/30 | 17/30 | 15/30 | 15/30 |
| pick-place-wall-v3 | 10/30 | 16/30 | 17/30 | 11/30 |
| coffee-push-v3 | 22/30 | 21/30 | 22/30 | 21/30 |
| assembly-v3 | 18/30 | 18/30 | 17/30 | 22/30 |
| plate-slide-v3 | 30/30 | 30/30 | 30/30 | 30/30 |
| peg-insert-side-v3 | 15/30 | 15/30 | 13/30 | 7/30 |

The selector's offline advantage does not appear on these rollouts. It returns stick-push to the baseline and does not beat direction on any task by more than one episode. The asymmetric retriever raises assembly from 18/30 to 22/30 and sweep-into from 8/30 to 10/30, and it drops peg-insert-side from 15/30 to 7/30. The macro is below both the baseline and direction reranking.

Episode-macro motion stays close to direction reranking for the selector (RMS action difference 0.273, path length 0.839 m). The asymmetric rollouts are slightly longer and less smooth (path length 0.887 m, RMS jerk 351 against 323 for direction), with lower success.

These runs do not replace five-step direction reranking. The selector was distilled on demonstration states, so the remaining test of this idea is the same scorer trained on frozen-VLA rollout states. That collection was not started.
