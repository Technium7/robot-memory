# Cosine rank and mean-centered retrieval

The compressor is the shared Last-H checkpoint `86053208b500a28dc0f99ca17ba6acfe6c0b7b32c9aa0684533290119dcf1848`, trained on push-wall, peg-insert-side, and bin-picking. The bank is the 200-episode peg-insert-side memory, 4968 windows from 200 demonstrations. Action similarity is normalized DTW on the 16-step training horizon and the 4 stored action dimensions. Two windows from the same episode overlap when their start times differ by less than 16. Those pairs are excluded. A cross-episode pair does not overlap.

## Spearman correlation

The coefficient is Spearman rank correlation between cosine and negative DTW. Pooled correlation counts each unordered pair once. Per-query correlation ranks every window's partners, then averages those coefficients. A value near 1 means the embedding order matches the action order.

| Pairs | Unordered pairs | Pooled Spearman | Queries | Mean per-query | Median per-query | 10th percentile |
|---|---:|---:|---:|---:|---:|---:|
| Non-overlapping | 12324324 | 0.889 | 4968 | 0.868 | 0.888 | 0.779 |
| Cross-episode | 12266105 | 0.889 | 4968 | 0.868 | 0.888 | 0.779 |
| Same episode, non-overlapping | 58219 | 0.851 | 4968 | 0.797 | 0.839 | 0.558 |

Cross-episode pooled Spearman is 0.889. The mean per-query coefficient on those pairs is 0.868, and the 10th percentile is 0.779. Every window has a positive cross-episode coefficient.

## Mean-centered cosine

Bank embeddings are L2-normalized, the mean vector is subtracted, and the residuals are L2-normalized again. The mean direction has length 0.917 before centering and 0.131 after. Length near 1 means the raw positive cosines share one direction.

| Embedding | Mean-direction length | Min | 1st percentile | Median | Mean | Max | Fraction below 0 | Fraction above 0.9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uncentered | 0.917 | 0.484 | 0.614 | 0.841 | 0.842 | 1.000 | 0.000 | 0.330 |
| Mean-centered | 0.131 | -0.769 | -0.597 | -0.097 | 0.017 | 1.000 | 0.565 | 0.030 |

## Retrieval

Queries are the 40 `retrieval_test` episodes (948 windows). They do not appear in the bank. Recall@1 is the fraction of queries whose cosine neighbor is the DTW neighbor. The centered query uses the bank mean, not the query mean. The bank rows below retrieve inside the 200-episode bank and forbid same-episode partners, so an overlapping window cannot be chosen.

| Score | Mean DTW | Recall@1 | Recall@5 | Mean top-1 cosine |
|---|---:|---:|---:|---:|
| Retrieval test, uncentered | 0.3247 | 0.104 | 0.257 | 0.997 |
| Retrieval test, mean-centered | 0.3254 | 0.100 | 0.259 | 0.975 |
| Bank cross-episode, uncentered | 0.3205 | 0.067 | 0.212 | 0.997 |
| Bank cross-episode, mean-centered | 0.3190 | 0.067 | 0.211 | 0.976 |

The held-out mean DTW changes by less than 0.005 and recall@1 by less than 0.01. That is not a reason to replace the uncentered cosine.

The same held-out pairs, ranked rather than reduced to the top-1 neighbor: per-query Spearman is 0.863 uncentered and 0.694 after centering. Removing the shared direction makes the ordering worse, which agrees with leaving the retrieval score uncentered.

## Closed-loop success

The same 100 `online_eval` episodes, the same shared checkpoint, the same 200-episode bank, `beta = 1`, and `gamma(t) = t^0.5`. Centering subtracts the bank mean from the normalized query and from every bank embedding, then L2-normalizes again. The retrieved chunk is still the top-1 neighbor. The result is `results/multitask/peg_memory/steering/m200_centered/last_h_m200_centered.json`.

| Retrieval | Successes | Rate | 95% Wilson interval | Mean steps |
|---|---:|---:|---|---:|
| Uncentered | 55/100 | 0.550 | [0.452, 0.644] | 300 |
| Mean-centered | 52/100 | 0.520 | [0.423, 0.615] | 310 |

On the shared episode ids, centering succeeds where the uncentered run fails in 5 episodes and fails where the uncentered run succeeds in 8. The Wilson intervals overlap, so 100 episodes do not separate 52 from 55. Centering does not raise the success rate. The mean top-1 cosine during these rollouts is 0.900.

## Retrain with a centering-native loss

The table above subtracts a mean from an already trained uncentered compressor. The retrains below put centering inside each training step: every batch is L2-normalized, the batch mean is subtracted, and the vectors are L2-normalized again before the soft-DTW loss. The optional rigid run uses that same centered embedding for the xyz-shift and z-rotation head. After the best weights are restored, the saved center is the mean of normalized `compressor_train` embeddings. Rollouts subtract that checkpoint mean from the query and from the reembedded 200-episode bank. Action chunks, windows, the 100 `online_eval` episodes (`peg-insert-side-v3-000330` through `000429`), `beta = 1`, and `gamma(t) = t^0.5` match the uncentered baseline.

| Retrieval | Successes | Rate | 95% Wilson interval | Mean steps | Rescued | Lost |
|---|---:|---:|---|---:|---:|---:|
| Uncentered shared Last-H | 55/100 | 0.550 | [0.452, 0.644] | 300 | — | — |
| Retrained, centering in the loss | 52/100 | 0.520 | [0.423, 0.615] | 314 | 14 | 17 |
| Retrained, centering plus rigid correction | 13/100 | 0.130 | [0.078, 0.210] | 446 | 7 | 49 |

Rescued and lost are counted against the uncentered run on the same episode ids. Centering-native training selects epoch 27 with validation DTW 0.2227 (`results/multitask/centered/steering/shared_last_h_centered/last_h_m200.json`). The mean top-1 cosine during those rollouts is 0.788, lower than the uncentered 0.988, and the success rate is still 52/100. The intervals overlap 55/100. Training with the centering loss does not raise success over the uncentered compressor, and it matches the post-hoc bank-mean result above.

Adding the rigid head selects epoch 50 with validation DTW 0.2085 (`results/multitask/centered/steering/shared_last_h_centered_rigid/last_h_m200.json`). Success falls to 13/100. That interval is separated from 55/100. The head loses 49 of the uncentered successes and rescues 7. Mean top-1 cosine during those rollouts is 0.727. The validation DTW numbers are not comparable to the uncentered shared validation DTW of 0.1759, because the retrained scores are computed after centering. Success on the shared 100 episodes is the comparison.

## EMA-centered training

This run subtracts a stopped exponential moving average inside each training step, instead of the current batch mean. The mean is initialized on a deterministic task-balanced sample of `compressor_train`, updated only after a finite optimizer step, and never reset between epochs. Momentum is 0.99. The soft-DTW targets, temperatures, and 64-D Last-H architecture are unchanged. Validation and rollout subtract the EMA mean saved with the selected weights. The result is `results/multitask/ema_centered/steering/shared_last_h_ema/last_h_m200.json`.

| Retrieval | Successes | Rate | 95% Wilson interval | Mean steps | Rescued | Lost |
|---|---:|---:|---|---:|---:|---:|
| Uncentered shared Last-H | 55/100 | 0.550 | [0.452, 0.644] | 300 | — | — |
| EMA-centered training | 56/100 | 0.560 | [0.462, 0.653] | 296 | 13 | 12 |

The selected checkpoint is epoch 71, validation retrieval DTW 0.1741. That is close to the uncentered shared validation DTW of 0.1759. The EMA mean itself is long, norm 0.996, but the centered validation cosine stays high: off-diagonal cosine 0.814 at the selected epoch, and mean top-1 cosine 0.987 during rollout. The Wilson interval overlaps 55/100. Training against the stopped EMA mean does not raise success over the uncentered compressor.

