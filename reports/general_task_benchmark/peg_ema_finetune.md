# Peg-insert finetune of the EMA compressor

The published 50-task EMA compressor is finetuned on the first 50 `memory_pool` episodes of `peg-insert-side-v3`.
Those episodes remain in every retrieval bank. `compressor_val` selects the checkpoint and is not stored.
`online_eval` is the same 100 episodes as the published peg runs.
Banks are nested peg-only prefixes of the published 300-episode bank: 50, then 100, 200, and 300.
Action chunks and window times are unchanged. Retrieval is top-1, flow weight 1, and `p = clip(r / beta, 0.05, 4)` with `r = 0.37`.
Learning rate is 0.0001. Temperatures stay the published EMA values.

Published peg `compressor_val` DTW before finetune: 0.2527.
Best finetune epoch 4 val DTW: 0.2434.

| Peg memory episodes | Success | Versus base | Mean exponent | Mean cosine |
|---:|---:|---:|---:|---:|
| 50 | 36/100 | rescued 18, lost 19 | 0.425 | 0.890 |
| 100 | 46/100 | rescued 26, lost 17 | 0.411 | 0.915 |
| 200 | 48/100 | rescued 30, lost 19 | 0.404 | 0.927 |
| 300 | 52/100 | rescued 31, lost 16 | 0.403 | 0.930 |

Base on these episodes: 37/100.
The unfinetuned EMA compressor, under this same schedule, scores 34/100 when restricted to the 50-episode peg bank and 48/100 on the pooled 300-episode bank, where every retrieved chunk was already peg. Against that 48, the finetuned 300-episode run rescues 16 and loses 12.
The earlier 3-task compressor on a peg-only bank at `t^0.5` scored 39, 50, 55, and 62 at 50, 100, 200, and 300 episodes. This run's exponent is about 0.40, which holds the retrieved chunk slightly longer than `t^0.5`. That compressor was trained from scratch on the attention output before `o_proj`, with peg as one of three tasks.
