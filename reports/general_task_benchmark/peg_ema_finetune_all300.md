# Peg-insert finetune on all 300 memory episodes

The published 50-task EMA compressor is finetuned on the first 300 `memory_pool` episodes of `peg-insert-side-v3`.
That set is the union of the 50, 100, 200, and 300 evaluation banks. Each bank is a nested prefix, re-embedded with this checkpoint.
Action chunks and window times stay those of the published peg bank.
`compressor_val` selects the checkpoint by retrieval DTW, with patience 15 and a cap of 50 epochs. It is not in the bank.
Retrieval is top-1, flow weight 1, and `p = clip(r / beta, 0.05, 4)` with `r = 0.37`.
The previous column finetuned on only the first 50 memory episodes and then grew the bank.

Peg `compressor_val` DTW before finetune: 0.2527.
Best epoch 0 val DTW: 0.2511. Epochs 1 through 15 were worse, up to 0.288, so the saved weights are the first update.

| Peg memory episodes | Finetuned on 300 | Finetuned on 50 | Mean exponent | Mean cosine |
|---:|---:|---:|---:|---:|
| 50 | 37/100 | 36/100 | 0.420 | 0.901 |
| 100 | 45/100 | 46/100 | 0.407 | 0.922 |
| 200 | 47/100 | 48/100 | 0.402 | 0.930 |
| 300 | 54/100 | 52/100 | 0.398 | 0.941 |

Base on these episodes: 37/100. At 300 episodes this run rescues 31 and loses 14 against that base. Against the finetune-on-50 checkpoint at the same bank, it rescues 10 and loses 8.
