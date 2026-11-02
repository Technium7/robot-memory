# Compressor study

Question: what should the memory compressor learn, and is a 64-D embedding the limit on `push-wall-v3` steering?

SmolVLA stays frozen. The compressor maps one pooled visual-language state to an L2-normalized embedding. At inference that embedding retrieves one stored action chunk, and the flow mixer steers toward it. Training and checkpoint selection use `compressor_train` and `compressor_val` only. The 50-episode `memory_pool` bank and the 100 `online_eval` episodes are held out.

The training base is the 16-step DTW window with same-episode pairs allowed in the batch. Horizon 20, horizon 50, and a cross-episode-only loss were lower or tied, so they are not the base. Later comparisons use two Last-H top-1 steering baselines on that training base, both on the same bank and the same episodes:

| Baseline | Steering | Successes |
|---|---|---:|
| Fixed square | `beta = 1`, `gamma(t) = t^2` | 85/100 |
| Cosine exponent | `gamma(t) = t^(1 + max(0, cosine))`, no extra `beta` | 84/100 |

The cosine in the second baseline is the top-1 retrieval score. A cosine of 1 reproduces `t^2`. A cosine of 0 reproduces `t`. The fixed-square numbers in the older tables below are the first of these two baselines.

A later rerun of the same Last-H checkpoint scored 85/100 where the first square-schedule table scored 84/100. Last-KV moved from 85/100 to 87/100. Those one- and two-episode shifts are the GPU rerun noise measured earlier. Comparisons below use runs that share a session when that session exists.

## Representation

The input is either the pooled prefix KV cache or the last VLM layer's QKV attention output, the tensor passed into `o_proj`, mean-pooled over the same valid prefix tokens. All-KV mixes the 16 KV layers with a learned softmax. The published square-schedule table is the first comparison.

| Representation | Width | Square-schedule successes | Validation retrieval DTW |
|---|---:|---:|---:|
| Unsteered SmolVLA |  | 75/100 |  |
| Last-KV | 64 | 85/100 | 0.0894 |
| All-KV | 64 | 77/100 | 0.0889 |
| Last-H | 64 | 84/100 | 0.0880 |
| Same-scene expert |  | 98/100 |  |

All-KV does not beat the final KV layer online. Its learned layer weights stay near uniform. Last-H matches Last-KV. Validation DTW does not rank them the way closed-loop success does: All-KV has the same validation DTW as Last-KV and a worse success rate.

In the later Last-H session, raw 960-D pooled H, with no MLP, scored 81/100. The trained 64-D Last-H embedding scored 85/100 on the same chunks and episodes. Compression is not discarding a cosine neighborhood that the raw vector could already use.

## Training objective

Every objective uses the same MLP, seed 42, `tau_z = 0.2`, and early stopping on validation retrieval DTW.

| Objective | What the positive is | Online result |
|---|---|---|
| Soft DTW mixture | Every other action in the batch, weighted by `softmax(-DTW / tau_A)` | Last-H 85/100 in the paired session; Last-KV 85/100 in the first square table |
| Scale and rotation invariant DTW, plus a learned transform | Same mixture after the best table-plane rotation and positive scale. Steering applies the predicted transform to the retrieved chunk | Last-KV 83/100, against plain Last-KV 85/100 |
| Single-positive InfoNCE | Only the other action with the smallest DTW | Last-H validation DTW 0.073 at epoch 63, online 84/100, against the mixture baseline 85/100 in the same session |

The invariant model keeps the same 50 episodes, timesteps, and stored chunks. The gripper is not transformed. Validation retrieval DTW was worse than plain Last-KV (0.1045 against 0.0894), and the online rate did not rise.

InfoNCE is the clearest split between the selection metric and the task. It improved validation DTW by about 0.015 and changed online success by one episode, inside the Wilson interval of the mixture model.

## How the embedding is used

These runs do not change the compressor. They change retrieval or the flow weight. Last-H top-1 with `beta = 1` in this session is 85/100.

| Change | Successes |
|---|---:|
| Top-5 uniform average of retrieved chunks | 85/100 |
| Top-5 softmax, temperature 0.02, 0.05, 0.10 | 84, 84, and 81/100 |
| `beta = max(0, cosine)` instead of `beta = 1`, schedule `t^2` | 82/100 |
| Same cosine beta, schedule `t^0.5` | 80/100 |
| Same cosine beta, schedule `t` | 82/100 |
| Privileged nearest stored chunk under squared distance to the expert chunk | 80/100 |

Top-5 neighbors come from about 4.9 distinct demonstrations, and their cosine scores differ by about 0.004, so a mixture is almost the same chunk repeated. Retrieved cosines are usually above 0.9, so a cosine beta stays near 0.99 and barely changes `gamma(t)`. The privileged nearest chunk was meant as a ceiling and scored below the learned retriever. The same-scene expert, which replays that scene's own trajectory, remains at 98/100.

## Where a wider embedding would sit

A dimension sweep is a real check, and it is not the change most likely to move the success rate.

The raw 960-D vector is already a wider code than 32, 128, or 256, and cosine retrieval on it lost to the 64-D MLP. Making the MLP output wider gives the embedding more room, but the input neighborhood is already available at 960-D and the learned 64-D map is the better retriever. A sweep at 32, 64, 128, and 256, with the same Last-H loss, seed, and top-1 `t^2` eval, should be read as a plateau test. The 64-D result is the control. One online run per width is enough. Validation DTW alone is not, because InfoNCE improved that number without improving the rollouts.

The gap that is still open is between a retrieved chunk from the 50-episode bank, about 85/100, and the same-scene expert, 98/100. The bank does not contain that scene. The L2-closest stored chunk is not a better steering target than the chunk the compressor retrieves. The next compressor change that matches this evidence is the definition of the positive, not the output width: train so the nearest neighbor is a chunk that succeeds under the square-schedule mixer, and stop early on a steering proxy rather than on DTW alone. More stored demonstrations are the other lever already measured. Last-KV online success went from 42/100 with one stored episode to 85/100 with 50.

## Files

- First representation and invariant comparison: `reports/kv_compression/report.md`
- Top-k retrieval: `reports/topk_steering.md`
- Full H, closest stored action, and InfoNCE: `reports/last_h_bounds.md`
- Cosine beta and the `t^0.5`, `t`, `t^2` schedules: `reports/similarity_beta.md`
- Checkpoints: `results/kv_compression/checkpoints/`
- Banks and rollouts: `results/kv_compression/banks/`, `results/kv_compression/topk/`, `results/kv_compression/upper_bound/`, `results/kv_compression/similarity_beta/`
