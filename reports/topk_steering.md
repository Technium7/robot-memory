# Top-K memory retrieval and weighted steering

Question: does averaging multiple high-similarity retrieved action chunks make the existing Last-H memory compressor more effective for steering SmolVLA, without retraining the compressor?

## Setup

The compressor checkpoints are unchanged. Retrieval still reads the embedding produced during the ordinary action-chunk prefill. Last-H is the masked mean of the last VLM layer's QKV attention output, the tensor passed into `o_proj`. Last-KV and All-KV, when run, use their existing pooled-KV checkpoints and banks. No second VLM pass is added for retrieval.

The flow mixer is the existing one. With a retrieved aggregate `A_c`, `v_c(x_t, t) = (x_t - A_c) / t` and `v = (1 - gamma(t)) v_base + gamma(t) v_c`. This comparison uses `gamma(t) = t^2` and `beta = 1`. Action chunks stay in the normalized space stored in the memory bank, including every timestep and action dimension.

Top-1 returns the single cosine argmax. Top-5 uniform averages the five highest-scoring chunks. Top-5 softmax weights those five chunks by `exp(score / τ)`. The aggregate has the same shape as one stored chunk.

Memory entries come from the 50-episode `memory_pool` banks. Queries are the held-out `online_eval` episodes. `compressor_train`, `compressor_val`, and `retrieval_test` are not in the bank and are not the eval seeds. Each rollout seeds PyTorch and NumPy with that episode's environment seed, which is the existing evaluator's rule.

Before the 100-episode grid, Last-H Top-1 was run on the first 8 `online_eval` episodes and compared with `results/kv_compression/steering/by_schedule/square/last_h_m50.json`. All 8 successes matched. Two successful episodes ended 3 steps earlier (pw-000330, 92 versus 95; pw-000331, 81 versus 84). The other six matched the step count as well. Top-5 smoke runs on those same 8 episodes returned five neighbors, weights summing to 1, and nonzero disagreement. Those smoke files are not the table below.

Result directory: `results/kv_compression/topk`.

Bank comparison against the Last-KV 50-episode bank: last_h has 856 entries (same ids=True, same timesteps=True, same action chunks=True); last_kv has 856 entries (same ids=True, same timesteps=True, same action chunks=True); all_kv has 856 entries (same ids=True, same timesteps=True, same action chunks=True).

## Success rates

An empty cell has no result file. A partial cell has fewer than 100 episodes. Rates below are copied from the JSON files and are not filled in for missing runs.

| Representation | Retrieval | K | Temperature | Successes | Rate | 95% Wilson interval | Episodes |
|---|---|---:|---:|---:|---:|---|---:|
| last_h | Top-1 | 1 |  | 85/100 | 0.850 | [0.767, 0.907] | 100 |
| last_h | Top-5 uniform | 5 |  | 85/100 | 0.850 | [0.767, 0.907] | 100 |
| last_h | Top-5 softmax τ=0.02 | 5 | 0.02 | 84/100 | 0.840 | [0.756, 0.899] | 100 |
| last_h | Top-5 softmax τ=0.05 | 5 | 0.05 | 84/100 | 0.840 | [0.756, 0.899] | 100 |
| last_h | Top-5 softmax τ=0.10 | 5 | 0.10 | 81/100 | 0.810 | [0.722, 0.875] | 100 |
| last_kv | Top-1 | 1 |  | 87/100 | 0.870 | [0.790, 0.922] | 100 |
| last_kv | Top-5 uniform | 5 |  | 86/100 | 0.860 | [0.779, 0.915] | 100 |
| last_kv | Top-5 softmax τ=0.02 | 5 | 0.02 | 83/100 | 0.830 | [0.745, 0.891] | 100 |
| last_kv | Top-5 softmax τ=0.05 | 5 | 0.05 | 86/100 | 0.860 | [0.779, 0.915] | 100 |
| last_kv | Top-5 softmax τ=0.10 | 5 | 0.10 | 84/100 | 0.840 | [0.756, 0.899] | 100 |
| all_kv | Top-1 | 1 |  | 78/100 | 0.780 | [0.689, 0.850] | 100 |
| all_kv | Top-5 uniform | 5 |  | 84/100 | 0.840 | [0.756, 0.899] | 100 |
| all_kv | Top-5 softmax τ=0.02 | 5 | 0.02 | 84/100 | 0.840 | [0.756, 0.899] | 100 |
| all_kv | Top-5 softmax τ=0.05 | 5 | 0.05 | 81/100 | 0.810 | [0.722, 0.875] | 100 |
| all_kv | Top-5 softmax τ=0.10 | 5 | 0.10 | 81/100 | 0.810 | [0.722, 0.875] | 100 |

## Top-1 versus Top-5

last_h Top-1 is 85/100 = 0.850, Wilson 95% [0.767, 0.907].
This Top-1 cell is a fresh run of the same checkpoint, bank, seeds, and square schedule as the earlier table. That earlier table recorded Last-H 84/100, Last-KV 85/100, and All-KV 77/100. This session records 85/100, 87/100, and 78/100. The one- and two-episode shifts match the step-level jitter in the 8-episode smoke test, so the Top-K comparison below uses this session for every cell.
Top-5 uniform is 85/100 = 0.850, Wilson 95% [0.767, 0.907], +0 successes relative to Top-1 on the stored episode lists. On shared episode ids, Top-5 succeeds where Top-1 fails in 3 episodes and fails where Top-1 succeeds in 3 episodes (100 shared ids).
Top-5 softmax τ=0.02 is 84/100 = 0.840, Wilson 95% [0.756, 0.899], -1 successes relative to Top-1 on the stored episode lists. On shared episode ids, Top-5 succeeds where Top-1 fails in 2 episodes and fails where Top-1 succeeds in 3 episodes (100 shared ids).
Top-5 softmax τ=0.05 is 84/100 = 0.840, Wilson 95% [0.756, 0.899], -1 successes relative to Top-1 on the stored episode lists. On shared episode ids, Top-5 succeeds where Top-1 fails in 3 episodes and fails where Top-1 succeeds in 4 episodes (100 shared ids).
Top-5 softmax τ=0.10 is 81/100 = 0.810, Wilson 95% [0.722, 0.875], -4 successes relative to Top-1 on the stored episode lists. On shared episode ids, Top-5 succeeds where Top-1 fails in 1 episode and fails where Top-1 succeeds in 5 episodes (100 shared ids).

### Last-KV and All-KV

last_kv Top-1 is 87/100 = 0.870, Wilson 95% [0.790, 0.922].
Top-5 uniform is 86/100 = 0.860, Wilson 95% [0.779, 0.915], -1 successes relative to Top-1 on the stored episode lists. On shared episode ids, Top-5 succeeds where Top-1 fails in 4 episodes and fails where Top-1 succeeds in 5 episodes (100 shared ids).
Top-5 softmax τ=0.02 is 83/100 = 0.830, Wilson 95% [0.745, 0.891], -4 successes relative to Top-1 on the stored episode lists. On shared episode ids, Top-5 succeeds where Top-1 fails in 2 episodes and fails where Top-1 succeeds in 6 episodes (100 shared ids).
Top-5 softmax τ=0.05 is 86/100 = 0.860, Wilson 95% [0.779, 0.915], -1 successes relative to Top-1 on the stored episode lists. On shared episode ids, Top-5 succeeds where Top-1 fails in 3 episodes and fails where Top-1 succeeds in 4 episodes (100 shared ids).
Top-5 softmax τ=0.10 is 84/100 = 0.840, Wilson 95% [0.756, 0.899], -3 successes relative to Top-1 on the stored episode lists. On shared episode ids, Top-5 succeeds where Top-1 fails in 1 episode and fails where Top-1 succeeds in 4 episodes (100 shared ids).

all_kv Top-1 is 78/100 = 0.780, Wilson 95% [0.689, 0.850].
Top-5 uniform is 84/100 = 0.840, Wilson 95% [0.756, 0.899], +6 successes relative to Top-1 on the stored episode lists. On shared episode ids, Top-5 succeeds where Top-1 fails in 8 episodes and fails where Top-1 succeeds in 2 episodes (100 shared ids).
Top-5 softmax τ=0.02 is 84/100 = 0.840, Wilson 95% [0.756, 0.899], +6 successes relative to Top-1 on the stored episode lists. On shared episode ids, Top-5 succeeds where Top-1 fails in 9 episodes and fails where Top-1 succeeds in 3 episodes (100 shared ids).
Top-5 softmax τ=0.05 is 81/100 = 0.810, Wilson 95% [0.722, 0.875], +3 successes relative to Top-1 on the stored episode lists. On shared episode ids, Top-5 succeeds where Top-1 fails in 6 episodes and fails where Top-1 succeeds in 3 episodes (100 shared ids).
Top-5 softmax τ=0.10 is 81/100 = 0.810, Wilson 95% [0.722, 0.875], +3 successes relative to Top-1 on the stored episode lists. On shared episode ids, Top-5 succeeds where Top-1 fails in 7 episodes and fails where Top-1 succeeds in 4 episodes (100 shared ids).

## Softmax temperature

last_h: τ=0.02: 84/100 = 0.840; τ=0.05: 84/100 = 0.840; τ=0.10: 81/100 = 0.810.
last_kv: τ=0.02: 83/100 = 0.830; τ=0.05: 86/100 = 0.860; τ=0.10: 84/100 = 0.840.
all_kv: τ=0.02: 84/100 = 0.840; τ=0.05: 81/100 = 0.810; τ=0.10: 81/100 = 0.810.
Lower temperature puts more weight on the nearest chunk. τ=0.05 is the default aggregate. On the recorded Last-H queries at τ=0.05, the mean gap between the highest and lowest of the five cosine scores is 0.00413. Dividing a gap that small by 0.02, 0.05, or 0.10 leaves the softmax close to uniform. The rates above are the evidence for whether the temperature changes closed-loop success.

## Action disagreement

Disagreement of one retrieval is `D_A = sum_j w_j ||A_j - A_c||_F^2`, with `A_c` the weighted aggregate of the selected normalized chunks. Top-1 has one chunk, so `D_A` is 0. The episode value is the mean of `D_A` over the action chunks requested during that rollout. Distinct source episodes count unique memory-bank episodes inside the top five.

| Representation | Retrieval | Mean D_A | D_A on success | D_A on failure | Mean distinct source episodes | Mean top cosine |
|---|---|---:|---:|---:|---:|---:|
| last_h | Top-1 | 0.0000 | 0.0000 | 0.0000 | 1.000 | 0.989 |
| last_h | Top-5 uniform | 63.7515 | 53.5414 | 121.6088 | 4.937 | 0.989 |
| last_h | Top-5 softmax τ=0.02 | 65.6804 | 56.1339 | 115.7992 | 4.933 | 0.988 |
| last_h | Top-5 softmax τ=0.05 | 65.0693 | 53.9135 | 123.6371 | 4.939 | 0.988 |
| last_h | Top-5 softmax τ=0.10 | 67.5464 | 56.0493 | 116.5604 | 4.937 | 0.987 |
| last_kv | Top-1 | 0.0000 | 0.0000 | 0.0000 | 1.000 | 0.991 |
| last_kv | Top-5 uniform | 62.6935 | 59.1953 | 84.1826 | 4.830 | 0.991 |
| last_kv | Top-5 softmax τ=0.02 | 64.1911 | 58.7860 | 90.5805 | 4.808 | 0.990 |
| last_kv | Top-5 softmax τ=0.05 | 61.8902 | 59.4750 | 76.7260 | 4.831 | 0.990 |
| last_kv | Top-5 softmax τ=0.10 | 61.1747 | 58.7788 | 73.7530 | 4.858 | 0.990 |
| all_kv | Top-1 | 0.0000 | 0.0000 | 0.0000 | 1.000 | 0.984 |
| all_kv | Top-5 uniform | 68.7597 | 56.3619 | 133.8481 | 4.839 | 0.987 |
| all_kv | Top-5 softmax τ=0.02 | 69.8111 | 58.2004 | 130.7675 | 4.850 | 0.987 |
| all_kv | Top-5 softmax τ=0.05 | 72.0838 | 58.0657 | 131.8451 | 4.842 | 0.986 |
| all_kv | Top-5 softmax τ=0.10 | 70.5428 | 56.9622 | 128.4393 | 4.838 | 0.986 |

If failures carry a higher mean `D_A` than successes, the retrieved chunks disagree more on the rollouts that miss. That is a correlation inside this eval, not a reason to treat disagreement as a failure detector. Top-1 cannot show this correlation because its disagreement is zero.

## Rollouts where Top-5 changes the outcome

### Last-H Top-5 uniform

Succeeds where Top-1 fails:
- `pw-000333` seed 50333: Top-1 steps 500, Top-5 steps 83, mean D_A 75.8008, mean distinct source episodes 5.00
- `pw-000362` seed 50362: Top-1 steps 500, Top-5 steps 106, mean D_A 52.2835, mean distinct source episodes 4.67
- `pw-000397` seed 50397: Top-1 steps 500, Top-5 steps 98, mean D_A 73.9188, mean distinct source episodes 5.00

Fails where Top-1 succeeds:
- `pw-000339` seed 50339: Top-1 steps 82, Top-5 steps 500, mean D_A 58.0034, mean distinct source episodes 5.00
- `pw-000379` seed 50379: Top-1 steps 86, Top-5 steps 500, mean D_A 85.2917, mean distinct source episodes 4.90
- `pw-000424` seed 50424: Top-1 steps 81, Top-5 steps 500, mean D_A 68.8465, mean distinct source episodes 5.00

### Last-H Top-5 softmax τ=0.02

Succeeds where Top-1 fails:
- `pw-000333` seed 50333: Top-1 steps 500, Top-5 steps 80, mean D_A 83.4873, mean distinct source episodes 5.00
- `pw-000362` seed 50362: Top-1 steps 500, Top-5 steps 107, mean D_A 77.5428, mean distinct source episodes 4.33

Fails where Top-1 succeeds:
- `pw-000339` seed 50339: Top-1 steps 82, Top-5 steps 500, mean D_A 76.0838, mean distinct source episodes 5.00
- `pw-000379` seed 50379: Top-1 steps 86, Top-5 steps 500, mean D_A 78.2952, mean distinct source episodes 5.00
- `pw-000424` seed 50424: Top-1 steps 81, Top-5 steps 500, mean D_A 72.6478, mean distinct source episodes 5.00

### Last-H Top-5 softmax τ=0.05

Succeeds where Top-1 fails:
- `pw-000333` seed 50333: Top-1 steps 500, Top-5 steps 83, mean D_A 76.0264, mean distinct source episodes 5.00
- `pw-000334` seed 50334: Top-1 steps 500, Top-5 steps 145, mean D_A 48.6098, mean distinct source episodes 5.00
- `pw-000362` seed 50362: Top-1 steps 500, Top-5 steps 111, mean D_A 71.3765, mean distinct source episodes 4.67

Fails where Top-1 succeeds:
- `pw-000339` seed 50339: Top-1 steps 82, Top-5 steps 500, mean D_A 74.5624, mean distinct source episodes 4.80
- `pw-000344` seed 50344: Top-1 steps 88, Top-5 steps 500, mean D_A 84.0268, mean distinct source episodes 5.00
- `pw-000379` seed 50379: Top-1 steps 86, Top-5 steps 500, mean D_A 90.5616, mean distinct source episodes 5.00
- `pw-000424` seed 50424: Top-1 steps 81, Top-5 steps 500, mean D_A 127.4916, mean distinct source episodes 4.90

### Last-H Top-5 softmax τ=0.10

Succeeds where Top-1 fails:
- `pw-000333` seed 50333: Top-1 steps 500, Top-5 steps 84, mean D_A 66.5990, mean distinct source episodes 5.00

Fails where Top-1 succeeds:
- `pw-000332` seed 50332: Top-1 steps 80, Top-5 steps 500, mean D_A 135.8689, mean distinct source episodes 5.00
- `pw-000339` seed 50339: Top-1 steps 82, Top-5 steps 500, mean D_A 62.4926, mean distinct source episodes 5.00
- `pw-000379` seed 50379: Top-1 steps 86, Top-5 steps 500, mean D_A 86.5118, mean distinct source episodes 4.90
- `pw-000424` seed 50424: Top-1 steps 81, Top-5 steps 500, mean D_A 69.1475, mean distinct source episodes 5.00
- `pw-000427` seed 50427: Top-1 steps 82, Top-5 steps 500, mean D_A 89.4705, mean distinct source episodes 5.00


## Primary question

On the full 100-episode online_eval split, Last-H Top-1 is 85/100 = 0.850 (Wilson 95% [0.767, 0.907]) and Last-H Top-5 softmax at τ=0.05 is 84/100 = 0.840 (Wilson 95% [0.756, 0.899]). Uniform Top-5 is 85/100 = 0.850. The compressor was not retrained. Whether the Wilson intervals separate the two rates is visible in the table; overlapping intervals mean this eval does not establish a reliable gain.

## Provenance

- all_kv checkpoint `c25c014468de631bd6abcffd36a9265710bf068e46fa296057a183c82b59feec`, bank `/home/pqe-gandalf/Documents/zx296_tasks/memory/results/kv_compression/banks/all_kv/m50.npz`, schedule `square`, beta `1.0`, seeds 50330..50429 (100 episodes).
- last_h checkpoint `34e118de3fa99773200bf4e9fc0b4df80ede581a7ee52d296162ff013ae14f5c`, bank `/home/pqe-gandalf/Documents/zx296_tasks/memory/results/kv_compression/banks/last_h/m50.npz`, schedule `square`, beta `1.0`, seeds 50330..50429 (100 episodes).
- last_kv checkpoint `3da2450f861d402f3361c4923fad00da7decb390374186a968bc56be7e8a2bb6`, bank `/home/pqe-gandalf/Documents/zx296_tasks/memory/results/kv_compression/banks/last_kv/m50.npz`, schedule `square`, beta `1.0`, seeds 50330..50429 (100 episodes).

## Commands

```bash
python scripts/eval_kv_steering.py --config configs/kv_compressor.yaml --methods last_h last_kv all_kv --memory-sizes 50 --schedule square --example-videos 0 --limit 100 --retrieval-k 1 --retrieval-mode top1
```
```bash
python scripts/eval_kv_steering.py --config configs/kv_compressor.yaml --methods last_h last_kv all_kv --memory-sizes 50 --schedule square --example-videos 0 --limit 100 --retrieval-k 5 --retrieval-mode uniform
```
```bash
python scripts/eval_kv_steering.py --config configs/kv_compressor.yaml --methods last_h last_kv all_kv --memory-sizes 50 --schedule square --example-videos 0 --limit 100 --retrieval-k 5 --retrieval-mode softmax --retrieval-temperature 0.02
```
```bash
python scripts/eval_kv_steering.py --config configs/kv_compressor.yaml --methods last_h last_kv all_kv --memory-sizes 50 --schedule square --example-videos 0 --limit 100 --retrieval-k 5 --retrieval-mode softmax --retrieval-temperature 0.05
```
```bash
python scripts/eval_kv_steering.py --config configs/kv_compressor.yaml --methods last_h last_kv all_kv --memory-sizes 50 --schedule square --example-videos 0 --limit 100 --retrieval-k 5 --retrieval-mode softmax --retrieval-temperature 0.10
```
```bash
python scripts/report_topk_steering.py --run results/kv_compression/topk --output reports/topk_steering.md
```
