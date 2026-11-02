# Last-H top-1, full hidden state, closest stored action, and InfoNCE

Baseline is the existing Last-H compressor, top-1 cosine retrieval, `gamma(t) = t^2`, and `beta = 1`. The compressor was trained with the soft DTW mixture: every other action in the batch receives target mass. The new loss keeps a single positive, the other action with the smallest DTW.

Full H retrieves with the same pooled last-layer attention output the compressor reads, L2-normalized and not passed through the MLP. The closest-action run is privileged: at each replan it selects the stored chunk with the smallest squared distance to the expert's chunk at that cursor, then steers toward that stored chunk. It is the ceiling for any retriever that can only return an action from this bank.

Baseline file: `results/kv_compression/topk/last_h_m50_k1_top1.json`. New runs: `results/kv_compression/upper_bound`.

| Condition | Successes | Rate | 95% Wilson interval |
|---|---:|---:|---|
| Last-H top-1, soft mixture loss | 85/100 | 0.850 | [0.767, 0.907] |
| Full H top-1 | 81/100 | 0.810 | [0.722, 0.875] |
| Closest stored action | 80/100 | 0.800 | [0.711, 0.867] |
| Last-H top-1, single-positive InfoNCE | 84/100 | 0.840 | [0.756, 0.899] |

## What the runs say

Last-H top-1 is 85/100 = 0.850 [0.767, 0.907]. Full H top-1 is 81/100 = 0.810 [0.722, 0.875]. On shared episode ids, full H succeeds where the baseline fails in 2 episodes and fails where the baseline succeeds in 6.
The privileged closest stored action is 80/100 = 0.800 [0.711, 0.867]. This lookup was meant as a ceiling, because it sees the expert chunk and returns the nearest bank chunk under squared distance. Its success rate is not above Last-H top-1. The intervals overlap, and the same-scene expert replay remains the higher reference from the earlier oracle run.
Single-positive InfoNCE top-1 is 84/100 = 0.840 [0.756, 0.899]. On shared episode ids it succeeds where the soft-mixture baseline fails in 2 episodes and fails where that baseline succeeds in 3.
Wilson intervals that overlap do not separate these rates on 100 episodes.

## Provenance

- baseline: schedule `square`, beta `1.0`, bank `/home/pqe-gandalf/Documents/zx296_tasks/memory/results/kv_compression/banks/last_h/m50.npz`, checkpoint `34e118de3fa99773200bf4e9fc0b4df80ede581a7ee52d296162ff013ae14f5c`, retrieval `top1`, episodes 100.
- full_h: schedule `square`, beta `1.0`, bank `/home/pqe-gandalf/Documents/zx296_tasks/memory/results/kv_compression/banks/full_h/m50.npz`, checkpoint `None`, retrieval `top1`, episodes 100.
- closest_action: schedule `square`, beta `1.0`, bank `/home/pqe-gandalf/Documents/zx296_tasks/memory/results/kv_compression/banks/last_h/m50.npz`, checkpoint `None`, retrieval `closest_action`, episodes 100.
- infonce: schedule `square`, beta `1.0`, bank `/home/pqe-gandalf/Documents/zx296_tasks/memory/results/kv_compression/banks/last_h_infonce/m50.npz`, checkpoint `cf9d47ca17f1e6c0bcdd9625dce9096fc82a36cbf57eb89d63b72d95f369ffe5`, retrieval `top1`, episodes 100.

