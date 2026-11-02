# KV memory compression

Question: can a 64-D embedding of SmolVLA's action-conditioning VLM KV cache retrieve steering memories, and do all 16 layers beat the final layer?

The second question is how many independent `memory_pool` demonstrations compressed steering needs before it approaches the existing uncompressed oracle, which feeds the same scene's scripted expert into the original flow steerer.

## Training

- Temperature tau_A: 2.3408448696136475
- Temperature tau_Z: 0.2
- Last-KV best validation mean DTW: 0.08937526494264603 (epoch 30)
- All-KV best validation mean DTW: 0.08888324350118637 (epoch 36)
- All-KV layer weights: [0.057986095547676086, 0.06083286926150322, 0.059185925871133804, 0.06005656346678734, 0.060434211045503616, 0.05983652174472809, 0.06237681210041046, 0.06199107691645622, 0.0643884688615799, 0.06268401443958282, 0.06050913408398628, 0.06826712936162949, 0.0659279003739357, 0.06868024915456772, 0.062356214970350266, 0.06448682397603989]

Checkpoint selection used `compressor_val` retrieval DTW. `retrieval_test` and `online_eval` were not read during training.

Both encoders train on `compressor_train` only. Early stopping watches validation retrieval DTW on `compressor_val`, with patience 15. Embeddings stay L2-normalized, so the embedding norm is 1 throughout.

| Encoder | Epochs run | Best epoch | Best val DTW | Val DTW at stop | Train loss start | Train loss at stop | Val Recall@1 at best | Val Recall@5 at best | Parameters |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all_kv | 52 | 36 | 0.0889 | 0.0938 | 3.992 | 3.906 | 0.138 | 0.379 | 201040 |
| last_h | 61 | 45 | 0.0880 | 0.0887 | 3.991 | 3.856 | 0.174 | 0.424 |  |
| last_kv | 46 | 30 | 0.0894 | 0.0950 | 3.983 | 3.890 | 0.139 | 0.389 | 181824 |
| last_kv_invariant | 50 | 42 | 0.1045 | 0.1121 | 5.330 | 4.447 | 0.176 | 0.418 |  |

Validation DTW falls for the first 30–36 epochs and then stops improving, which is when the saved checkpoints are taken. The contrastive loss drops only slightly, from about 3.98 to about 3.89, while off-diagonal cosine similarity falls from about 0.87 toward 0.79. Gradients stay finite and the embeddings do not collapse to a single vector.

The temperature sweep on `compressor_val` selected tau_Z = 0.2 and tau_A = 2.3408448696136475. Mean validation DTW over both encoders at each tau_Z was 0.05: 0.1134, 0.1: 0.1110, 0.2: 0.1071, 0.5: 0.1166.

## Offline retrieval

| Memory episodes | Entries | Method | Mean DTW | Recall@1 | Recall@5 | ms | Embedding bytes |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1 | 18 | random | 2.3784 | 0.056 | 0.278 | 0.000 | 0 |
| 1 | 18 | raw_last_kv | 0.3948 | 0.455 | 0.957 | 0.070 | 1280 |
| 1 | 18 | raw_all_kv | 0.3974 | 0.452 | 0.952 | 0.559 | 20480 |
| 1 | 18 | last_kv | 0.2752 | 0.495 | 0.990 | 0.030 | 128 |
| 1 | 18 | all_kv | 0.2808 | 0.478 | 0.990 | 0.030 | 128 |
| 5 | 88 | random | 2.3533 | 0.011 | 0.057 | 0.000 | 0 |
| 5 | 88 | raw_last_kv | 0.2414 | 0.192 | 0.581 | 0.173 | 1280 |
| 5 | 88 | raw_all_kv | 0.2380 | 0.203 | 0.575 | 1.939 | 20480 |
| 5 | 88 | last_kv | 0.1429 | 0.209 | 0.689 | 0.075 | 128 |
| 5 | 88 | all_kv | 0.1511 | 0.230 | 0.681 | 0.077 | 128 |
| 10 | 173 | random | 2.3313 | 0.006 | 0.029 | 0.000 | 0 |
| 10 | 173 | raw_last_kv | 0.1805 | 0.189 | 0.446 | 0.250 | 1280 |
| 10 | 173 | raw_all_kv | 0.1796 | 0.192 | 0.440 | 3.695 | 20480 |
| 10 | 173 | last_kv | 0.1281 | 0.180 | 0.554 | 0.078 | 128 |
| 10 | 173 | all_kv | 0.1198 | 0.191 | 0.519 | 0.075 | 128 |
| 20 | 352 | random | 2.3390 | 0.003 | 0.014 | 0.000 | 0 |
| 20 | 352 | raw_last_kv | 0.1253 | 0.232 | 0.432 | 0.444 | 1280 |
| 20 | 352 | raw_all_kv | 0.1285 | 0.231 | 0.446 | 7.256 | 20480 |
| 20 | 352 | last_kv | 0.1069 | 0.151 | 0.420 | 0.103 | 128 |
| 20 | 352 | all_kv | 0.1055 | 0.145 | 0.405 | 0.133 | 128 |
| 50 | 856 | random | 2.3288 | 0.001 | 0.006 | 0.000 | 0 |
| 50 | 856 | raw_last_kv | 0.1091 | 0.183 | 0.387 | 0.802 | 1280 |
| 50 | 856 | raw_all_kv | 0.1153 | 0.186 | 0.395 | 14.347 | 20480 |
| 50 | 856 | last_kv | 0.1005 | 0.106 | 0.304 | 0.166 | 128 |
| 50 | 856 | all_kv | 0.0975 | 0.124 | 0.326 | 0.164 | 128 |

## Online steering

| Method | Memory episodes | Successes | Episodes | Success rate | 95% Wilson interval |
|---|---:|---:|---:|---:|---|
| base | None | 75 | 100 | 0.750 | [0.657, 0.825] |
| oracle | None | 98 | 100 | 0.980 | [0.930, 0.994] |
| random | 10 | 10 | 100 | 0.100 | [0.055, 0.174] |
| last_kv | 1 | 42 | 100 | 0.420 | [0.328, 0.518] |
| last_kv | 5 | 50 | 100 | 0.500 | [0.404, 0.596] |
| last_kv | 10 | 61 | 100 | 0.610 | [0.512, 0.700] |
| last_kv | 20 | 63 | 100 | 0.630 | [0.532, 0.718] |
| last_kv | 50 | 77 | 100 | 0.770 | [0.678, 0.842] |
| all_kv | 1 | 45 | 100 | 0.450 | [0.356, 0.548] |
| all_kv | 5 | 52 | 100 | 0.520 | [0.423, 0.615] |
| all_kv | 10 | 63 | 100 | 0.630 | [0.532, 0.718] |
| all_kv | 20 | 60 | 100 | 0.600 | [0.502, 0.691] |
| all_kv | 50 | 77 | 100 | 0.770 | [0.678, 0.842] |

## Schedule comparison at 50 stored demonstrations

Same 100 held-out configurations, same 50-episode `memory_pool` banks, same cosine retrieval, beta 1. Only the flow schedule changes. `sqrt` is gamma = t^0.5, `early` is gamma = t, and `square` is gamma = t^2. t^2 is strong only while the sample is still mostly noise. t^0.5 keeps pulling toward the retrieved chunk later in the denoising.

| Schedule | gamma | Method | Successes | Rate | 95% Wilson interval |
|---|---|---|---:|---:|---|
| sqrt | t^0.5 | last_kv | 78/100 | 0.780 | [0.689, 0.850] |
| sqrt | t^0.5 | all_kv | 77/100 | 0.770 | [0.678, 0.842] |
| early | t | last_kv | 81/100 | 0.810 | [0.722, 0.875] |
| early | t | all_kv | 76/100 | 0.760 | [0.668, 0.833] |
| square | t^2 | last_kv | 85/100 | 0.850 | [0.767, 0.907] |
| square | t^2 | last_kv (invariant) | 83/100 | 0.830 | [0.745, 0.891] |
| square | t^2 | all_kv | 77/100 | 0.770 | [0.678, 0.842] |
| square | t^2 | last_h | 84/100 | 0.840 | [0.756, 0.899] |

Last-KV with gamma = t^2 is the best compressed-memory result so far, at 85/100. All-KV stays between 76/100 and 77/100 for all three schedules, so the gain is specific to the final-layer embedding. The Wilson intervals still overlap, so 100 episodes do not separate 85 from 78 cleanly. This ordering is the reverse of the same-scene oracle, where t^0.5 and constant solved the hard scene and t^2 did not: a retrieved chunk from another demonstration is a weaker prior, and releasing it earlier helps. The sqrt numbers in this table are a fresh run with example videos off, so they can differ by one episode from the main steering table.

The default comparison is Last-H, the last layer's QKV attention output, steered with gamma = t^2 on the 50-episode bank (84/100). Last-KV without the invariant, on that same setting, scores 85/100. Last-H replaces that KV average with the last VLM layer's QKV attention output, the tensor passed into `o_proj`, mean-pooled over the same valid prefix tokens and trained with the same action-DTW loss. It scores 84/100 (Wilson 95% [0.756, 0.899]) on the same episodes, timesteps, action chunks, and schedule.

The invariant Last-KV keeps the same 50-episode entries, timesteps, and stored chunks. Training uses the minimum DTW after a table-plane rotation and a positive scale of the other chunk's Cartesian deltas, and a small network predicts that scale and rotation from the query and memory embeddings. Steering applies the prediction to the retrieved chunk in raw xyz, then normalizes it again before the flow mixer. The gripper is not transformed. On the 50-episode bank with gamma = t^2 this scores 83/100 (Wilson 95% [0.745, 0.891]). Plain Last-KV with the same schedule and bank, and no transform, scores 85/100.

## What the numbers say

A 64-D embedding of the VLM prefix KV cache does retrieve useful steering memories. At 10 stored episodes, Last-KV online success is 61/100 = 0.610, Wilson 95% [0.512, 0.700] and All-KV is 63/100 = 0.630, Wilson 95% [0.532, 0.718], against random memory 10/100 = 0.100, Wilson 95% [0.055, 0.174] and unsteered SmolVLA 75/100 = 0.750, Wilson 95% [0.657, 0.825].

All 16 layers do not beat the final layer. Validation mean DTW is nearly the same, and with the default `sqrt` schedule the 100-episode curves meet at 50 stored demonstrations (Last-KV 77/100 = 0.770, Wilson 95% [0.678, 0.842], All-KV 77/100 = 0.770, Wilson 95% [0.678, 0.842]). A follow-up on that same 50-episode bank, changing only gamma, makes Last-KV the best result so far: gamma = t^2 reaches 85/100, while All-KV stays at 76–77 across t^0.5, t, and t^2. Offline retrieved-action DTW at 50 episodes is 0.0975 for All-KV and 0.1005 for Last-KV, both below the raw pooled-KV baselines (0.1091 and 0.1153).

Compressed steering reaches the unsteered SmolVLA rate only at the 50-episode bank, and it stays below the same-scene oracle (98/100 = 0.980, Wilson 95% [0.930, 0.994]). One stored demonstration is not enough: both encoders are near 0.42–0.45 there. The learned All-KV layer weights stay close to uniform, with a mild increase toward the later layers.

Each deployed memory key is 128 bytes (float16, 64-D). The raw final-layer baseline is 1280 bytes and the raw 16-layer baseline is 20480 bytes. Deployment banks do not store the KV cache.

## Representative episodes

- base success: pw-000331 seed 50331, 81 steps, max reward 9.495, video `/home/pqe-gandalf/Documents/zx296_tasks/memory/results/kv_compression/steering/videos/base_pw-000331.mp4`
- base failure: pw-000330 seed 50330, 500 steps, max reward 2.494, video `/home/pqe-gandalf/Documents/zx296_tasks/memory/results/kv_compression/steering/videos/base_pw-000330.mp4`
- oracle success: pw-000330 seed 50330, 93 steps, max reward 9.488, video `/home/pqe-gandalf/Documents/zx296_tasks/memory/results/kv_compression/steering/videos/oracle_pw-000330.mp4`
- oracle failure: pw-000334 seed 50334, 500 steps, max reward 0.920, video `/home/pqe-gandalf/Documents/zx296_tasks/memory/results/kv_compression/steering/videos/oracle_pw-000334.mp4`
- random, 10 episodes success: pw-000347 seed 50347, 130 steps, max reward 8.866, video `/home/pqe-gandalf/Documents/zx296_tasks/memory/results/kv_compression/steering/videos/random_m10_pw-000347.mp4`
- random, 10 episodes failure: pw-000330 seed 50330, 500 steps, max reward 0.056, video `/home/pqe-gandalf/Documents/zx296_tasks/memory/results/kv_compression/steering/videos/random_m10_pw-000330.mp4`
- last_kv, 10 episodes success: pw-000331 seed 50331, 85 steps, max reward 8.884, video `/home/pqe-gandalf/Documents/zx296_tasks/memory/results/kv_compression/steering/videos/last_kv_m10_pw-000331.mp4`
- last_kv, 10 episodes failure: pw-000330 seed 50330, 500 steps, max reward 0.881, video `/home/pqe-gandalf/Documents/zx296_tasks/memory/results/kv_compression/steering/videos/last_kv_m10_pw-000330.mp4`
- all_kv, 10 episodes success: pw-000331 seed 50331, 85 steps, max reward 8.884, video `/home/pqe-gandalf/Documents/zx296_tasks/memory/results/kv_compression/steering/videos/all_kv_m10_pw-000331.mp4`
- all_kv, 10 episodes failure: pw-000330 seed 50330, 500 steps, max reward 0.646, video `/home/pqe-gandalf/Documents/zx296_tasks/memory/results/kv_compression/steering/videos/all_kv_m10_pw-000330.mp4`
- last_kv, 50 episodes success: pw-000330 seed 50330, 93 steps, max reward 9.428, video `/home/pqe-gandalf/Documents/zx296_tasks/memory/results/kv_compression/steering/videos/last_kv_m50_pw-000330.mp4`
- last_kv, 50 episodes failure: pw-000333 seed 50333, 500 steps, max reward 0.754, video `/home/pqe-gandalf/Documents/zx296_tasks/memory/results/kv_compression/steering/videos/last_kv_m50_pw-000333.mp4`
- all_kv, 50 episodes success: pw-000330 seed 50330, 98 steps, max reward 9.455, video `/home/pqe-gandalf/Documents/zx296_tasks/memory/results/kv_compression/steering/videos/all_kv_m50_pw-000330.mp4`
- all_kv, 50 episodes failure: pw-000333 seed 50333, 500 steps, max reward 0.921, video `/home/pqe-gandalf/Documents/zx296_tasks/memory/results/kv_compression/steering/videos/all_kv_m50_pw-000333.mp4`

## Existing uncompressed steering

Same scenes and flow noise as the saved push-wall check. `sqrt` (gamma = t^0.5) and `constant` (gamma = 1) are the schedules that solved the hard scene. Memory steering uses `sqrt` with beta 1, which is that calibrated strength.

- seed 1002 noise 1 SmolVLA: success=True steps=254 max_reward=0.912
- seed 1002 noise 1 γ = t^2: success=True steps=81 max_reward=9.487
- seed 1002 noise 1 γ = t: success=True steps=82 max_reward=9.462
- seed 1002 noise 1 γ = t^0.5: success=True steps=82 max_reward=9.493
- seed 1002 noise 1 γ = 1: success=True steps=81 max_reward=9.481
- seed 1004 noise 3 SmolVLA: success=False steps=500 max_reward=0.895
- seed 1004 noise 3 γ = t^2: success=False steps=500 max_reward=2.756
- seed 1004 noise 3 γ = t: success=False steps=500 max_reward=3.404
- seed 1004 noise 3 γ = t^0.5: success=True steps=88 max_reward=8.848
- seed 1004 noise 3 γ = 1: success=True steps=88 max_reward=9.497

## Provenance

- Git commit at report time: `c9c07084534e8c492f04889d2c708c4ed892bd8c` on `feature/kv-memory-compressor`
- SmolVLA checkpoint: `lerobot/smolvla_metaworld` revision `8d82bdf3487776404e5e863f585c9d5210b96d14`
- LeRobot: package 0.6.2, commit `2b8aeee410753fcfaa44ec259707474bf6141b62`
- Meta-World 3.0.0, MuJoCo 3.3.0
- Split seed 42, first environment seed 50000. Reset seeds reproduced object and goal positions: True. Fields that vary: obj_init_pos, _target_pos, _last_rand_vec.
- Action normalization is the checkpoint MEAN_STD normalizer. Recorded signature: `{'mean': [0.2547329068183899, 0.509698212146759, -0.12689979374408722, 0.37601399421691895], 'std': [2.026134490966797, 2.0074992179870605, 3.3881943225860596, 0.7099483609199524]}`.
- Default steering schedule `sqrt` (gamma = t^0.5), beta 1. The 50-episode follow-up also ran `early` (t) and `square` (t^2). Compressor seed 42. Action horizon 16, sample stride 4.

## Commands

```bash
conda activate robot-memory
```
```bash
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl TOKENIZERS_PARALLELISM=false PYTHONPATH=src
```
```bash
python scripts/check_environment.py --write-report
```
```bash
python scripts/run_oracle_steering.py --schedule-compare --output results/kv_compression/baseline_steering
```
```bash
python scripts/collect_kv_episodes.py --config configs/kv_compressor.yaml
```
```bash
python scripts/collect_kv_episodes.py --check data/kv_push_wall/manifest.json
```
```bash
python scripts/extract_kv_features.py --config configs/kv_compressor.yaml
```
```bash
python scripts/train_kv_compressor.py --config configs/kv_compressor.yaml --encoder both
```
```bash
python scripts/build_kv_memory_banks.py --config configs/kv_compressor.yaml
```
```bash
python scripts/eval_kv_retrieval.py --config configs/kv_compressor.yaml
```
```bash
python scripts/eval_kv_steering.py --config configs/kv_compressor.yaml --methods base oracle random last_kv all_kv --memory-sizes 10 --limit 20
```
```bash
python scripts/eval_kv_steering.py --config configs/kv_compressor.yaml --methods last_kv all_kv --memory-sizes 1 5 10 20 50 --limit 100 --force
```
```bash
python scripts/eval_kv_steering.py --config configs/kv_compressor.yaml --methods base oracle random --memory-sizes 10 --limit 100 --force
```
```bash
python scripts/eval_kv_steering.py --config configs/kv_compressor.yaml --methods last_kv all_kv --memory-sizes 50 --limit 100 --example-videos 0 --schedule sqrt
```
```bash
python scripts/eval_kv_steering.py --config configs/kv_compressor.yaml --methods last_kv all_kv --memory-sizes 50 --limit 100 --example-videos 0 --schedule early
```
```bash
python scripts/eval_kv_steering.py --config configs/kv_compressor.yaml --methods last_kv all_kv --memory-sizes 50 --limit 100 --example-videos 0 --schedule square
```
```bash
python scripts/report_kv_compression.py --run results/kv_compression --output reports/kv_compression
```
```bash
python scripts/smoke_kv_pipeline.py
```

