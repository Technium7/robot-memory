# KV memory compression

Question: can a 64-D embedding of SmolVLA's action-conditioning VLM KV cache retrieve steering memories, and do all 16 layers beat the final layer?

The second question is how many independent `memory_pool` demonstrations compressed steering needs before it approaches the existing uncompressed oracle, which feeds the same scene's scripted expert into the original flow steerer.

## Training

- Temperature tau_A: 2.4918620586395264
- Temperature tau_Z: 0.5
- Last-KV best validation mean DTW: 0.31153377890586853 (epoch 1)
- All-KV best validation mean DTW: 0.37093693017959595 (epoch 0)
- All-KV layer weights: [0.062399398535490036, 0.06237594783306122, 0.06260128319263458, 0.062437526881694794, 0.06224483251571655, 0.06222200766205788, 0.06218847632408142, 0.06276767700910568, 0.06266728043556213, 0.06274869292974472, 0.06257886439561844, 0.0624602809548378, 0.06272391974925995, 0.06239532679319382, 0.0627005398273468, 0.06248793005943298]

Checkpoint selection used `compressor_val` retrieval DTW. `retrieval_test` and `online_eval` were not read during training.

## Offline retrieval

| Memory episodes | Entries | Method | Mean DTW | Recall@1 | Recall@5 | ms | Embedding bytes |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1 | 15 | random | 2.2876 | 0.067 | 0.333 | 0.000 | 0 |
| 1 | 15 | raw_last_kv | 0.3257 | 0.588 | 1.000 | 0.034 | 1280 |
| 1 | 15 | raw_all_kv | 0.3247 | 0.647 | 0.941 | 0.096 | 20480 |
| 1 | 15 | last_kv | 0.4401 | 0.529 | 0.941 | 0.005 | 128 |
| 1 | 15 | all_kv | 0.3972 | 0.588 | 0.882 | 0.005 | 128 |
| 2 | 32 | random | 2.3385 | 0.031 | 0.156 | 0.000 | 0 |
| 2 | 32 | raw_last_kv | 0.1632 | 0.412 | 0.529 | 0.018 | 1280 |
| 2 | 32 | raw_all_kv | 0.1632 | 0.412 | 0.588 | 0.038 | 20480 |
| 2 | 32 | last_kv | 0.1876 | 0.412 | 0.824 | 0.006 | 128 |
| 2 | 32 | all_kv | 0.1735 | 0.353 | 0.765 | 0.006 | 128 |

## Online steering

| Method | Memory episodes | Successes | Episodes | Success rate | 95% Wilson interval |
|---|---:|---:|---:|---:|---|
| all_kv | 2 | 0 | 1 | 0.000 | [0.000, 0.793] |
| base | None | 0 | 1 | 0.000 | [0.000, 0.793] |
| last_kv | 2 | 0 | 1 | 0.000 | [0.000, 0.793] |
| oracle | None | 0 | 1 | 0.000 | [0.000, 0.793] |
| random | 2 | 0 | 1 | 0.000 | [0.000, 0.793] |

## Existing uncompressed steering

The schedule-comparison rerun is not in this run directory.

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
python scripts/report_kv_compression.py --run results/kv_compression --output reports/kv_compression
```
```bash
python scripts/smoke_kv_pipeline.py
```

