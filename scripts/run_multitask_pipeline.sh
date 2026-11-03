#!/usr/bin/env bash
# Train the task-specific, shared, and leave-one-task-out Last-H compressors.
# Collection is separate. The push-wall checkpoint is the existing run.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
CONFIG=configs/multitask.yaml
PW=data/kv_push_wall
PEG=data/tasks/peg-insert-side-v3
BIN=data/tasks/bin-picking-v3

python scripts/extract_last_h.py --config "$CONFIG" --task push-wall-v3 --dataset "$PW" --roles retrieval_test --device cuda
python scripts/extract_last_h.py --config "$CONFIG" --task peg-insert-side-v3 --dataset "$PEG" --device cuda
python scripts/extract_last_h.py --config "$CONFIG" --task bin-picking-v3 --dataset "$BIN" --device cuda

python scripts/train_kv_compressor.py --config "$CONFIG" --dataset "$PEG" --feature-dir features_last_h \
  --encoder last_h --checkpoint-name compressor_peg_insert_side \
  --output results/multitask/task_specific/compressor_peg_insert_side --device cuda
python scripts/train_kv_compressor.py --config "$CONFIG" --dataset "$BIN" --feature-dir features_last_h \
  --encoder last_h --checkpoint-name compressor_bin_picking \
  --output results/multitask/task_specific/compressor_bin_picking --device cuda
python scripts/train_kv_compressor.py --config "$CONFIG" \
  --datasets "$PW" "$PEG" "$BIN" --feature-dir features_last_h \
  --encoder last_h --checkpoint-name shared_last_h_64d --balance-tasks \
  --output results/multitask/shared/shared_last_h_64d --device cuda

python scripts/train_kv_compressor.py --config "$CONFIG" --datasets "$PEG" "$BIN" \
  --feature-dir features_last_h --encoder last_h --checkpoint-name loo_without_push-wall-v3 \
  --balance-tasks --output results/multitask/leave_one_out/without_push-wall-v3 --device cuda
python scripts/train_kv_compressor.py --config "$CONFIG" --datasets "$PW" "$BIN" \
  --feature-dir features_last_h --encoder last_h --checkpoint-name loo_without_peg-insert-side-v3 \
  --balance-tasks --output results/multitask/leave_one_out/without_peg-insert-side-v3 --device cuda
python scripts/train_kv_compressor.py --config "$CONFIG" --datasets "$PW" "$PEG" \
  --feature-dir features_last_h --encoder last_h --checkpoint-name loo_without_bin-picking-v3 \
  --balance-tasks --output results/multitask/leave_one_out/without_bin-picking-v3 --device cuda

echo PIPELINE_TRAIN_DONE
