#!/usr/bin/env bash
# Closed-loop comparisons. Pass "pilot" for 20 episodes or "full" for 100.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
MODE="${1:-pilot}"
if [[ "$MODE" == "pilot" ]]; then
  LIMIT=20
  SUBDIR=pilot
else
  LIMIT=100
  SUBDIR=steering
fi
CONFIG=configs/multitask.yaml

build_bank() {
  local dataset="$1" run="$2" checkpoint="$3" bank_name="$4"
  python scripts/build_kv_memory_banks.py --config "$CONFIG" --dataset "$dataset" --run "$run" \
    --encoder last_h --checkpoint-name "$checkpoint" --bank-name "$bank_name" \
    --feature-dir features_last_h --sizes 50 --device cuda
}

eval_task() {
  local task="$1" dataset="$2" run="$3" checkpoint="$4" bank="$5" result="$6"
  shift 6
  python scripts/eval_kv_steering.py --config "$CONFIG" --task "$task" --dataset "$dataset" \
    --run "$run" --checkpoint "$checkpoint" --bank "$bank" --methods "$@" \
    --memory-sizes 50 --schedule square --device cuda --example-videos 1 \
    --limit "$LIMIT" --result-dir "$result"
}

if [[ "$MODE" == "full" || "$MODE" == "pilot" ]]; then
  build_bank data/tasks/peg-insert-side-v3 results/multitask/task_specific/compressor_peg_insert_side compressor_peg_insert_side task
  build_bank data/tasks/bin-picking-v3 results/multitask/task_specific/compressor_bin_picking compressor_bin_picking task
  eval_task peg-insert-side-v3 data/tasks/peg-insert-side-v3 \
    results/multitask/task_specific/compressor_peg_insert_side \
    results/multitask/task_specific/compressor_peg_insert_side/checkpoints/compressor_peg_insert_side.pt \
    results/multitask/task_specific/compressor_peg_insert_side/banks/task/m50.npz \
    "results/multitask/task_specific/compressor_peg_insert_side/${SUBDIR}" \
    base random last_h oracle
  eval_task bin-picking-v3 data/tasks/bin-picking-v3 \
    results/multitask/task_specific/compressor_bin_picking \
    results/multitask/task_specific/compressor_bin_picking/checkpoints/compressor_bin_picking.pt \
    results/multitask/task_specific/compressor_bin_picking/banks/task/m50.npz \
    "results/multitask/task_specific/compressor_bin_picking/${SUBDIR}" \
    base random last_h oracle
  python scripts/eval_kv_steering.py --config "$CONFIG" --task push-wall-v3 --dataset data/kv_push_wall \
    --run results/kv_compression --bank results/kv_compression/banks/last_h/m50.npz \
    --methods random --memory-sizes 50 --schedule square --device cuda --example-videos 1 \
    --limit "$LIMIT" --result-dir "results/multitask/task_specific/compressor_push_wall/${SUBDIR}"
fi

if [[ "$MODE" == "full" ]]; then
  for spec in "push-wall-v3 data/kv_push_wall push_wall" "peg-insert-side-v3 data/tasks/peg-insert-side-v3 peg_insert_side" "bin-picking-v3 data/tasks/bin-picking-v3 bin_picking"; do
    read -r task dataset name <<<"$spec"
    build_bank "$dataset" results/multitask/shared/shared_last_h_64d shared_last_h_64d "$name"
    eval_task "$task" "$dataset" results/multitask/shared/shared_last_h_64d \
      results/multitask/shared/shared_last_h_64d/checkpoints/shared_last_h_64d.pt \
      "results/multitask/shared/shared_last_h_64d/banks/${name}/m50.npz" \
      "results/multitask/shared/steering/${name}" last_h
    python scripts/eval_multitask_retrieval.py --dataset "$dataset" \
      --checkpoint "results/multitask/task_specific/compressor_${name}/checkpoints/compressor_${name}.pt" \
      --bank "results/multitask/task_specific/compressor_${name}/banks/task/m50.npz" \
      --device cuda --output "results/multitask/shared/compare/${task}/specific_retrieval.json" || true
  done
fi

echo "EVAL_${MODE}_DONE"
