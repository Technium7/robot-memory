#!/usr/bin/env bash
# 100-episode stage-1 and stage-2 steering runs.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
CONFIG=configs/multitask.yaml
LIMIT=100

eval_one() {
  local task="$1" dataset="$2" run="$3" checkpoint="$4" bank="$5" result="$6"
  shift 6
  python -u scripts/eval_kv_steering.py --config "$CONFIG" --task "$task" --dataset "$dataset" \
    --run "$run" --checkpoint "$checkpoint" --bank "$bank" --methods "$@" \
    --memory-sizes 50 --schedule square --device cuda --example-videos 1 \
    --limit "$LIMIT" --result-dir "$result"
}

build_task_bank() {
  local dataset="$1" run="$2" checkpoint="$3" bank_name="$4"
  python -u scripts/build_kv_memory_banks.py --config "$CONFIG" --dataset "$dataset" --run "$run" \
    --encoder last_h --checkpoint-name "$checkpoint" --bank-name "$bank_name" \
    --feature-dir features_last_h --sizes 50 --device cuda
}

# Stage 1, new tasks. Push-wall base / Last-H / oracle are the existing runs.
build_task_bank data/tasks/peg-insert-side-v3 results/multitask/task_specific/compressor_peg_insert_side compressor_peg_insert_side task
build_task_bank data/tasks/bin-picking-v3 results/multitask/task_specific/compressor_bin_picking compressor_bin_picking task
build_task_bank data/kv_push_wall results/multitask/task_specific/compressor_push_wall compressor_push_wall task

eval_one peg-insert-side-v3 data/tasks/peg-insert-side-v3 \
  results/multitask/task_specific/compressor_peg_insert_side \
  results/multitask/task_specific/compressor_peg_insert_side/checkpoints/compressor_peg_insert_side.pt \
  results/multitask/task_specific/compressor_peg_insert_side/banks/task/m50.npz \
  results/multitask/task_specific/compressor_peg_insert_side/steering \
  base random last_h oracle
eval_one bin-picking-v3 data/tasks/bin-picking-v3 \
  results/multitask/task_specific/compressor_bin_picking \
  results/multitask/task_specific/compressor_bin_picking/checkpoints/compressor_bin_picking.pt \
  results/multitask/task_specific/compressor_bin_picking/banks/task/m50.npz \
  results/multitask/task_specific/compressor_bin_picking/steering \
  base random last_h oracle
eval_one push-wall-v3 data/kv_push_wall results/kv_compression \
  results/multitask/task_specific/compressor_push_wall/checkpoints/compressor_push_wall.pt \
  results/kv_compression/banks/last_h/m50.npz \
  results/multitask/task_specific/compressor_push_wall/steering \
  random

# Shared compressor, task-specific banks.
for spec in \
  "push-wall-v3 data/kv_push_wall push_wall" \
  "peg-insert-side-v3 data/tasks/peg-insert-side-v3 peg_insert_side" \
  "bin-picking-v3 data/tasks/bin-picking-v3 bin_picking"
do
  read -r task dataset name <<<"$spec"
  build_task_bank "$dataset" results/multitask/shared/shared_last_h_64d shared_last_h_64d "$name"
  eval_one "$task" "$dataset" results/multitask/shared/shared_last_h_64d \
    results/multitask/shared/shared_last_h_64d/checkpoints/shared_last_h_64d.pt \
    "results/multitask/shared/shared_last_h_64d/banks/${name}/m50.npz" \
    "results/multitask/shared/steering/${name}" last_h
done

python -u scripts/eval_multitask_retrieval.py --dataset data/kv_push_wall \
  --checkpoint results/multitask/task_specific/compressor_push_wall/checkpoints/compressor_push_wall.pt \
  --bank results/multitask/task_specific/compressor_push_wall/banks/task/m50.npz \
  --device cuda --output results/multitask/shared/compare/push-wall-v3/specific_retrieval.json
python -u scripts/eval_multitask_retrieval.py --dataset data/kv_push_wall \
  --checkpoint results/multitask/shared/shared_last_h_64d/checkpoints/shared_last_h_64d.pt \
  --bank results/multitask/shared/shared_last_h_64d/banks/push_wall/m50.npz \
  --device cuda --output results/multitask/shared/compare/push-wall-v3/shared_retrieval.json
python -u scripts/eval_multitask_retrieval.py --dataset data/tasks/peg-insert-side-v3 \
  --checkpoint results/multitask/task_specific/compressor_peg_insert_side/checkpoints/compressor_peg_insert_side.pt \
  --bank results/multitask/task_specific/compressor_peg_insert_side/banks/task/m50.npz \
  --device cuda --output results/multitask/shared/compare/peg-insert-side-v3/specific_retrieval.json
python -u scripts/eval_multitask_retrieval.py --dataset data/tasks/peg-insert-side-v3 \
  --checkpoint results/multitask/shared/shared_last_h_64d/checkpoints/shared_last_h_64d.pt \
  --bank results/multitask/shared/shared_last_h_64d/banks/peg_insert_side/m50.npz \
  --device cuda --output results/multitask/shared/compare/peg-insert-side-v3/shared_retrieval.json
python -u scripts/eval_multitask_retrieval.py --dataset data/tasks/bin-picking-v3 \
  --checkpoint results/multitask/task_specific/compressor_bin_picking/checkpoints/compressor_bin_picking.pt \
  --bank results/multitask/task_specific/compressor_bin_picking/banks/task/m50.npz \
  --device cuda --output results/multitask/shared/compare/bin-picking-v3/specific_retrieval.json
python -u scripts/eval_multitask_retrieval.py --dataset data/tasks/bin-picking-v3 \
  --checkpoint results/multitask/shared/shared_last_h_64d/checkpoints/shared_last_h_64d.pt \
  --bank results/multitask/shared/shared_last_h_64d/banks/bin_picking/m50.npz \
  --device cuda --output results/multitask/shared/compare/bin-picking-v3/shared_retrieval.json

python -u scripts/build_mixed_memory_bank.py \
  --banks \
    results/multitask/shared/shared_last_h_64d/banks/push_wall/m50.npz \
    results/multitask/shared/shared_last_h_64d/banks/peg_insert_side/m50.npz \
    results/multitask/shared/shared_last_h_64d/banks/bin_picking/m50.npz \
  --manifests \
    data/kv_push_wall/manifest.json \
    data/tasks/peg-insert-side-v3/manifest.json \
    data/tasks/bin-picking-v3/manifest.json \
  --output results/multitask/shared/banks/mixed_150demos.npz \
  --demonstrations 150 --seed 42 --tag mixed_150 \
  --checkpoint-sha256 "$(python -c "import json; print(json.load(open('results/multitask/shared/shared_last_h_64d/checkpoints/shared_last_h_64d.json'))['sha256'])")"

python -u scripts/build_mixed_memory_bank.py \
  --banks \
    results/multitask/shared/shared_last_h_64d/banks/push_wall/m50.npz \
    results/multitask/shared/shared_last_h_64d/banks/peg_insert_side/m50.npz \
    results/multitask/shared/shared_last_h_64d/banks/bin_picking/m50.npz \
  --manifests \
    data/kv_push_wall/manifest.json \
    data/tasks/peg-insert-side-v3/manifest.json \
    data/tasks/bin-picking-v3/manifest.json \
  --output results/multitask/shared/banks/mixed_50demos.npz \
  --demonstrations 50 --seed 42 --tag mixed_50 \
  --checkpoint-sha256 "$(python -c "import json; print(json.load(open('results/multitask/shared/shared_last_h_64d/checkpoints/shared_last_h_64d.json'))['sha256'])")"

python -u - << 'PY'
import json
from pathlib import Path
import torch
from robot_memory.memory_bank import load_bank
from robot_memory.multitask import assert_filter_parity

root = Path("results/multitask/shared/shared_last_h_64d/banks")
mixed = load_bank(Path("results/multitask/shared/banks/mixed_150demos.npz"))
generator = torch.Generator().manual_seed(0)
queries = torch.randn(8, mixed["z"].shape[1], generator=generator)
names = {
    "push-wall-v3": root / "push_wall" / "m50.npz",
    "peg-insert-side-v3": root / "peg_insert_side" / "m50.npz",
    "bin-picking-v3": root / "bin_picking" / "m50.npz",
}
for task, path in names.items():
    task_bank = load_bank(path)
    task_bank["task_id"] = [task] * len(task_bank["episode_id"])
    assert_filter_parity(task_bank, mixed, task, queries)
    print(f"parity ok {task}")
Path("results/multitask/shared/banks/filter_parity.json").write_text(json.dumps({"ok": True, "queries": 8, "bank": "mixed_150demos"}, indent=2) + "\n")
PY

for spec in \
  "push-wall-v3 data/kv_push_wall" \
  "peg-insert-side-v3 data/tasks/peg-insert-side-v3" \
  "bin-picking-v3 data/tasks/bin-picking-v3"
do
  read -r task dataset <<<"$spec"
  python -u scripts/eval_kv_steering.py --config "$CONFIG" --task "$task" --dataset "$dataset" \
    --run results/multitask/shared/shared_last_h_64d \
    --checkpoint results/multitask/shared/shared_last_h_64d/checkpoints/shared_last_h_64d.pt \
    --bank results/multitask/shared/banks/mixed_150demos.npz \
    --allowed-tasks "$task" --methods last_h --memory-sizes 150 --schedule square \
    --device cuda --example-videos 0 --limit 8 \
    --result-dir "results/multitask/shared/filtered_check/${task}"
  python -u scripts/eval_kv_steering.py --config "$CONFIG" --task "$task" --dataset "$dataset" \
    --run results/multitask/shared/shared_last_h_64d \
    --checkpoint results/multitask/shared/shared_last_h_64d/checkpoints/shared_last_h_64d.pt \
    --bank results/multitask/shared/banks/mixed_50demos.npz \
    --methods last_h --memory-sizes 50 --schedule square \
    --device cuda --example-videos 1 --limit "$LIMIT" \
    --result-dir "results/multitask/shared/mixed50/${task}"
  python -u scripts/eval_kv_steering.py --config "$CONFIG" --task "$task" --dataset "$dataset" \
    --run results/multitask/shared/shared_last_h_64d \
    --checkpoint results/multitask/shared/shared_last_h_64d/checkpoints/shared_last_h_64d.pt \
    --bank results/multitask/shared/banks/mixed_150demos.npz \
    --methods last_h --memory-sizes 150 --schedule square \
    --device cuda --example-videos 1 --limit "$LIMIT" \
    --result-dir "results/multitask/shared/mixed150/${task}"
done

# Leave-one-task-out: compressor never trained on the evaluated task.
build_task_bank data/kv_push_wall results/multitask/leave_one_out/without_push-wall-v3 loo_without_push-wall-v3 heldout
build_task_bank data/tasks/peg-insert-side-v3 results/multitask/leave_one_out/without_peg-insert-side-v3 loo_without_peg-insert-side-v3 heldout
build_task_bank data/tasks/bin-picking-v3 results/multitask/leave_one_out/without_bin-picking-v3 loo_without_bin-picking-v3 heldout
eval_one push-wall-v3 data/kv_push_wall \
  results/multitask/leave_one_out/without_push-wall-v3 \
  results/multitask/leave_one_out/without_push-wall-v3/checkpoints/loo_without_push-wall-v3.pt \
  results/multitask/leave_one_out/without_push-wall-v3/banks/heldout/m50.npz \
  results/multitask/leave_one_out/without_push-wall-v3/steering last_h
eval_one peg-insert-side-v3 data/tasks/peg-insert-side-v3 \
  results/multitask/leave_one_out/without_peg-insert-side-v3 \
  results/multitask/leave_one_out/without_peg-insert-side-v3/checkpoints/loo_without_peg-insert-side-v3.pt \
  results/multitask/leave_one_out/without_peg-insert-side-v3/banks/heldout/m50.npz \
  results/multitask/leave_one_out/without_peg-insert-side-v3/steering last_h
eval_one bin-picking-v3 data/tasks/bin-picking-v3 \
  results/multitask/leave_one_out/without_bin-picking-v3 \
  results/multitask/leave_one_out/without_bin-picking-v3/checkpoints/loo_without_bin-picking-v3.pt \
  results/multitask/leave_one_out/without_bin-picking-v3/banks/heldout/m50.npz \
  results/multitask/leave_one_out/without_bin-picking-v3/steering last_h

echo FULL_EVAL_DONE
