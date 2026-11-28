#!/bin/bash
# After the own-task runs: (1) no-early-steering + b-only on episodes 1-30; (2) confirmation on fresh episodes 31-60:
# no steering (replan 25) and no-early-steering r/b.
PY=${PY:-python}
R=${HELDOUT_REPO:?checkout of held-out-experiments}
TW=${GTB_REPO:?checkout of general-task-benchmark 1dd5325 with code/ scripts copied in}/results/general_task_benchmark/compressor_ema_cross_task_twin_v2/checkpoints/general_last_h_ema_cross_task_twin.pt
cd $R; export ROBOT_MEMORY_MANIFEST_ONLY=1 PYTHONPATH=$R/src PROJECT_ROOT=$R HF_HOME=$R/.cache/huggingface
L=$R/results/general_task_benchmark/ema_conditions_raw/borrow_gate/logs
while pgrep -f "run_own_twin2[.]sh" > /dev/null; do sleep 300; done
echo "start $(date)"
TASKS=($($PY -c "from robot_memory.task_roster import EVAL_TASKS; print(' '.join(EVAL_TASKS))"))
run_arm() {
  local label=$1; shift
  for attempt in 1 2 3; do
    for w in 0 1 2 3 4; do
      setsid nohup $PY scripts/eval_borrow_gate.py "$@" --tasks "${TASKS[@]}" --workers 5 --worker $w >> $L/${label}_w$w.log 2>&1 < /dev/null &
      sleep 20
    done
    sleep 60; while pgrep -f "^$PY scripts/eval_borrow_gate[.]py" > /dev/null; do sleep 120; done
    echo "$label attempt $attempt ended $(date)"
  done
}
G="--key ema --compressor $TW --rule rb --gate 0.4 --min-cosine 0.955 --rerank-k 5 --replan 25 --skip-first 2"
run_arm skip2_b $G --fixed-rate 0.3266 --limit 30
run_arm base_r25_31to60 --key raw --rule rb --gate 1.01 --replan 25 --offset 30 --limit 30
run_arm skip2_rb_31to60 $G --offset 30 --limit 30
echo "FOLLOWUPS_DONE $(date)"
