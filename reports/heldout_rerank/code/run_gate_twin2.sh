#!/bin/bash
# After twin v2 top-1: (1) fill the no-steering replan-25 baseline to 35 tasks x 30;
# (2) twin v2 key + rerank5 + gate 0.4 + cosine cutoff 0.955, replan 25, cap 4, r/b; (3) same with b only (r = 0.3266).
PY=${PY:-python}
R=${HELDOUT_REPO:?checkout of held-out-experiments}
TW=${GTB_REPO:?checkout of general-task-benchmark at 1dd5325 with code/ scripts copied in}/results/general_task_benchmark/compressor_ema_cross_task_twin_v2/checkpoints/general_last_h_ema_cross_task_twin.pt
cd $R; export ROBOT_MEMORY_MANIFEST_ONLY=1 PYTHONPATH=$R/src PROJECT_ROOT=$R HF_HOME=$R/.cache/huggingface
L=$R/results/general_task_benchmark/ema_conditions_raw/borrow_gate/logs; mkdir -p $L
while pgrep -f "run_twin2_top1.sh" > /dev/null; do sleep 300; done
echo "start $(date)"
TASKS=($($PY -c "from robot_memory.task_roster import EVAL_TASKS; print(' '.join(EVAL_TASKS))"))
run_arm() {  # $1 label, rest = args
  local label=$1; shift
  for attempt in 1 2 3; do
    for w in 0 1 2 3 4; do
      setsid nohup $PY scripts/eval_borrow_gate.py "$@" --tasks "${TASKS[@]}" --limit 30 --workers 5 --worker $w >> $L/${label}_w$w.log 2>&1 < /dev/null &
      sleep 20
    done
    sleep 60; while pgrep -f "^$PY scripts/eval_borrow_gate[.]py" > /dev/null; do sleep 120; done
    echo "$label attempt $attempt ended $(date)"
  done
}
run_arm base_r25 --key raw --rule rb --gate 1.01 --replan 25
run_arm twin2_rb --key ema --compressor $TW --rule rb --gate 0.4 --min-cosine 0.955 --rerank-k 5 --replan 25
run_arm twin2_b --key ema --compressor $TW --rule rb --fixed-rate 0.3266 --gate 0.4 --min-cosine 0.955 --rerank-k 5 --replan 25
echo "ALL_DONE $(date)"
