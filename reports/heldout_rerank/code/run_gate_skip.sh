#!/bin/bash
# After the gated b-only arm: gated twin v2 + rerank + cutoff, r/b, never steering the first 2 chunks (first 50 steps).
PY=${PY:-python}
R=${HELDOUT_REPO:?checkout of held-out-experiments}
TW=${GTB_REPO:?checkout of general-task-benchmark 1dd5325 with code/ scripts copied in}/results/general_task_benchmark/compressor_ema_cross_task_twin_v2/checkpoints/general_last_h_ema_cross_task_twin.pt
cd $R; export ROBOT_MEMORY_MANIFEST_ONLY=1 PYTHONPATH=$R/src PROJECT_ROOT=$R HF_HOME=$R/.cache/huggingface
L=$R/results/general_task_benchmark/ema_conditions_raw/borrow_gate/logs
while pgrep -f "run_gate_twin2[.]sh" > /dev/null; do sleep 300; done
echo "start $(date)"
TASKS=($($PY -c "from robot_memory.task_roster import EVAL_TASKS; print(' '.join(EVAL_TASKS))"))
for attempt in 1 2 3; do
  for w in 0 1 2 3 4; do
    setsid nohup $PY scripts/eval_borrow_gate.py --key ema --compressor $TW --rule rb --gate 0.4 --min-cosine 0.955 --rerank-k 5 --replan 25 --skip-first 2 \
      --tasks "${TASKS[@]}" --limit 30 --workers 5 --worker $w >> $L/twin2_rb_skip2_w$w.log 2>&1 < /dev/null &
    sleep 20
  done
  sleep 60; while pgrep -f "^$PY scripts/eval_borrow_gate[.]py" > /dev/null; do sleep 120; done
  echo "skip2 attempt $attempt ended $(date)"
done
echo "SKIP_DONE $(date)"
