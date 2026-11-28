#!/bin/bash
# After the random own-task arms: twin v2 key on the own-task protocol (shared m50, own task included), 35 x 50.
PY=${PY:-python}
X=${GTB_REPO:?checkout of general-task-benchmark 1dd5325 with code/ scripts copied in}; R=${HELDOUT_REPO:?checkout of held-out-experiments}
cd $X; export ROBOT_MEMORY_MANIFEST_ONLY=1 PYTHONPATH=$X/src PROJECT_ROOT=$X HF_HOME=$R/.cache/huggingface
L=$X/results/general_task_benchmark/ema_conditions/logs; mkdir -p $L
while pgrep -f "run_own_random[.]sh" > /dev/null; do sleep 300; done
echo "start $(date)"
for attempt in 1 2 3; do
  for w in 0 1 2 3 4; do
    setsid nohup $PY scripts/eval_own_twin2.py --limit 50 --workers 5 --worker $w >> $L/own_twin2_w$w.log 2>&1 < /dev/null &
    sleep 20
  done
  sleep 60; while pgrep -f "^$PY scripts/eval_own_twin2[.]py" > /dev/null; do sleep 120; done
  echo "own_twin2 attempt $attempt ended $(date)"
done
echo "OWN_TWIN2_DONE $(date)"
