#!/bin/bash
# Twin-aware cross-task v2 key, top-1 (no rerank), held-out (own task excluded), 35 x 30, cap 2. 5 workers, 3 attempts, then borrow map.
PY=${PY:-python}
X=${GTB_REPO:?checkout of general-task-benchmark at 1dd5325 with code/ scripts copied in}; R=${HELDOUT_REPO:?checkout of held-out-experiments}
export ROBOT_MEMORY_MANIFEST_ONLY=1 HF_HOME=$R/.cache/huggingface
cd $X; export PYTHONPATH=$X/src PROJECT_ROOT=$X
XB=$X/results/general_task_benchmark; O=$XB/compressor_ema_cross_task_twin_v2; TW=$O/checkpoints/general_last_h_ema_cross_task_twin.pt; HL=$XB/heldout_borrowing/logs
mkdir -p $HL
echo "started $(date)"
alive() { pgrep -f "^$PY scripts/eval_heldout_borrowing[.]py --name cross_twin2 .*--worker $1( |\$)" > /dev/null; }
mine() { pgrep -fc "^$PY scripts/eval_heldout_borrowing[.]py --name cross_twin2 "; }
for attempt in 1 2 3; do
  for w in 0 1 2 3 4; do
    alive $w && continue
    setsid nohup $PY scripts/eval_heldout_borrowing.py --name cross_twin2 --checkpoint $TW --bank $O/banks/shared_m50.npz \
      --cap 2 --limit 30 --workers 5 --worker $w >> $HL/cross_twin2_w$w.log 2>&1 < /dev/null &
    sleep 20
  done
  sleep 60; while [ "$(mine)" -gt 0 ]; do sleep 120; done
  echo "cross_twin2 attempt $attempt ended $(date)"
done
$PY scripts/report_heldout_borrow_map.py --run cross_twin2 --label "the twin-aware cross-task key (v2), top-1" > /dev/null 2>&1 && echo "borrow map written"
echo "DONE $(date)"
