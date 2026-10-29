#!/usr/bin/env bash
# Wrapper around the official lerobot-eval command.
# Example:
#   bash scripts/run_eval.sh --task push-wall-v3 --episodes 10 --seed 1000
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PROJECT_ROOT="${PROJECT_ROOT:-$ROOT}"
export HF_HOME="${HF_HOME:-$PROJECT_ROOT/.cache/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"
export RESULTS_DIR="${RESULTS_DIR:-$PROJECT_ROOT/results}"
export DATA_DIR="${DATA_DIR:-$PROJECT_ROOT/data}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"

TASK="push-wall-v3"
EPISODES="10"
SEED="1000"
BATCH_SIZE="1"
POLICY="lerobot/smolvla_metaworld"
DEVICE="cuda"
USE_AMP="false"
FORCE="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --task) TASK="$2"; shift 2 ;;
    --episodes) EPISODES="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --policy) POLICY="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --use-amp) USE_AMP="$2"; shift 2 ;;
    --force) FORCE="1"; shift ;;
    *) echo "Unknown argument: $1"; exit 2 ;;
  esac
done

TASK_LIST="$PROJECT_ROOT/third_party/lerobot/src/lerobot/envs/metaworld_config.json"
python - "$TASK" "$TASK_LIST" <<'PY'
import json
import sys
task, path = sys.argv[1], sys.argv[2]
known = set(json.load(open(path))["TASK_NAME_TO_ID"])
if task not in known:
    print(f"Unknown Meta-World task {task!r}. Expected a name from TASK_NAME_TO_ID.")
    raise SystemExit(2)
PY

SAFE_TASK="${TASK//-/_}"
OUT="$RESULTS_DIR/baseline/${SAFE_TASK}/seed_${SEED}/episodes_${EPISODES}"
mkdir -p "$OUT"
if [[ -f "$OUT/eval_info.json" && "$FORCE" != "1" ]]; then
  echo "Refusing to overwrite completed results in $OUT"
  echo "Pass --force to run again."
  exit 1
fi

SEED_END=$((SEED + EPISODES - 1))
# Always reset at least three seeds so a one-episode run can still show
# whether the next seeds move the object. Only seed..seed_end are evaluated.
PROBE_SEEDS="$SEED,$((SEED + 1)),$((SEED + 2))"

python "$PROJECT_ROOT/scripts/probe_scene_seeds.py" \
  --task "$TASK" \
  --seeds "$PROBE_SEEDS" \
  --output "$OUT/scene_probe.json"

python - "$OUT/versions.json" "$PROJECT_ROOT" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[2]) / "src"))
from robot_memory.versions import write_versions
write_versions(Path(sys.argv[1]), Path(sys.argv[2]))
PY

START_NS=$(date +%s%N)
set +e
lerobot-eval \
  --policy.path="$POLICY" \
  --policy.device="$DEVICE" \
  --policy.use_amp="$USE_AMP" \
  --env.type=metaworld \
  --env.task="$TASK" \
  --eval.batch_size="$BATCH_SIZE" \
  --eval.n_episodes="$EPISODES" \
  --seed="$SEED" \
  --rename_map='{"observation.image":"observation.images.camera1"}' \
  --output_dir="$OUT" \
  2>&1 | tee "$OUT/eval.log"
STATUS=${PIPESTATUS[0]}
set -e
END_NS=$(date +%s%N)
ELAPSED_S=$(python - "$START_NS" "$END_NS" "$EPISODES" <<'PY'
import sys
start, end, episodes = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
elapsed = (end - start) / 1e9
print(f"{elapsed:.3f} {elapsed / max(episodes, 1):.3f}")
PY
)
read -r WALL_S AVG_S <<<"$ELAPSED_S"

python - "$OUT/run_metadata.json" <<PY
import json
from pathlib import Path
versions = json.loads(Path("$OUT/versions.json").read_text())
policy_revision = None
snapshot = Path("$HF_HOME") / "hub" / "models--lerobot--smolvla_metaworld" / "refs" / "main"
if snapshot.is_file():
    policy_revision = snapshot.read_text().strip()
payload = {
    "task": "$TASK",
    "policy": "$POLICY",
    "policy_revision": policy_revision,
    "device": "$DEVICE",
    "use_amp": "$USE_AMP" == "true",
    "seed": int("$SEED"),
    "seed_end": int("$SEED_END"),
    "n_episodes_requested": int("$EPISODES"),
    "batch_size": int("$BATCH_SIZE"),
    "wall_clock_s": float("$WALL_S"),
    "wall_clock_per_episode_s": float("$AVG_S"),
    "exit_code": int("$STATUS"),
    "lerobot_commit": versions.get("lerobot_commit"),
    "versions": versions,
    "output_dir": "$OUT",
}
Path("$OUT/run_metadata.json").write_text(json.dumps(payload, indent=2) + "\n")
PY

echo "wall_clock_s=$WALL_S avg_episode_s=$AVG_S output=$OUT exit=$STATUS"
exit "$STATUS"
