#!/usr/bin/env bash
# Create the robot-memory environment and install the LeRobot extras used here.
# Safe to re-run. Does not modify the NVIDIA driver or files inside the submodule.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PROJECT_ROOT="${PROJECT_ROOT:-$ROOT}"
export HF_HOME="${HF_HOME:-$PROJECT_ROOT/.cache/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"
export RESULTS_DIR="${RESULTS_DIR:-$PROJECT_ROOT/results}"
export DATA_DIR="${DATA_DIR:-$PROJECT_ROOT/data}"
export REPORTS_DIR="${REPORTS_DIR:-$PROJECT_ROOT/reports}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$HF_HOME" "$RESULTS_DIR" "$DATA_DIR" "$REPORTS_DIR" \
  "$PROJECT_ROOT/checkpoints" "$PROJECT_ROOT/tests" "$PROJECT_ROOT/notebooks"

LEROBOT_DIR="$PROJECT_ROOT/third_party/lerobot"
if [[ ! -f "$LEROBOT_DIR/pyproject.toml" ]]; then
  echo "LeRobot submodule is missing. From the repo root, run:"
  echo "  git submodule update --init --recursive"
  exit 1
fi

python_has_cuda() {
  python - <<'PY'
import torch
raise SystemExit(0 if torch.cuda.is_available() else 1)
PY
}

install_torch_cu128() {
  python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
}

if [[ -n "${CONDA_PREFIX:-}" || "${ROBOT_MEMORY_USE_CURRENT_PYTHON:-}" == "1" ]]; then
  echo "Using the current Python: $(command -v python)"
else
  CONDA_ROOT="${CONDA_ROOT:-$HOME/miniforge3}"
  if [[ ! -x "$CONDA_ROOT/bin/conda" ]]; then
    echo "Miniforge was not found at $CONDA_ROOT."
    echo "Install it with the official installer, or set CONDA_ROOT, or re-run with ROBOT_MEMORY_USE_CURRENT_PYTHON=1."
    exit 1
  fi
  # shellcheck disable=SC1091
  source "$CONDA_ROOT/etc/profile.d/conda.sh"
  if ! conda env list | awk '{print $1}' | grep -qx robot-memory; then
    conda env create -f "$PROJECT_ROOT/environment.yml" || conda create -n robot-memory python=3.12 ffmpeg=5.1.0 -y -c conda-forge
  fi
  conda activate robot-memory
  if ! command -v ffmpeg >/dev/null 2>&1; then
    conda install -y -c conda-forge "ffmpeg=5.1.0"
  fi
fi

python -m pip install --upgrade pip
if ! python_has_cuda; then
  install_torch_cu128
fi

python -m pip install --upgrade-strategy only-if-needed \
  -e "$LEROBOT_DIR[smolvla,metaworld,evaluation]" \
  "pandas>=2.2" "matplotlib>=3.9" "pyyaml>=6.0" "pytest>=8.0"
# Meta-World 3.0.0 writes an 11-value mocap weld. MuJoCo 3.17 widened that
# row to 12. Pin 3.3.0, the release Meta-World uses for stable contacts.
python -m pip install "mujoco==3.3.0"

python - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda build", torch.version.cuda)
print("cuda available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
PY

python "$PROJECT_ROOT/scripts/check_environment.py" --write-report
echo "Setup finished. PROJECT_ROOT=$PROJECT_ROOT"
