#!/usr/bin/env bash
# Environment for running this repo from a /mnt/c checkout under WSL2.
# Usage: source scripts/wsl_env.sh
#
# Outputs go to results/kiran_wsl and reports/kiran_wsl so the committed
# baseline stays available for comparison. The Hugging Face cache stays on the
# Linux filesystem because the hub cache relies on symlinks.

_ROBOT_MEMORY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PROJECT_ROOT="$_ROBOT_MEMORY_ROOT"
export HF_HOME="${HF_HOME:-$HOME/.cache/robot-memory-hf}"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export RESULTS_DIR="$PROJECT_ROOT/results/kiran_wsl"
export REPORTS_DIR="$PROJECT_ROOT/reports/kiran_wsl"
export PIP_CONSTRAINT="$PROJECT_ROOT/configs/constraints-baseline.txt"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export TOKENIZERS_PARALLELISM=false
# Measured on this laptop: 4 threads beat the default 16 for one process. When
# running 4 processes side by side, use OMP_NUM_THREADS=2 LP_NUM_THREADS=4.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
unset _ROBOT_MEMORY_ROOT
