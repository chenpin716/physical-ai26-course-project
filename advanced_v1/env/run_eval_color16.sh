#!/usr/bin/env bash
# Single-GPU launcher for Color16 V1 closed-loop Pi0.5 evaluation.
# Run via expctl.py so it respects the local RTX 3090 mutex:
#   python3 ~/.codex/skills/gpu-experiment-manager/scripts/expctl.py enqueue ...
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COLLECT_DIR="${COLOR16_COLLECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib}"
VISION_DIR="${COLLECT_DIR}/vision"

source "${REPO_ROOT}/scripts/sim_env.sh"

export COLOR16_BASKETS=farther
export PYTHONPATH="${HOME}/tf_fork:${REPO_ROOT}:${COLLECT_DIR}:${VISION_DIR}:${PYTHONPATH:-}"

exec python "${REPO_ROOT}/scripts/evaluate_color16.py" --headless --enable_cameras "$@"
