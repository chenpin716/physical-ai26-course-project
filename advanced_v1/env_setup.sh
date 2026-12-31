#!/usr/bin/env bash
# Sets PYTHONPATH so every Advanced V1 script runs directly from a fresh clone.
ADV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$ADV_DIR/.." && pwd)"
export PHYSICALAI_REPO_ROOT="$REPO_ROOT"
export COLOR16_BASKETS="${COLOR16_BASKETS:-farther}"
export COLOR16_COLLECT_DIR="${COLOR16_COLLECT_DIR:-$ADV_DIR/lib}"
export PYTHONPATH="$ADV_DIR/eval:$ADV_DIR/env:$ADV_DIR/datagen:$ADV_DIR/lib:$REPO_ROOT/packages/simulator/src:$REPO_ROOT/packages/data_verification/src:${PYTHONPATH:-}"
