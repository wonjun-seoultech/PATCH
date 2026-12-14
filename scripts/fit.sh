#!/usr/bin/env bash
# Step 2. Stage 1 (structured local correction), then Stage 2 (per-site gate).
# Usage: bash scripts/fit.sh <model dir> [bits] [group]
# Memory options for GPUs that cannot hold two copies of the model:
#   STAGE1_ARGS=--fp-cpu STAGE2_ARGS=--lean bash scripts/fit.sh <model dir>
set -euo pipefail
MODEL=${1:?usage: $0 <model dir> [bits] [group]}
ARGS=(--bits "${2:-2}" --group "${3:-128}")
python -m patch.stage1 "$MODEL" "${ARGS[@]}" ${STAGE1_ARGS:-}
python -m patch.stage2 "$MODEL" "${ARGS[@]}" ${STAGE2_ARGS:-}
