#!/usr/bin/env bash
# Step 1. GPTQ quantization.
# Usage: bash scripts/quantize.sh <model dir> [bits] [group]
set -euo pipefail
MODEL=${1:?usage: $0 <model dir> [bits] [group]}
python -m patch.quantize "$MODEL" --bits "${2:-2}" --group "${3:-128}"
