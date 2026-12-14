#!/usr/bin/env bash
# Step 3. Fold the correction into the GPTQ checkpoint.
# Usage: bash scripts/pack.sh <model dir> [bits] [group]
set -euo pipefail
MODEL=${1:?usage: $0 <model dir> [bits] [group]}
python -m patch.pack "$MODEL" --bits "${2:-2}" --group "${3:-128}"
