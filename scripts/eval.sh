#!/usr/bin/env bash
# Step 4. WikiText-2 perplexity of the full-precision model, the GPTQ
# checkpoint and the packed checkpoint.
# Usage: bash scripts/eval.sh <model dir> [bits] [group]
set -euo pipefail
MODEL=${1:?usage: $0 <model dir> [bits] [group]}
for VARIANT in bf16 base patch; do
  python -m patch.evaluate "$MODEL" --bits "${2:-2}" --group "${3:-128}" --variant "$VARIANT"
done
