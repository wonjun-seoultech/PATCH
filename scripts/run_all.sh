#!/usr/bin/env bash
# The whole flow for one model: quantize, fit, pack, evaluate.
# Usage: bash scripts/run_all.sh <model dir> [bits] [group]
set -euo pipefail
MODEL=${1:?usage: $0 <model dir> [bits] [group]}
HERE=$(dirname "$0")
bash "$HERE/quantize.sh" "$MODEL" "${2:-2}" "${3:-128}"
bash "$HERE/fit.sh"      "$MODEL" "${2:-2}" "${3:-128}"
bash "$HERE/pack.sh"     "$MODEL" "${2:-2}" "${3:-128}"
bash "$HERE/eval.sh"     "$MODEL" "${2:-2}" "${3:-128}"
