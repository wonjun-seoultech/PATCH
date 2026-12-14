#!/usr/bin/env bash
# Download a model, the calibration shard and the WikiText-2 data, at the
# revisions the reported results were produced with.
# Usage: bash scripts/download.sh <hub model id>      e.g. meta-llama/Llama-3.1-8B
# The model goes to ./models/<name>; pass that directory to every later step.
set -euo pipefail
MODEL=${1:?usage: $0 <hub model id>}

case "$MODEL" in
  meta-llama/Llama-3.2-1B) REV=4e20de362430cd3b72f300e6b0f18e50e7166e08 ;;
  meta-llama/Llama-3.1-8B) REV=d04e592bb4f6aa9cfee91e2e20afa771667e1d4b ;;
  *)                       REV=${REVISION:-main} ;;
esac
C4_REV=1588ec454efa1a09f29cd18ddd04fe05fc8653a2
WIKITEXT_REV=647234772b9554e208af6c826f23b99e3cac88c8

hf download "$MODEL" --revision "$REV" --local-dir "models/${MODEL##*/}" --exclude "original/*"
hf download allenai/c4 en/c4-train.00000-of-01024.json.gz --repo-type dataset \
    --revision "$C4_REV" --local-dir data/c4
hf download EleutherAI/wikitext_document_level --repo-type dataset --revision "$WIKITEXT_REV"
echo "model: models/${MODEL##*/}"
