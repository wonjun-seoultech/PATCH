"""Calibration sequences shared by GPTQ and by both fitting stages."""
import gzip
import json

import numpy as np
import torch

from patch import config
from patch.modeling import bos_anchored


def _load_docs(min_chars: int = 1000):
    """Documents of the C4 shard, in file order. Short documents cannot yield a
    full 2048-token window and are dropped before sampling."""
    assert config.C4_FILE.exists(), \
        f"calibration shard not found: {config.C4_FILE} (run scripts/download.sh)"
    with gzip.open(config.C4_FILE, "rt") as f:
        texts = (json.loads(line)["text"] for line in f)
        return [t for t in texts if len(t) >= min_chars]


def _sample(tokenizer, docs, n_samples, seqlen, rng, exclude=frozenset()):
    """Draw `n_samples` windows and report which documents were used.

    Random numbers are consumed as in the GPTQ reference implementation: pick a
    document, then a window start. Excluded documents are skipped at the same
    point as too-short ones, so excluding documents does not shift the stream.
    """
    out, used = [], set()
    while len(out) < n_samples:
        i = rng.randint(0, len(docs))
        if i in exclude:
            continue
        ids = tokenizer(docs[i], return_tensors="pt").input_ids[0]
        if ids.shape[0] < seqlen + 1:
            continue
        start = rng.randint(0, ids.shape[0] - seqlen)
        window = ids[start:start + seqlen]
        if bos_anchored(tokenizer):
            window = window.clone()
            window[0] = tokenizer.bos_token_id
        out.append({"input_ids": window.unsqueeze(0),
                    "attention_mask": torch.ones(1, seqlen, dtype=torch.long)})
        used.add(i)
    return out, used


def get_calib(tokenizer, n_samples=config.CALIB_SAMPLES, seqlen=config.CALIB_SEQLEN,
              seed=config.CALIB_SEED, split="fit"):
    """Calibration batches, each a single sequence of `seqlen` tokens.

    split="fit"     the 128 sequences GPTQ and Stage 1 use.
    split="heldout" a disjoint stream: documents used by the fit split are
                    excluded, so fitting the gates on it leaks nothing.
    """
    docs = _load_docs()
    if split == "fit":
        return _sample(tokenizer, docs, n_samples, seqlen, np.random.RandomState(seed))[0]
    if split == "heldout":
        _, used = _sample(tokenizer, docs, config.CALIB_SAMPLES, seqlen,
                          np.random.RandomState(seed))
        return _sample(tokenizer, docs, n_samples, seqlen,
                       np.random.RandomState(seed + config.HELDOUT_SEED_OFFSET),
                       exclude=used)[0]
    raise ValueError(f"unknown split: {split}")
