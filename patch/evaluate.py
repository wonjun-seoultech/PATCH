"""WikiText-2 word perplexity with lm-evaluation-harness, at sequence length 2048.

Usage: python -m patch.evaluate <model dir> --variant patch   # packed checkpoint
       python -m patch.evaluate <model dir> --variant base    # GPTQ only, no correction
       python -m patch.evaluate <model dir> --variant bf16    # full-precision reference
Output: <outputs>/<model>/<variant>/wikitext/results.json
"""
import argparse
import functools
import json

import torch

from patch import config
from patch.modeling import bos_anchored, load_fp, load_quantized, model_name

SEQLEN = 2048
MAX_BATCH_SIZE = 4


def install_rolling_windows():
    """Start every rolling-perplexity window with BOS for tokenizers that expect
    it. Rolling perplexity otherwise prepends it only to the first window, which
    scores most tokens without the anchor the model was trained with. Windows
    keep their length, and every token is still scored exactly once."""
    from lm_eval import utils
    from lm_eval.models.huggingface import HFLM

    if getattr(HFLM.loglikelihood_rolling, "_anchored", False):
        return
    original = HFLM.loglikelihood_rolling

    def anchored_windows(base, bos):
        def windows(token_list, prefix_token, max_seq_len, context_len=1):
            if token_list and token_list[0] == bos:   # not part of the document
                token_list = token_list[1:]
            for k, (inp, pred) in enumerate(base(token_list, prefix_token,
                                                 max_seq_len - 1, context_len)):
                yield (inp if k == 0 else [bos] + inp), pred
        return windows

    @functools.wraps(original)
    def loglikelihood_rolling(self, *args, **kwargs):
        if not bos_anchored(self.tokenizer):
            return original(self, *args, **kwargs)
        base = utils.get_rolling_token_windows
        utils.get_rolling_token_windows = anchored_windows(base, self.tokenizer.bos_token_id)
        try:
            return original(self, *args, **kwargs)
        finally:
            utils.get_rolling_token_windows = base

    loglikelihood_rolling._anchored = True
    HFLM.loglikelihood_rolling = loglikelihood_rolling


def evaluate(model_dir, bits=2, group=128, variant="patch", device="cuda:0"):
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    from transformers import AutoTokenizer

    from patch.pack import load_packed

    name = model_name(model_dir)
    out = config.OUTPUTS / name / (variant if variant == "bf16"
                                   else f"gptq-w{bits}g{group}-{variant}") / "wikitext"
    if (out / "results.json").exists():
        print(f"[eval] already done: {out}")
        return json.loads((out / "results.json").read_text())

    if variant == "patch":
        ckpt = config.packed_dir(name, bits, group)
        model = load_packed(ckpt, device_map=device)
    elif variant == "base":
        ckpt = config.quant_dir(name, bits, group)
        model = load_quantized(ckpt, device_map=device)
    elif variant == "bf16":
        ckpt = model_dir
        model = load_fp(model_dir, device_map=device)
    else:
        raise ValueError(f"unknown variant: {variant}")
    tokenizer = AutoTokenizer.from_pretrained(ckpt)

    install_rolling_windows()
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size="auto",
              max_batch_size=MAX_BATCH_SIZE, max_length=SEQLEN)
    results = lm_eval.simple_evaluate(model=lm, tasks=["wikitext"])["results"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=1, default=str))
    ppl = results["wikitext"]["word_perplexity,none"]
    print(f"[eval] {name} | {variant} | WikiText-2 word perplexity {ppl:.2f}")
    print(f"[eval] saved: {out / 'results.json'}")
    del model
    torch.cuda.empty_cache()
    return results


def main():
    ap = argparse.ArgumentParser(description="WikiText-2 perplexity of a checkpoint")
    ap.add_argument("model", help="local model directory (see scripts/download.sh)")
    ap.add_argument("--bits", type=int, default=2)
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--variant", default="patch", choices=["patch", "base", "bf16"],
                    help="patch: packed checkpoint; base: GPTQ only; bf16: full precision")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    evaluate(args.model, args.bits, args.group, args.variant, args.device)


if __name__ == "__main__":
    main()
