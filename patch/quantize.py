"""Base quantization with GPTQ (GPTQModel): asymmetric, activation order, the
library's default damping (0.05) and true-sequential layer order.

Usage: python -m patch.quantize <model dir> --bits 2 --group 128
Output: <checkpoints>/<model>-gptq-w<bits>g<group>/
"""
import argparse
import json

from patch import config
from patch.calib import get_calib
from patch.modeling import model_name, set_attention


def quantize(model_dir, bits=2, group=128, batch_size=4):
    from gptqmodel import GPTQModel, QuantizeConfig
    from transformers import AutoTokenizer

    out = config.quant_dir(model_name(model_dir), bits, group)
    if (out / "quantize_done.json").exists():
        print(f"[gptq] already quantized: {out}")
        return out

    calib = get_calib(AutoTokenizer.from_pretrained(model_dir))
    cfg = QuantizeConfig(bits=bits, group_size=group, sym=False, desc_act=True)
    model = GPTQModel.load(model_dir, cfg)
    set_attention(model.model)
    model.quantize(calib, batch_size=batch_size)
    out.mkdir(parents=True, exist_ok=True)
    model.save(str(out))
    (out / "quantize_done.json").write_text(json.dumps(
        {"quantizer": "gptq", "bits": bits, "group_size": group,
         "sym": False, "desc_act": True, "damp_percent": cfg.damp_percent}, indent=1))
    print(f"[gptq] saved: {out}")
    return out


def main():
    ap = argparse.ArgumentParser(description="Quantize a model with GPTQ")
    ap.add_argument("model", help="local model directory (see scripts/download.sh)")
    ap.add_argument("--bits", type=int, default=2)
    ap.add_argument("--group", type=int, default=128)
    args = ap.parse_args()
    quantize(args.model, args.bits, args.group)


if __name__ == "__main__":
    main()
