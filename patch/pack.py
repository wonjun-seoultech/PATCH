"""Fold the correction into the quantized checkpoint.

A_s(g_s) has one value per (output channel, input group) -- exactly the shape of
the group scale GPTQ already stores -- so it is folded in by multiplication and
costs no extra bytes:

    scales[j, c] <- scales[j, c] * A_s(g_s)[c, j]
    bias[c]       = g_s * beta_s[c]

The bias is the only tensor added, and it is the layer's ordinary bias term, so
inference does one extra add and no extra matrix multiply. The packed file is
the quantized checkpoint plus that bias, and loads with GPTQModel as before.

Usage: python -m patch.pack <model dir> --bits 2 --group 128
Output: <checkpoints>/packed/<model>-gptq-w<bits>g<group>/
"""
import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from patch import config
from patch.modeling import load_quantized, model_name


def bind_bias(model, packed_dir) -> int:
    """Attach the packed bias tensors to the loaded modules.

    A quantized linear already adds its bias if it has one, but architectures
    that hard-code bias=False drop the key while building the model, so it is
    read from the file and attached here.
    """
    import torch.nn as nn

    named = dict(model.named_modules())
    n = 0
    for shard in sorted(Path(packed_dir).glob("*.safetensors")):
        tensors = load_file(str(shard))
        for key, value in tensors.items():
            if not key.endswith(".bias"):
                continue
            mod = named.get(key[: -len(".bias")])
            if mod is None:
                continue
            ref = getattr(mod, "scales", None)
            if ref is None:
                ref = getattr(mod, "weight", None)
            if ref is None:
                continue
            bias = value.to(ref.device, ref.dtype)
            if "bias" in getattr(mod, "_parameters", {}):
                mod.bias = nn.Parameter(bias, requires_grad=False)
            else:
                mod.bias = bias
            n += 1
        del tensors
    assert n > 0, f"no bias tensors in {packed_dir}"
    return n


def load_packed(packed_dir, device_map="cuda:0"):
    """Load a packed checkpoint with GPTQModel and attach its bias tensors."""
    model = load_quantized(packed_dir, device_map=device_map)
    if (Path(packed_dir) / "packed_info.json").exists():
        bind_bias(model, packed_dir)
    return model.eval()


def pack(model_dir, bits=2, group=128):
    name = model_name(model_dir)
    src = config.quant_dir(name, bits, group)
    dst = config.packed_dir(name, bits, group)

    state = torch.load(src / config.STAGE2_DIR / "state.pt", map_location="cpu",
                       weights_only=False)
    gates = state["meta"]["gate_per_site"]
    coefficients = {k: (p["alpha"].float(), p["beta"].float()) for k, p in state["sites"].items()}

    dst.mkdir(parents=True, exist_ok=True)
    for f in src.glob("*"):                       # config, tokenizer; not the fitted states
        if f.is_file() and f.suffix != ".safetensors":
            shutil.copy2(f, dst / f.name)

    shards = sorted(src.glob("*.safetensors"))
    assert shards, f"no safetensors in {src}"
    folded, widened = 0, []
    for shard in shards:
        tensors = load_file(str(shard))
        for site, (alpha, beta) in coefficients.items():
            key = f"{site}.scales"                              # scales[G, d_out]
            if key not in tensors:
                continue
            g = float(gates[site])
            gated = 1.0 + g * (alpha - 1.0)                     # [d_out, G]
            sc = tensors[key]
            assert sc.shape == gated.T.shape, f"{key}: {tuple(sc.shape)} vs {tuple(gated.T.shape)}"
            new = sc.float() * gated.T
            if sc.dtype == torch.float16 and new.abs().max() > 65504:
                widened.append(key)                             # kernels read dtype per tensor
                tensors[key] = new.float()
            else:
                tensors[key] = new.to(sc.dtype)
            tensors[f"{site}.bias"] = (g * beta).to(torch.float16)
            folded += 1
        save_file(tensors, str(dst / shard.name), metadata={"format": "pt"})
        del tensors

    assert folded == len(coefficients), f"folded {folded} of {len(coefficients)} sites"
    if widened:
        print(f"[pack] {len(widened)} scale tensors stored in fp32 (fp16 range exceeded)")
    info = {"source": src.name, "quantizer": "gptq", "bits": bits, "group": group,
            "sites": folded, "scales_fp32": widened,
            "gate_mean": sum(float(v) for v in gates.values()) / len(gates),
            "fold": "scales[j,c] *= 1 + g (A[c,j] - 1); bias[c] = g beta[c]",
            "date": datetime.now().astimezone().isoformat(timespec="seconds")}
    (dst / "packed_info.json").write_text(json.dumps(info, indent=1))
    print(f"[pack] {name}: {folded} sites folded, {folded} bias tensors added -> {dst}")
    return dst


def main():
    ap = argparse.ArgumentParser(description="Fold the correction into the checkpoint")
    ap.add_argument("model", help="local model directory (see scripts/download.sh)")
    ap.add_argument("--bits", type=int, default=2)
    ap.add_argument("--group", type=int, default=128)
    args = ap.parse_args()
    pack(args.model, args.bits, args.group)


if __name__ == "__main__":
    main()
