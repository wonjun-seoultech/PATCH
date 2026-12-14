"""Model loading and the small helpers shared by every step."""
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# The cuDNN SDPA backend is disabled for every entry point: on some GPUs it
# silently corrupts long-sequence attention outputs.
torch.backends.cuda.enable_cudnn_sdp(False)

_BOS_ANCHORED = ("gemma",)


def model_name(model: str) -> str:
    """Short name used for checkpoint directories."""
    return Path(model.rstrip("/")).name


def bos_anchored(tokenizer) -> bool:
    """Whether every independent sequence must start with a BOS token."""
    return (getattr(tokenizer, "bos_token_id", None) is not None
            and any(f in type(tokenizer).__name__.lower() for f in _BOS_ANCHORED))


def set_attention(model):
    """Use eager attention where the config asks for attention logit softcapping;
    the fused kernels ignore it."""
    cfg = getattr(model, "config", None)
    cfg = getattr(cfg, "text_config", cfg)
    if getattr(cfg, "attn_logit_softcapping", None) is not None:
        if hasattr(model, "set_attn_implementation"):
            model.set_attn_implementation("eager")
        else:
            model.config._attn_implementation = "eager"
    return model


def load_fp(path: str, device_map="cuda:0", dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, device_map=device_map)
    return set_attention(model).eval()


def load_quantized(qdir, device_map="cuda:0"):
    """Load a GPTQ checkpoint with GPTQModel's own loader. The generic loading
    path interprets the activation-order permutation differently and must not
    be used."""
    from gptqmodel import GPTQModel
    return set_attention(GPTQModel.load(str(qdir)).model.to(device_map)).eval()


def decoder_layers(model) -> nn.ModuleList:
    for path in ("model.layers", "model.model.layers"):
        obj = model
        for attr in path.split("."):
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if isinstance(obj, nn.ModuleList):
            return obj
    raise RuntimeError(f"no decoder layers found in {type(model).__name__}")


def dense_weight(mod, device) -> torch.Tensor:
    """Effective weight [out, in] of a linear layer. Packed layers have no plain
    weight tensor, so it is read off an identity pass instead of re-deriving it."""
    w = getattr(mod, "weight", None)
    if torch.is_tensor(w) and w.dim() == 2:
        return w.data.to(device).float()
    eye = torch.eye(mod.in_features, dtype=torch.bfloat16, device=device)
    return mod.to(device)(eye).T.float()


def probe_weight(mod, chunk=2048) -> torch.Tensor:
    """Same as `dense_weight` but column-blocked and without the bias term. Must
    be called before any correction is attached."""
    dev = next((t.device for t in list(mod.parameters()) + list(mod.buffers())), None)
    bias = getattr(mod, "bias", None)
    cols = []
    for s in range(0, mod.in_features, chunk):
        e = min(s + chunk, mod.in_features)
        eye = torch.zeros(e - s, mod.in_features, dtype=torch.bfloat16, device=dev)
        eye[torch.arange(e - s), torch.arange(s, e)] = 1
        out = mod(eye)
        if torch.is_tensor(bias):
            out = out - bias
        cols.append(out.T.to(torch.bfloat16))
    return torch.cat(cols, dim=1)


@torch.no_grad()
def ce_per_sequence(model, batches):
    """Cross-entropy of each batch separately (the mean is the usual CE)."""
    dev = next(model.parameters()).device
    out = []
    for b in batches:
        ids = b["input_ids"].to(dev)
        logits = model(ids, use_cache=False).logits
        out.append(F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                                   ids[:, 1:].reshape(-1)).item())
        del logits
    return out
