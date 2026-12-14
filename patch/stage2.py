"""Stage 2 -- per-site end-to-end gate.

Stage 1 fits each layer against its own target and therefore cannot know how
much of its correction survives, or is amplified, further down the network. One
scalar per site decides that:

    g_s = sigmoid(theta_s),   A_s(g_s) = 1 + g_s (A_s - 1),   b_s(g_s) = g_s beta_s

The thetas are trained together against the end-to-end loss -- the KL from the
full-precision model's next-token distribution -- on a held-out selection set,
so each gradient carries the effect of everything downstream. Nothing else is
trained: the weights and the Stage 1 coefficients stay fixed, and the gate is
interpolated inside A, which keeps the correction foldable. Every gate starts
at the same value, g = 0.5.

Usage: python -m patch.stage2 <model dir> --bits 2 --group 128
Output: <checkpoints>/<model>-gptq-w<bits>g<group>/stage2/state.pt
"""
import argparse
import json
import math
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F

from patch import config
from patch.calib import get_calib
from patch.modeling import (ce_per_sequence, load_fp, load_quantized, model_name,
                            probe_weight)
from patch.stage1 import AddBias


class HookedGates:
    """Stage 1 coefficients applied the way deployment applies them, with gates
    that can be changed in place."""

    def __init__(self, model, state):
        named = dict(model.named_modules())
        self.sites = {}
        for name, p in state["sites"].items():
            mod = named[name]
            dev = mod.scales.device
            hook = AddBias(torch.zeros_like(p["beta"]).to(dev))
            mod.register_forward_hook(hook)
            self.sites[name] = {"module": mod, "scales": mod.scales.data.clone(),
                                "alpha": p["alpha"].to(dev).float(),
                                "beta": p["beta"].to(dev).float(), "hook": hook}
        self.names = list(self.sites)

    def set(self, name, g):
        s = self.sites[name]
        alpha = 1.0 + g * (s["alpha"] - 1.0)
        s["module"].scales.data = (s["scales"].float() * alpha.T).to(s["scales"].dtype)
        s["hook"].beta = g * s["beta"]

    def set_all(self, gates):
        for name in self.names:
            self.set(name, gates if isinstance(gates, float) else gates[name])


class GateSite(nn.Module):
    """Differentiable stand-in for a corrected layer:
    y = W_q x (+bias) + g (D x + beta) with D = (A . E - 1) * W_q."""

    def __init__(self, Wq, D, beta, bias):
        super().__init__()
        self.register_buffer("Wq", Wq)
        self.register_buffer("D", D)
        self.register_buffer("beta", beta)
        self.bias0 = None if bias is None else nn.Parameter(bias, requires_grad=False)
        self.g = None
        self.in_features, self.out_features = Wq.shape[1], Wq.shape[0]

    def forward(self, x):
        base = F.linear(x, self.Wq, None if self.bias0 is None else self.bias0)
        return base + self.g.to(x.dtype) * (F.linear(x, self.D) + self.beta.to(x.dtype))


class GateSiteLean(GateSite):
    """Same computation with D rebuilt on the fly and recomputed in the backward
    pass, for models too large to hold every D."""

    def __init__(self, Wq, alpha, g_idx, beta, bias):
        nn.Module.__init__(self)
        self.register_buffer("Wq", Wq)
        self.register_buffer("alpha", alpha.to(torch.bfloat16))
        self.register_buffer("g_idx", g_idx)
        self.register_buffer("beta", beta)
        self.bias0 = None if bias is None else nn.Parameter(bias, requires_grad=False)
        self.g = None
        self.in_features, self.out_features = Wq.shape[1], Wq.shape[0]

    def _correction(self, x):
        return F.linear(x, self.Wq * (self.alpha[:, self.g_idx] - 1.0))

    def forward(self, x):
        from torch.utils.checkpoint import checkpoint
        base = F.linear(x, self.Wq, None if self.bias0 is None else self.bias0)
        corr = checkpoint(self._correction, x, use_reentrant=False) + self.beta.to(x.dtype)
        return base + self.g.to(x.dtype) * corr


def build_sites(model, state, lean=False):
    """Replace each corrected layer by its differentiable form. The quantized
    weight is read off the layer itself rather than re-derived."""
    named = dict(model.named_modules())
    sites = {}
    for name, p in state["sites"].items():
        mod = named[name]
        Wq = probe_weight(mod)
        alpha = p["alpha"].to(Wq.device).float()
        beta = p["beta"].to(Wq.device).float()
        bias = getattr(mod, "bias", None)
        bias = None if not torch.is_tensor(bias) else bias.detach().to(torch.bfloat16)
        if lean:
            site = GateSiteLean(Wq, alpha, mod.g_idx.long().to(Wq.device), beta, bias)
        else:
            D = (Wq.float() * (alpha[:, mod.g_idx.long().to(Wq.device)] - 1.0)).to(torch.bfloat16)
            site = GateSite(Wq, D, beta, bias)
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent), child, site)
        sites[name] = site
        torch.cuda.empty_cache()
    return sites


@torch.no_grad()
def fp_logprobs(fp, batches, device):
    return [F.log_softmax(fp(b["input_ids"].to(device), use_cache=False).logits.float(), -1).half()
            for b in batches]


def kl_loss(model, batch, logp_fp, device):
    logits = model(batch["input_ids"].to(device), use_cache=False).logits.float()
    logp_q = F.log_softmax(logits, -1)
    p = logp_fp.float().exp()
    return (p * (logp_fp.float() - logp_q)).sum(-1).mean()


def fit(model_dir, bits=2, group=128, lean=False, g0=config.GATE_INIT,
        steps=config.GATE_STEPS, lr=config.GATE_LR, patience=config.GATE_PATIENCE,
        n_sel=config.GATE_N_SEL, n_rep=config.GATE_N_REP, device="cuda:0"):
    from transformers import AutoTokenizer

    name = model_name(model_dir)
    qdir = config.quant_dir(name, bits, group)
    state = torch.load(qdir / config.STAGE1_DIR / "state.pt", map_location="cpu",
                       weights_only=False)
    start = time.time()

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    heldout = get_calib(tokenizer, n_samples=n_sel + n_rep, split="heldout")
    sel, rep = heldout[:n_sel], heldout[n_sel:]

    # Starting point, measured through the applied path: every gate at g0.
    q = load_quantized(qdir, device_map=device)
    hooked = HookedGates(q, state)
    names = hooked.names
    hooked.set_all(float(g0))
    start_ce = sum(ce_per_sequence(q, sel)) / len(sel)
    rep_start = ce_per_sequence(q, rep)
    print(f"[stage2] start g={g0}: selection CE {start_ce:.4f}", flush=True)
    del q, hooked
    torch.cuda.empty_cache()

    # Reference distributions. The full-precision model is loaded and released
    # before the quantized one, so the two never sit on the device together.
    fp = load_fp(model_dir, device_map=device)
    logp_fp = fp_logprobs(fp, sel, device)
    del fp
    torch.cuda.empty_cache()

    q = load_quantized(qdir, device_map=device)
    sites = build_sites(q, state, lean=lean)
    for p in q.parameters():
        p.requires_grad_(False)
    if lean:
        q.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        q.train()          # checkpointing only runs in training mode; these models have no dropout

    g_init = min(max(g0, 0.05), 0.95)          # keep the initial logit finite
    theta = nn.Parameter(torch.full((len(names),), math.log(g_init / (1 - g_init)), device=device))

    def set_gates(values):
        for i, n in enumerate(names):
            sites[n].g = values[i]

    with torch.no_grad():
        set_gates(torch.sigmoid(theta))
        dense_ce = sum(ce_per_sequence(q, sel)) / len(sel)
    agreement = abs(dense_ce - start_ce) / start_ce
    print(f"[stage2] differentiable form vs applied path at g={g0}: "
          f"{dense_ce:.5f} vs {start_ce:.5f} (relative {agreement:.2e})", flush=True)
    assert agreement < 5e-3, "the differentiable form does not match the applied path"

    optimizer = torch.optim.Adam([theta], lr=lr)
    best = {"loss": float("inf"), "theta": theta.detach().clone(), "step": 0}
    trace = []
    for step in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for i, batch in enumerate(sel):
            set_gates(torch.sigmoid(theta))    # a fresh graph per batch
            loss = kl_loss(q, batch, logp_fp[i], device) / len(sel)
            loss.backward()
            total += loss.item()
        g = torch.sigmoid(theta.detach())
        trace.append({"step": step, "loss": total, "g_mean": g.mean().item(),
                      "g_min": g.min().item(), "g_max": g.max().item()})
        if total < best["loss"] - 1e-6:
            best = {"loss": total, "theta": theta.detach().clone(), "step": step}
        if step % 5 == 0 or step == steps:
            print(f"[stage2] step {step:3d} | selection KL {total:.5f} | "
                  f"g mean {g.mean():.3f} [{g.min():.3f}, {g.max():.3f}]", flush=True)
        if step - best["step"] >= patience:
            print(f"[stage2] no improvement for {patience} steps (best {best['step']})", flush=True)
            break
        if step < steps:
            optimizer.step()

    gates = {n: float(v) for n, v in zip(names, torch.sigmoid(best["theta"]))}
    del q, sites, logp_fp
    torch.cuda.empty_cache()

    # Report on the held-out sequences that were not used for fitting, through
    # the applied path.
    q = load_quantized(qdir, device_map=device)
    hooked = HookedGates(q, state)
    hooked.set_all(gates)
    sel_after = sum(ce_per_sequence(q, sel)) / len(sel)
    rep_gated = ce_per_sequence(q, rep)
    del q, hooked
    torch.cuda.empty_cache()

    diff = torch.tensor(rep_start) - torch.tensor(rep_gated)
    se = (diff.std(unbiased=True) / (len(diff) ** 0.5)).item()
    mean_start = sum(rep_start) / len(rep_start)
    mean_gated = sum(rep_gated) / len(rep_gated)
    values = torch.tensor(list(gates.values()))

    meta = {**state["meta"], "stage": 2, "gate_per_site": gates, "gate_init": g0,
            "gate_mean": values.mean().item(),
            "gate_objective": f"held-out KL, Adam lr {lr}, best step {best['step']}",
            "report_ce_start": mean_start, "report_ce_gated": mean_gated,
            "report_improvement": diff.mean().item(), "report_2se": 2 * se,
            "date": datetime.now().astimezone().isoformat(timespec="seconds")}
    out = qdir / config.STAGE2_DIR
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"sites": state["sites"], "meta": meta}, out / "state.pt")
    (out / "report.json").write_text(json.dumps(
        {"meta": {k: v for k, v in meta.items() if k != "gate_per_site"},
         "gate_per_site": gates, "trace": trace}, indent=1))

    print(f"\n[stage2] {name}/gptq-w{bits}g{group}: gate mean {values.mean():.3f} "
          f"[{values.min():.3f}, {values.max():.3f}] | selection CE {start_ce:.4f} -> {sel_after:.4f}")
    print(f"[stage2] held-out CE start {mean_start:.4f} -> gated {mean_gated:.4f} "
          f"({diff.mean():+.4f}, 2 SE {2 * se:.4f}) | {time.time() - start:.0f}s")
    print(f"[stage2] saved: {out / 'state.pt'}")
    return out / "state.pt"


def main():
    ap = argparse.ArgumentParser(description="Stage 2: per-site end-to-end gate")
    ap.add_argument("model", help="local model directory (see scripts/download.sh)")
    ap.add_argument("--bits", type=int, default=2)
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--lean", action="store_true",
                    help="recompute activations and corrections instead of storing them; "
                         "same arithmetic, less memory")
    ap.add_argument("--g0", type=float, default=config.GATE_INIT, help="starting gate")
    ap.add_argument("--steps", type=int, default=config.GATE_STEPS)
    ap.add_argument("--lr", type=float, default=config.GATE_LR)
    ap.add_argument("--patience", type=int, default=config.GATE_PATIENCE)
    ap.add_argument("--n-sel", type=int, default=config.GATE_N_SEL)
    ap.add_argument("--n-rep", type=int, default=config.GATE_N_REP,
                    help="held-out sequences used only to report")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    fit(args.model, args.bits, args.group, args.lean, args.g0, args.steps, args.lr,
        args.patience, args.n_sel, args.n_rep, args.device)


if __name__ == "__main__":
    main()
