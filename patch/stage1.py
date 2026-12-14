"""Stage 1 -- quantizer-aligned structured correction.

For every linear layer of every decoder block we fit one multiplier per
(output channel, input group) plus one bias per output channel,

    y_hat = (A . E * W_q) x~ + b,        (A . E)[c, i] = A[c, G(i)]

where G is the input grouping the base quantizer already uses (so no new
grouping is introduced) and x~ is the input the quantized model actually sees.
The target is the full-precision layer applied to the same x~, i.e. only the
error made inside the layer; what the previous layers passed on is Stage 2's
job. Sites are fitted in execution order, so each site sees the corrections
already applied upstream.

Solving is closed form: the objective splits over output channels, leaving one
(G+1) x (G+1) normal equation per channel, built from second moments of x~.

Usage: python -m patch.stage1 <model dir> --bits 2 --group 128
Output: <checkpoints>/<model>-gptq-w<bits>g<group>/stage1/state.pt
"""
import argparse
import json
from datetime import datetime

import torch

from patch import config
from patch.calib import get_calib
from patch.modeling import dense_weight, decoder_layers, load_fp, load_quantized, model_name


def group_permutation(g_idx, G):
    """Column order that gathers each group together, and the group sizes. With
    activation ordering g_idx is not monotone."""
    return torch.argsort(g_idx, stable=True), torch.bincount(g_idx, minlength=G)


def solve(Wq, CR, ysum, yy, Rn, sn, order, gs, G, ridge=config.RIDGE):
    """Per-output-channel normal equations for (A, beta).

    Rn = E[x~ x~^T], sn = E[x~], CR = E[y x~^T], ysum = E[y], yy = E||y||^2.
    The system is scaled by its diagonal before solving, so the ridge term acts
    on a unit diagonal and barely moves the solution.
    """
    d_out = Wq.shape[0]
    dev = Wq.device
    Wp = Wq[:, order].reshape(d_out, G, gs)
    Rp = Rn[order][:, order]
    A = torch.empty(d_out, G, G, dtype=torch.float32, device=dev)
    for j in range(G):                      # A[c,j,k] = sum Wp[c,j,a] Rp[j,a,k,b] Wp[c,k,b]
        Tj = Wp[:, j, :] @ Rp[j * gs:(j + 1) * gs, :]
        A[:, j, :] = (Tj.reshape(d_out, G, gs) * Wp).sum(-1)
    del Rp
    rhs = (Wq * CR)[:, order].reshape(d_out, G, gs).sum(-1)
    ps = (Wq * sn.unsqueeze(0))[:, order].reshape(d_out, G, gs).sum(-1)

    k = G + 1
    Af = torch.zeros(d_out, k, k, dtype=torch.float64, device=dev)
    bf = torch.empty(d_out, k, dtype=torch.float64, device=dev)
    Af[:, :G, :G] = A.double()
    bf[:, :G] = rhs.double()
    Af[:, :G, G] = ps.double()
    Af[:, G, :G] = ps.double()
    Af[:, G, G] = 1.0
    bf[:, G] = ysum.double()
    del A

    dsc = Af.diagonal(dim1=1, dim2=2).clamp(min=1e-30).sqrt()
    At = Af / (dsc.unsqueeze(2) * dsc.unsqueeze(1))
    bt = bf / dsc
    eye = torch.eye(k, dtype=torch.float64, device=dev)
    lam = ridge
    for _ in range(8):
        try:
            th = torch.linalg.solve(At + lam * eye, bt.unsqueeze(-1)).squeeze(-1)
            if torch.isfinite(th).all():
                break
        except Exception:
            pass
        lam *= 100
    else:
        raise RuntimeError("normal equations did not solve")
    theta = th / dsc

    # dsc[c,j] is how much group j contributes to output channel c. Where that
    # is zero the coefficient is unidentified -- any value gives the same output
    # -- and dividing by it blows up, so those entries are left at identity.
    # This is exact, not an approximation, and the ridge term cannot do it: it
    # acts in the scaled coordinates and never enters this division.
    dead = dsc < (dsc.max(dim=1, keepdim=True).values * config.DEAD_GROUP_REL).clamp(min=1e-30)
    if bool(dead.any()):
        identity = torch.ones_like(theta)
        identity[:, G] = 0.0
        theta = torch.where(dead, identity, theta)

    err = yy - 2 * (theta * bf).sum().item() + torch.einsum("ck,ckl,cl->", theta, Af, theta).item()
    return theta[:, :G].float(), theta[:, G].float(), err


def layer_error(W_eff, beta, CR, ysum, yy, Rn, sn):
    """E||y - (W_eff x + beta)||^2."""
    WR = W_eff @ Rn
    quad = (W_eff * WR).sum() + 2 * (beta * (W_eff @ sn)).sum() + beta.pow(2).sum()
    lin = (W_eff * CR).sum() + (beta * ysum).sum()
    return (yy - 2 * lin + quad).item()


class AddBias:
    """Forward hook adding the fitted bias. In a packed checkpoint this becomes
    the layer's own bias term."""

    def __init__(self, beta):
        self.beta = beta

    def __call__(self, module, args, out):
        return out + self.beta.to(out.device, out.dtype)


def apply_site(module, alpha, beta):
    """Fold A into the group scales the quantizer already stores, and register
    the bias. No extra matrix multiply is introduced."""
    sc = module.scales
    sc.data = (sc.data.float() * alpha.T.to(sc.device)).to(sc.dtype)
    module.register_forward_hook(AddBias(beta))


def capture_block_input(model, layers, batches, device):
    """Run the calibration set up to the first decoder block and keep its input,
    together with the keyword arguments the blocks are called with."""
    class Stop(Exception):
        pass

    class Catcher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.args = self.kwargs = None

        def forward(self, *args, **kwargs):
            self.args, self.kwargs = args, kwargs
            raise Stop

    catcher = Catcher()
    original, layers[0] = layers[0], catcher
    hidden, kwargs = [], None
    try:
        with torch.no_grad():
            for b in batches:
                try:
                    model(b["input_ids"].to(device), use_cache=False)
                except Stop:
                    pass
                args, kw = catcher.args, dict(catcher.kwargs)
                for key in ("past_key_values", "past_key_value", "use_cache"):
                    kw.pop(key, None)
                kw["use_cache"] = False
                x = args[0] if args else kw.pop("hidden_states")
                hidden.append(x.detach().to(torch.bfloat16))
                if kwargs is None:
                    kwargs = kw
    finally:
        layers[0] = original
    return hidden, kwargs


def fit(model_dir, bits=2, group=128, fp_on_cpu=False, device="cuda:0"):
    name = model_name(model_dir)
    qdir = config.quant_dir(name, bits, group)
    assert (qdir / "quantize_done.json").exists(), f"quantize first: {qdir}"

    from transformers import AutoTokenizer
    calib = get_calib(AutoTokenizer.from_pretrained(model_dir))

    fp = load_fp(model_dir, device_map=("cpu" if fp_on_cpu else device))
    q = load_quantized(qdir, device_map=device)
    q_layers = decoder_layers(q)
    hidden, block_kwargs = capture_block_input(q, q_layers, calib, device)

    sites, report = {}, []
    checks = {"solve_residual_max_rel": 0.0, "regression_count": 0, "apply_max_rel": 0.0}
    store = {}

    def capture_input(module, args, kwargs):
        store["x"] = (args[0] if args else kwargs["hidden_states"]).detach()

    for i in range(len(q_layers)):
        fp_named = {n: m for n, m in fp.named_modules() if f".layers.{i}." in n}
        q_named = {n: m for n, m in q.named_modules() if f".layers.{i}." in n}
        for stage in config.STAGES:
            q_names = [next(n for n in q_named if n.endswith(f".layers.{i}.{s}")) for s in stage]
            fp_names = [next(n for n in fp_named if n.endswith(f".layers.{i}.{s}")) for s in stage]
            q_mods = [q_named[n] for n in q_names]
            fp_mods = [fp_named[n] for n in fp_names]
            d_in = q_mods[0].in_features

            # Second moments of the input this stage sees, under the corrections
            # already applied to earlier stages.
            R = torch.zeros(d_in, d_in, dtype=torch.float64, device=device)
            s_acc = torch.zeros(d_in, dtype=torch.float64, device=device)
            n_tok, probe = 0, None
            handle = q_mods[0].register_forward_pre_hook(capture_input, with_kwargs=True)
            with torch.no_grad():
                for b in range(len(calib)):
                    q_layers[i](hidden[b], **block_kwargs)
                    x = store.pop("x").float().reshape(-1, d_in)
                    if probe is None:
                        probe = x[:256].clone()     # sites in a stage share their input
                    R += (x.T @ x).double()         # products in fp32, accumulation in fp64
                    s_acc += x.sum(0).double()
                    n_tok += x.shape[0]
            handle.remove()
            Rn, sn = (R / n_tok).float(), (s_acc / n_tok).float()
            del R, s_acc

            for site, q_name, q_mod, fp_mod in zip(stage, q_names, q_mods, fp_mods):
                d_out = q_mod.out_features
                g_idx = q_mod.g_idx.long().to(device)
                G = int(q_mod.scales.shape[0])
                assert q_mod.scales.shape == (G, d_out), f"scales shape {tuple(q_mod.scales.shape)}"
                order, sizes = group_permutation(g_idx, G)
                assert int(sizes.min()) == int(sizes.max()), "group sizes are not uniform"
                gs = int(sizes[0])

                Wq = dense_weight(q_mod, device).float()
                Wfp = fp_mod.weight.detach().to(device, torch.float32)
                q_bias = getattr(q_mod, "bias", None)
                fp_bias = getattr(fp_mod, "bias", None)
                db = None
                if q_bias is not None or fp_bias is not None:
                    db = ((fp_bias.detach().to(device, torch.float32) if fp_bias is not None else 0)
                          - (q_bias.detach().to(device, torch.float32) if q_bias is not None else 0))
                    if not torch.is_tensor(db):
                        db = torch.zeros(d_out, device=device)
                WfpR = Wfp @ Rn
                CR = WfpR if db is None else WfpR + db.unsqueeze(1) * sn.unsqueeze(0)
                ysum = Wfp @ sn
                yy = (Wfp * WfpR).sum(1)
                if db is not None:
                    yy = yy + 2.0 * db * ysum + db.pow(2)
                    ysum = ysum + db
                yy = yy.sum().item()
                del WfpR, Wfp

                before = layer_error(Wq, torch.zeros(d_out, device=device), CR, ysum, yy, Rn, sn)
                alpha, beta, err = solve(Wq, CR, ysum, yy, Rn, sn, order, gs, G)
                direct = layer_error(Wq * alpha[:, g_idx], beta, CR, ysum, yy, Rn, sn)
                checks["solve_residual_max_rel"] = max(
                    checks["solve_residual_max_rel"], abs(direct - err) / max(abs(err), 1e-30))
                if err > before * (1 + 1e-6):
                    checks["regression_count"] += 1

                # The applied layer must reproduce the analytic prediction.
                with torch.no_grad():
                    predicted = probe @ (alpha[:, g_idx] * Wq).T + beta.unsqueeze(0)
                    if q_bias is not None:
                        predicted = predicted + q_bias.detach().float().unsqueeze(0)
                apply_site(q_mod, alpha, beta)
                with torch.no_grad():
                    actual = q_mod(probe.to(q_mod.scales.dtype)).float()
                rel = ((actual - predicted).abs()
                       / predicted.abs().clamp(min=1e-2))[predicted.abs() > 1e-2]
                if rel.numel():
                    checks["apply_max_rel"] = max(checks["apply_max_rel"], rel.median().item())

                sites[q_name] = {"alpha": alpha.cpu(), "beta": beta.cpu()}
                report.append({"block": i, "site": site, "groups": G, "d_in": d_in, "d_out": d_out,
                               "error_before": before, "error_after": err,
                               "removed": 1.0 - err / max(before, 1e-30)})
                del Wq, CR, alpha, beta, predicted, actual
                torch.cuda.empty_cache()
            del Rn, sn, probe
            torch.cuda.empty_cache()

        with torch.no_grad():                       # advance the stream through the corrected block
            for b in range(len(calib)):
                out = q_layers[i](hidden[b], **block_kwargs)
                hidden[b] = (out[0] if isinstance(out, tuple) else out).detach().to(torch.bfloat16)
        if i % 4 == 0:
            removed = [r["removed"] for r in report if r["block"] == i]
            print(f"[stage1] {name}: block {i}/{len(q_layers)} | "
                  f"layer error removed {sum(removed) / len(removed):.3f}", flush=True)

    n_params = sum(p["alpha"].numel() + p["beta"].numel() for p in sites.values())
    removed = sum(r["removed"] for r in report) / len(report)
    meta = {"stage": 1, "quantizer": "gptq", "bits": bits, "group": group,
            "sites": len(sites), "parameters": n_params, "ridge": config.RIDGE,
            "calibration": f"c4 {len(calib)}x{config.CALIB_SEQLEN} seed {config.CALIB_SEED}",
            "target": "full-precision layer on the quantized input (in-layer error only)",
            "protocol": "sites fitted in execution order; upstream corrections applied",
            "mean_error_removed": removed, "checks": checks,
            "date": datetime.now().astimezone().isoformat(timespec="seconds")}
    out = qdir / config.STAGE1_DIR
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"sites": sites, "meta": meta}, out / "state.pt")
    (out / "report.json").write_text(json.dumps({"meta": meta, "per_site": report}, indent=1))

    print(f"\n[stage1] {name}/gptq-w{bits}g{group}: {len(sites)} sites | "
          f"{n_params:,} parameters | mean layer error removed {removed:.3f}")
    print(f"[stage1] checks -- solve residual {checks['solve_residual_max_rel']:.2e} | "
          f"regressions {checks['regression_count']} | applied {checks['apply_max_rel']:.2e}")
    print(f"[stage1] saved: {out / 'state.pt'}")
    return out / "state.pt"


def main():
    ap = argparse.ArgumentParser(description="Stage 1: structured local correction")
    ap.add_argument("model", help="local model directory (see scripts/download.sh)")
    ap.add_argument("--bits", type=int, default=2)
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--fp-cpu", action="store_true",
                    help="keep the full-precision model on CPU and move layer weights as "
                         "needed; only its weights are used, so results are unchanged")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    fit(args.model, args.bits, args.group, args.fp_cpu, args.device)


if __name__ == "__main__":
    main()
