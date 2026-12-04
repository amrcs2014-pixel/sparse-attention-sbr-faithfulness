"""Idea 3, Theorem 1 (numerical certificate): head-averaged attention logits equal a single
full-width attention logit, so the head-averaged ("cross-head consensus") map is single-head
attention at a rescaled temperature; the number of heads H changes ONLY the temperature.

Setup. For a query q and key k in R^d, split into H heads of width d_h = d/H. Per-head scaled
dot-product logit is  s_h = <q_h, k_h> / sqrt(d_h).  The averaged logit is
    s_avg = (1/H) sum_h s_h = (1/H) (1/sqrt(d_h)) sum_h <q_h,k_h> = (1/(H*sqrt(d_h))) <q,k>.
A single full-width head uses  s_single = <q,k>/sqrt(d).  Hence
    s_avg = s_single * sqrt(d) / (H*sqrt(d_h)) = s_single * sqrt(d/H) / H ... (collect)
          = s_single / sqrt(H).
So s_avg = s_single / sqrt(H): identical logits up to the constant factor 1/sqrt(H). Any
normaliser phi applied to {s_avg} equals phi applied to {s_single} at temperature sqrt(H).
The per-head decomposition carries NO extra information into the averaged score; heads cannot
"vote" or "disagree" through an average.

This script verifies the identity to machine precision on random tensors and on a trained
avg_logit checkpoint, and measures how the sparsemax support size changes with H (temperature).
"""
from __future__ import annotations

import json
import math
import os

import torch
from entmax import sparsemax

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def check_identity(d=512, L=20, B=2000, Hs=(1, 2, 4, 8, 16), seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(B, d, generator=g, dtype=torch.float64)
    k = torch.randn(B, L, d, generator=g, dtype=torch.float64)
    s_single = (k @ q.unsqueeze(-1)).squeeze(-1) / math.sqrt(d)      # [B,L]
    out = {}
    for H in Hs:
        dh = d // H
        qh = q.view(B, H, dh)
        kh = k.view(B, L, H, dh)
        s_h = torch.einsum("blhd,bhd->bhl", kh, qh) / math.sqrt(dh)  # [B,H,L]
        s_avg = s_h.mean(1)                                          # [B,L]
        pred = s_single / math.sqrt(H)
        max_abs = (s_avg - pred).abs().max().item()
        rel = max_abs / s_single.abs().max().item()
        # effect of H on the sparse support (same q,k; only temperature changes)
        supp = (sparsemax(s_avg, dim=-1) > 0).float().sum(1).mean().item()
        out[H] = dict(max_abs_err=max_abs, rel_err=rel, mean_support=supp)
    return out


def check_on_checkpoint(name="diginetica", tag="hspa_sparsemax_H8"):
    """If a trained avg_logit model exists, verify the identity on its actual readout logits."""
    from a3_train import load_model, OUT
    from a3_data import Batches
    ck = os.path.join(OUT, name, tag + ".pt")
    if not os.path.exists(ck):
        return {"skipped": f"no checkpoint {ck}"}
    model = load_model(name, tag)
    ro = model.readout
    te = Batches(name, "test", bs=512, shuffle=False)
    s, mask, y = next(iter(te))
    with torch.no_grad():
        ctx = model.contextualise(s, mask)
        qlast = model.last_item_rep(ctx, mask)
        q = ro.split(ro.Wq(qlast).unsqueeze(1))     # [B,H,1,hd]
        kk = ro.split(ro.Wk(ctx))                   # [B,H,L,hd]
        logit_h = (q * kk).sum(-1) / math.sqrt(ro.hd)   # [B,H,L]
        s_avg = logit_h.mean(1)
        # equivalent single head at temperature sqrt(H): full-width q.k / sqrt(d) / sqrt(H)
        qf = ro.Wq(qlast)                           # [B,d]
        kf = ro.Wk(ctx)                             # [B,L,d]
        s_single = torch.einsum("bld,bd->bl", kf, qf) / math.sqrt(ro.dim)
        pred = s_single / math.sqrt(ro.heads)
        valid = mask
        err = ((s_avg - pred).abs() * valid).max().item()
    return dict(checkpoint=tag, heads=ro.heads, dim=ro.dim, max_abs_err_on_valid=err)


if __name__ == "__main__":
    res = {"random": check_identity()}
    for name in ["diginetica", "Tmall", "Nowplaying"]:
        res[name] = check_on_checkpoint(name)
    os.makedirs(os.path.join(ROOT, "results", "a3"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "a3", "identity.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))
