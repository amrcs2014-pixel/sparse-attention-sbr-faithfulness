"""Idea 3: faithfulness and identifiability of the readout attention as an explanation.

Given a trained SBRNet checkpoint we compute, per session, an importance score over the session
positions from several explainers, then measure how well each explainer identifies the positions
the model actually relies on:

Explainers
  attn   : the readout attention weight a_i (the claimed explanation).
  grad   : input x gradient  |< d logit_pred / d h_i , h_i >|  at the contextualised item.
  attn_rollout : attention through the readout only (== attn here; kept for interface parity).
  random : random importance (control).

Faithfulness metrics (all w.r.t. the model's own top-1 item on the full session, "pred")
  del_auc  : area under the curve of pred-probability as positions are removed most-important-first,
             normalised by the full-session probability. LOWER = more faithful (removing items the
             explainer calls important destroys the prediction fast).
  ins_auc  : pred-probability as positions are added most-important-first from empty. HIGHER = better.
  comp     : comprehensiveness (ERASER): p_pred(full) - p_pred(remove top-20% important).  Higher=better.
  suff     : sufficiency: p_pred(full) - p_pred(keep only top-20% important).  LOWER (closer 0)=better.
  flip@1   : fraction of sessions whose top-1 recommendation changes when the single highest-importance
             (non-last) item is removed.  Compared against removing a random item (flip_rand@1).

Identifiability (sparse maps only): how much the zero/support set is a temperature artefact.
  We rescale the readout logits by 1/tau and recompute the sparse map; we report support size vs tau
  and the Jaccard stability of the support between adjacent tau, plus the "margin" distribution of the
  zeroed items (how far below threshold they sit). Non-identifiable zeros flip with small tau changes.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from entmax import sparsemax, entmax_bisect

from a3_data import Batches, DEV
from a3_model import apply_map

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "results", "a3")


# ------------------------------------------------------------------ importances
def readout_logits(model, ctx, mask):
    ro = model.readout
    qlast = model.last_item_rep(ctx, mask)
    q = ro.split(ro.Wq(qlast).unsqueeze(1))
    k = ro.split(ro.Wk(ctx))
    logit_h = (q * k).sum(-1) / math.sqrt(ro.hd)        # [B,H,L]
    return logit_h, qlast


def explain(model, seqs, mask):
    """Return dict of [B,L] importances (masked) and the predicted item ids [B]."""
    ctx = model.contextualise(seqs, mask)
    logits_full, expl, heads_w, _ = _forward_expl(model, seqs, mask)
    pred = logits_full.argmax(1) + 1                    # item id
    imp = {}
    imp["attn"] = (expl * mask).detach()
    imp["random"] = torch.rand_like(imp["attn"]) * mask
    # input x gradient of the predicted logit wrt contextualised items
    ctx2 = model.contextualise(seqs, mask).detach().requires_grad_(True)
    rep, _ = model.readout(ctx2, model.last_item_rep(ctx2, mask), mask)
    sess = model.comb(torch.cat([rep, model.last(model.last_item_rep(ctx2, mask))], -1))
    lg = sess @ model.emb.weight[1:].t()
    sel = lg.gather(1, (pred - 1).unsqueeze(1)).sum()
    g, = torch.autograd.grad(sel, ctx2)
    imp["grad"] = ((g * ctx2).sum(-1).abs() * mask).detach()
    imp["ig"] = integrated_gradients(model, seqs, mask, pred).detach()
    return imp, pred.detach()


def integrated_gradients(model, seqs, mask, pred, steps=20):
    """IG of the predicted logit w.r.t. the contextualised item vectors, baseline = 0.
    Riemann sum over `steps` points; importance per position = |sum_dim IG|."""
    ctx = model.contextualise(seqs, mask).detach()
    total = torch.zeros_like(ctx)
    for a in torch.linspace(1.0 / steps, 1.0, steps, device=DEV):
        x = (ctx * a).requires_grad_(True)
        ql = model.last_item_rep(x, mask)
        rep, _ = model.readout(x, ql, mask)
        sess = model.comb(torch.cat([rep, model.last(ql)], -1))
        lg = sess @ model.emb.weight[1:].t()
        sel = lg.gather(1, (pred - 1).unsqueeze(1)).sum()
        g, = torch.autograd.grad(sel, x)
        total = total + g.detach()
    ig = (ctx * total / steps)
    return (ig.sum(-1).abs() * mask)


def _forward_expl(model, seqs, mask):
    want = model.readout.agg.startswith("per_head")
    out = model(seqs, mask, return_expl=True)
    return out[0], out[1], out[2], out[3]


def pred_prob(model, seqs, mask, pred):
    with torch.no_grad():
        lg = model(seqs, mask)
        p = torch.softmax(lg, 1)
        return p.gather(1, (pred - 1).unsqueeze(1)).squeeze(1)


def order_by(imp, mask):
    """Descending importance order of positions; padded positions pushed to the end."""
    neg = torch.where(mask, imp, torch.full_like(imp, -1e30))
    return neg.argsort(1, descending=True)              # [B,L]


def deletion_curve(model, seqs, mask, imp, pred, steps=10):
    B, L = seqs.shape
    lens = mask.sum(1)
    order = order_by(imp, mask)
    base = pred_prob(model, seqs, mask, pred).clamp(min=1e-9)
    fr = torch.linspace(0, 1, steps + 1, device=DEV)
    curve = []
    for f in fr:
        kcut = (f * lens.float()).round().long()        # remove this many top items
        rem = torch.zeros(B, L, dtype=torch.bool, device=DEV)
        ar = torch.arange(L, device=DEV).unsqueeze(0)
        pos_rank = ar < kcut.unsqueeze(1)                # ranks to remove
        rem.scatter_(1, order, pos_rank)
        keep = mask & ~rem
        keep[torch.arange(B, device=DEV), (lens - 1).clamp(min=0)] |= False  # last item may be removed too
        p = pred_prob(model, seqs, keep, pred)
        curve.append((p / base).mean().item())
    return curve


def insertion_curve(model, seqs, mask, imp, pred, steps=10):
    B, L = seqs.shape
    lens = mask.sum(1)
    order = order_by(imp, mask)
    base = pred_prob(model, seqs, mask, pred).clamp(min=1e-9)
    fr = torch.linspace(0, 1, steps + 1, device=DEV)
    curve = []
    ar = torch.arange(L, device=DEV).unsqueeze(0)
    for f in fr:
        kkeep = (f * lens.float()).round().long().clamp(min=1)
        inc = torch.zeros(B, L, dtype=torch.bool, device=DEV)
        inc.scatter_(1, order, ar < kkeep.unsqueeze(1))
        keep = mask & inc
        p = pred_prob(model, seqs, keep, pred)
        curve.append((p / base).mean().item())
    return curve


def comp_suff(model, seqs, mask, imp, pred, frac=0.2):
    B, L = seqs.shape
    lens = mask.sum(1)
    order = order_by(imp, mask)
    ar = torch.arange(L, device=DEV).unsqueeze(0)
    k = (frac * lens.float()).round().long().clamp(min=1)
    top = torch.zeros(B, L, dtype=torch.bool, device=DEV)
    top.scatter_(1, order, ar < k.unsqueeze(1))
    base = pred_prob(model, seqs, mask, pred)
    comp = base - pred_prob(model, seqs, mask & ~top, pred)     # remove top -> big drop good
    suff = base - pred_prob(model, seqs, mask & top, pred)      # keep only top -> near 0 good
    return comp.mean().item(), suff.mean().item()


def flip_at1(model, seqs, mask, imp, pred):
    B, L = seqs.shape
    lens = mask.sum(1)
    last = (lens - 1).clamp(min=0)
    # most important position excluding the last item
    imp2 = imp.clone()
    imp2[torch.arange(B, device=DEV), last] = -1e30
    top1 = order_by(imp2, mask)[:, 0]
    keep = mask.clone()
    multi = lens >= 2
    keep[torch.arange(B, device=DEV), top1] = ~multi & keep[torch.arange(B, device=DEV), top1]
    with torch.no_grad():
        new_pred = model(seqs, keep).argmax(1) + 1
    flip = ((new_pred != pred) & multi).float().sum() / multi.float().sum().clamp(min=1)
    # random control
    r = torch.rand(B, L, device=DEV)
    r[torch.arange(B, device=DEV), last] = -1
    r = r * mask
    rnd = order_by(r, mask)[:, 0]
    keep2 = mask.clone()
    keep2[torch.arange(B, device=DEV), rnd] = ~multi & keep2[torch.arange(B, device=DEV), rnd]
    with torch.no_grad():
        np2 = model(seqs, keep2).argmax(1) + 1
    fr = ((np2 != pred) & multi).float().sum() / multi.float().sum().clamp(min=1)
    return flip.item(), fr.item()


def auc(curve):
    c = np.asarray(curve)
    return float(np.trapezoid(c, dx=1.0 / (len(c) - 1)))


def run_faithfulness(name, tag, n=4000, steps=10, seed=3):
    from a3_train import load_model
    model = load_model(name, tag)
    te = Batches(name, "test", bs=512, shuffle=False, cap=n, seed=seed)
    agg = {}
    counts = 0
    acc = None
    for s, mask, y in te:
        multi = mask.sum(1) >= 2
        if multi.sum() == 0:
            continue
        s, mask = s[multi], mask[multi]
        imp, pred = explain(model, s, mask)
        rec = {}
        for ex in ["attn", "grad", "ig", "random"]:
            dc = deletion_curve(model, s, mask, imp[ex], pred, steps)
            ic = insertion_curve(model, s, mask, imp[ex], pred, steps)
            comp, suff = comp_suff(model, s, mask, imp[ex], pred)
            fl, flr = flip_at1(model, s, mask, imp[ex], pred)
            rec[ex] = dict(del_curve=dc, ins_curve=ic, del_auc=auc(dc), ins_auc=auc(ic),
                           comp=comp, suff=suff, flip=fl, flip_rand=flr, w=int(multi.sum()))
        if acc is None:
            acc = rec
            for ex in rec:
                for kk in ["del_curve", "ins_curve"]:
                    acc[ex][kk] = (np.asarray(rec[ex][kk]) * rec[ex]["w"])
                for kk in ["del_auc", "ins_auc", "comp", "suff", "flip", "flip_rand"]:
                    acc[ex][kk] = rec[ex][kk] * rec[ex]["w"]
        else:
            for ex in rec:
                for kk in ["del_curve", "ins_curve"]:
                    acc[ex][kk] = acc[ex][kk] + np.asarray(rec[ex][kk]) * rec[ex]["w"]
                for kk in ["del_auc", "ins_auc", "comp", "suff", "flip", "flip_rand"]:
                    acc[ex][kk] = acc[ex][kk] + rec[ex][kk] * rec[ex]["w"]
                acc[ex]["w"] += rec[ex]["w"]
    for ex in acc:
        w = acc[ex]["w"]
        for kk in ["del_curve", "ins_curve"]:
            acc[ex][kk] = (acc[ex][kk] / w).tolist()
        for kk in ["del_auc", "ins_auc", "comp", "suff", "flip", "flip_rand"]:
            acc[ex][kk] = acc[ex][kk] / w
    acc["_meta"] = dict(dataset=name, tag=tag, n_sessions=int(acc["attn"]["w"]))
    return acc


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="diginetica")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=4000)
    a = ap.parse_args()
    res = run_faithfulness(a.dataset, a.tag, n=a.n)
    os.makedirs(os.path.join(OUT, a.dataset), exist_ok=True)
    with open(os.path.join(OUT, a.dataset, f"faith_{a.tag}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: {kk: round(v, 4) for kk, vv in val.items()
                          for kk, v in [(kk, vv)] if kk in ("del_auc", "ins_auc", "comp", "suff", "flip", "flip_rand")}
                      for k, val in res.items() if k != "_meta"}, indent=1))
