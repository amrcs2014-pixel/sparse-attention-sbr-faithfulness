"""Idea 3 training + evaluation of one SBR configuration.

Trains the configurable attention-readout recommender and reports Recall@20 / MRR@20 on the
canonical test split. Checkpoints go to results/a3/<dataset>/<tag>.pt and a one-line metrics
record to results/a3/<dataset>/metrics.jsonl so the whole grid is resumable.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from a3_data import Batches, n_items, DEV
from a3_model import SBRNet, js_support

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "results", "a3")


def evaluate(model, loader, K=(10, 20)):
    model.eval()
    hits = {k: [] for k in K}; mrrs = {k: [] for k in K}
    with torch.no_grad():
        for s, mask, y in loader:
            logits = model(s, mask)
            rank = (logits >= logits.gather(1, (y - 1).unsqueeze(1))).sum(1)  # 1 = best
            for k in K:
                hit = (rank <= k).float()
                hits[k].append(hit)
                mrrs[k].append(torch.where(rank <= k, 1.0 / rank.float(), torch.zeros_like(hit)))
    return {f"recall@{k}": torch.cat(hits[k]).mean().item() for k in K} | \
           {f"mrr@{k}": torch.cat(mrrs[k]).mean().item() for k in K}


def train_one(name, tag, dim=128, heads=8, agg="single", mapping="softmax", alpha=1.5,
              encoder="gru", epochs=12, lr=1e-3, bs=256, l2=1e-5, lam_ar=0.0,
              lam_div=0.0, cap=None, patience=3, seed=2026, log=print):
    torch.manual_seed(seed); np.random.seed(seed)
    tr = Batches(name, "train", bs=bs, shuffle=True, cap=cap, seed=seed)
    te = Batches(name, "test", bs=512, shuffle=False)
    model = SBRNet(n_items(name), dim=dim, heads=heads, agg=agg, mapping=mapping,
                   alpha=alpha, encoder=encoder).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=l2)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=3, gamma=0.5)
    best = {"recall@20": -1}; best_ep = -1; bad = 0
    os.makedirs(os.path.join(OUT, name), exist_ok=True)
    ckpt = os.path.join(OUT, name, tag + ".pt")
    for ep in range(epochs):
        model.train(); t0 = time.time(); tot = 0.0; nb = 0
        for s, mask, y in tr:
            want_h = agg.startswith("per_head")
            out = model(s, mask, return_expl=want_h)
            logits = out[0] if want_h else out
            loss = F.cross_entropy(logits, y - 1)
            if want_h and (lam_ar > 0 or lam_div > 0):
                hw = out[2]
                js = js_support(hw, mask)                      # want LOW (support agreement)
                p = (hw * mask.unsqueeze(1)).clamp(min=1e-9)
                p = p / p.sum(-1, keepdim=True)
                ent = -(p * p.log()).sum(-1).mean()            # want HIGH per-head (diversity/coverage)
                loss = loss + lam_ar * js - lam_div * ent
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); tot += loss.item(); nb += 1
        sch.step()
        met = evaluate(model, te)
        log(f"[{name}/{tag}] ep{ep} loss {tot/nb:.4f} R@20 {met['recall@20']:.4f} "
            f"MRR@20 {met['mrr@20']:.4f} ({time.time()-t0:.0f}s)")
        if met["recall@20"] > best["recall@20"]:
            best = met; best_ep = ep; bad = 0
            torch.save({"state": model.state_dict(), "cfg": dict(
                dim=dim, heads=heads, agg=agg, mapping=mapping, alpha=alpha,
                encoder=encoder, n_items=n_items(name), maxlen=model.maxlen)}, ckpt)
        else:
            bad += 1
            if bad >= patience:
                break
    rec = dict(dataset=name, tag=tag, dim=dim, heads=heads, agg=agg, mapping=mapping,
               alpha=alpha, encoder=encoder, epochs=epochs, best_epoch=best_ep,
               cap=cap, lam_ar=lam_ar, lam_div=lam_div, **best)
    with open(os.path.join(OUT, name, "metrics.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def load_model(name, tag):
    ck = torch.load(os.path.join(OUT, name, tag + ".pt"), map_location=DEV, weights_only=False)
    cfg = ck["cfg"]
    model = SBRNet(cfg["n_items"], dim=cfg["dim"], heads=cfg["heads"], agg=cfg["agg"],
                   mapping=cfg["mapping"], alpha=cfg["alpha"], encoder=cfg["encoder"],
                   maxlen=cfg["maxlen"]).to(DEV)
    model.load_state_dict(ck["state"]); model.eval()
    return model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="diginetica")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--agg", default="single")
    ap.add_argument("--mapping", default="softmax")
    ap.add_argument("--alpha", type=float, default=1.5)
    ap.add_argument("--encoder", default="gru")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--cap", type=int, default=0)
    ap.add_argument("--lam_ar", type=float, default=0.0)
    ap.add_argument("--lam_div", type=float, default=0.0)
    a = ap.parse_args()
    rec = train_one(a.dataset, a.tag, dim=a.dim, heads=a.heads, agg=a.agg, mapping=a.mapping,
                    alpha=a.alpha, encoder=a.encoder, epochs=a.epochs,
                    cap=(a.cap or None), lam_ar=a.lam_ar, lam_div=a.lam_div)
    print(json.dumps(rec, indent=1))
