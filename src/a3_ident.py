"""Idea 3: identifiability of the sparse attention support.

A sparse attention map sets some weights to exactly zero. The explanation story is that those
zeros mark items the model found irrelevant. This module tests whether the zeros are instead a
by-product of the normaliser's temperature (Theorem 1: in a head-averaged layer the temperature
is sqrt(H), a design constant, not a property of the data).

For a trained sparse model we recompute the readout logits and, for a grid of temperatures tau
(logits scaled by 1/tau), recompute the sparse map.  We report, over test sessions:
  support(tau)          : mean number of non-zero positions.
  jaccard(tau,tau')     : stability of the support set between adjacent temperatures.
  flip_frac             : fraction of (session,position) pairs whose in/out-of-support status changes
                          anywhere in the plausible band tau in [0.5, 2] x the trained temperature.
  unfaithful_zero       : among positions the trained map zeroes, the fraction whose removal still
                          changes the model's top-1 recommendation (zeroed yet influential => the
                          zero does not mean irrelevance).  Compared with the same quantity for
                          positions the map keeps.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import torch

from a3_data import Batches, DEV
from a3_model import apply_map
from a3_faith import readout_logits

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "results", "a3")


def sparse_map_from_logits(model, logit_h, mask):
    """Reproduce the model's readout weights [B,L] from head logits."""
    ro = model.readout
    if ro.agg in ("single", "avg_logit"):
        logits = logit_h.mean(1)
        logits = logits.masked_fill(~mask, -1e9)
        w = apply_map(logits, ro.mapping, ro.alpha)
        return w * mask, logits
    else:
        logits = logit_h.masked_fill(~mask.unsqueeze(1), -1e9)
        w = apply_map(logits, ro.mapping, ro.alpha)
        return (w * mask.unsqueeze(1)).mean(1), logits.mean(1)


def run_ident(name, tag, n=4000, seed=5, taus=None):
    from a3_train import load_model
    model = load_model(name, tag)
    if model.readout.mapping == "softmax":
        return {"skipped": "dense map has full support (not a sparse-support model)"}
    if taus is None:
        taus = [0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 2.0]
    te = Batches(name, "test", bs=512, shuffle=False, cap=n, seed=seed)

    supp = {t: 0.0 for t in taus}
    jac = {i: 0.0 for i in range(len(taus) - 1)}
    flip_tot = 0.0; pair_tot = 0.0
    uz_num = 0.0; uz_den = 0.0; uk_num = 0.0; uk_den = 0.0
    wtot = 0

    for s, mask, y in te:
        multi = mask.sum(1) >= 2
        if multi.sum() == 0:
            continue
        s, mask = s[multi], mask[multi]
        B, L = s.shape
        with torch.no_grad():
            ctx = model.contextualise(s, mask)
            logit_h, _ = readout_logits(model, ctx, mask)
            pred = model(s, mask).argmax(1) + 1
        in_supp = {}
        for t in taus:
            w, _ = sparse_map_from_logits(model, logit_h / t, mask)
            iset = (w > 1e-8) & mask
            in_supp[t] = iset
            supp[t] += iset.float().sum().item()
        for i in range(len(taus) - 1):
            a, b = in_supp[taus[i]], in_supp[taus[i + 1]]
            inter = (a & b).float().sum(1)
            union = (a | b).float().sum(1).clamp(min=1)
            jac[i] += (inter / union).sum().item()
        # flip across the plausible band 0.5..2.0
        band = [t for t in taus if 0.5 <= t <= 2.0]
        stacked = torch.stack([in_supp[t] for t in band], 0)   # [T,B,L]
        changed = (stacked.float().std(0) > 0) & mask
        flip_tot += changed.float().sum().item()
        pair_tot += mask.float().sum().item()
        # unfaithful zeros: positions zeroed at tau=1 whose removal flips top-1
        base = in_supp[1.0]
        zeroed = (~base) & mask
        kept = base & mask
        # removal effect, one position at a time is expensive; sample up to 1 zeroed & 1 kept per session
        for grp, num, den in (("z", "uz", "uz"), ):
            pass
        uz_n, uz_d, uk_n, uk_d = _removal_influence(model, s, mask, pred, zeroed, kept)
        uz_num += uz_n; uz_den += uz_d; uk_num += uk_n; uk_den += uk_d
        wtot += B

    res = dict(dataset=name, tag=tag, n_sessions=wtot,
               support={str(t): supp[t] / wtot for t in taus},
               jaccard_adjacent={f"{taus[i]}->{taus[i+1]}": jac[i] / wtot for i in range(len(taus) - 1)},
               flip_frac=flip_tot / max(pair_tot, 1),
               unfaithful_zero_rate=uz_num / max(uz_den, 1),
               influential_kept_rate=uk_num / max(uk_den, 1),
               taus=taus)
    return res


def _removal_influence(model, s, mask, pred, zeroed, kept, max_per=2, seed=0):
    """Fraction of sampled zeroed / kept positions whose single removal changes top-1."""
    B, L = s.shape
    g = torch.Generator(device="cpu").manual_seed(seed)

    def sample(flagmat):
        pos = torch.full((B, max_per), -1, dtype=torch.long)
        for b in range(B):
            idx = torch.nonzero(flagmat[b].cpu()).flatten()
            if len(idx) == 0:
                continue
            perm = idx[torch.randperm(len(idx), generator=g)[:max_per]]
            pos[b, :len(perm)] = perm
        return pos

    def flips(pos):
        num = 0.0; den = 0.0
        for j in range(pos.shape[1]):
            p = pos[:, j]
            has = p >= 0
            if has.sum() == 0:
                continue
            keep = mask.clone()
            bb = torch.arange(B, device=DEV)[has]
            keep[bb, p[has].to(DEV)] = False
            with torch.no_grad():
                npred = model(s, keep).argmax(1) + 1
            num += ((npred[has] != pred[has]).float().sum()).item()
            den += int(has.sum())
        return num, den

    zn, zd = flips(sample(zeroed))
    kn, kd = flips(sample(kept))
    return zn, zd, kn, kd


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="diginetica")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=4000)
    a = ap.parse_args()
    res = run_ident(a.dataset, a.tag, n=a.n)
    os.makedirs(os.path.join(OUT, a.dataset), exist_ok=True)
    with open(os.path.join(OUT, a.dataset, f"ident_{a.tag}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))
