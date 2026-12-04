"""Idea 3 model: a configurable attention-readout SBR recommender.

The recommender is deliberately standard (NARM/STAMP/DSAN family): an item-embedding
sequence is contextualised, then a *readout attention* assigns one weight a_i to every
session position; the session representation is the attention-weighted sum, combined with
the most-recent item, and scored against all item embeddings. The readout attention is the
layer whose weights are routinely presented as an explanation, so it is exactly what the
faithfulness/identifiability study audits.

The readout is fully configurable so we can compare, under one trained backbone:
  mapping in {softmax, sparsemax, entmax15, entmax(alpha)}        -- the normaliser
  heads   H >= 1                                                  -- number of attention heads
  agg in:
    'single'      : H is forced to 1 (one head).
    'avg_logit'   : head-averaged logits then ONE map -> shared weights (ST-AHM HSPA / "consensus").
    'per_head'    : map each head's logits separately -> per-head weights (standard multi-head).
    'per_head_ar' : per_head + an agreement regulariser applied at train time (our fix).

Explanation weight exposed per item:
  single/avg_logit : the shared weight w_i.
  per_head*        : the mean over heads  mean_h w_{h,i}  (also expose per-head for identifiability).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from entmax import entmax_bisect, entmax15 as _entmax15, sparsemax
from torch import nn

NEG = -1e9


def apply_map(logits, mapping, alpha, dim=-1):
    if mapping == "softmax":
        return torch.softmax(logits, dim=dim)
    if mapping == "sparsemax":
        return sparsemax(logits, dim=dim)
    if mapping == "entmax15":
        return _entmax15(logits, dim=dim)   # exact closed-form, faster than bisection
    if mapping == "entmax":
        a = alpha if torch.is_tensor(alpha) else torch.tensor(float(alpha), device=logits.device)
        return entmax_bisect(logits, a, dim=dim)
    raise ValueError(mapping)


class AttnReadout(nn.Module):
    def __init__(self, dim, heads=1, agg="single", mapping="softmax", alpha=1.5):
        super().__init__()
        if agg == "single":
            heads = 1
        assert dim % heads == 0
        self.dim, self.heads, self.hd = dim, heads, dim // heads
        self.agg, self.mapping, self.alpha = agg, mapping, alpha
        self.Wq = nn.Linear(dim, dim)
        self.Wk = nn.Linear(dim, dim)
        self.Wv = nn.Linear(dim, dim)

    def split(self, x):
        B, L, _ = x.shape
        return x.view(B, L, self.heads, self.hd).transpose(1, 2)  # [B,H,L,hd]

    def forward(self, ctx, query, mask, return_heads=False):
        """ctx:[B,L,d] query:[B,d] mask:[B,L] bool. Returns (session_rep [B,d], expl_w [B,L])."""
        B, L, _ = ctx.shape
        q = self.split(self.Wq(query).unsqueeze(1))          # [B,H,1,hd]
        k = self.split(self.Wk(ctx))                         # [B,H,L,hd]
        v = self.split(self.Wv(ctx))                         # [B,H,L,hd]
        logit_h = (q * k).sum(-1) / math.sqrt(self.hd)       # [B,H,L]
        m = mask.unsqueeze(1)                                # [B,1,L]
        logit_h = logit_h.masked_fill(~m, NEG)

        heads_w = None
        if self.agg in ("single", "avg_logit"):
            logits = logit_h.mean(1)                         # [B,L]  (single: H=1 so this is the one head)
            w = apply_map(logits, self.mapping, self.alpha)  # [B,L] shared
            w = w * mask
            ctx_h = torch.einsum("bl,bhld->bhd", w, v)       # [B,H,hd]
            rep = ctx_h.reshape(B, self.dim)
            expl = w
        else:  # per_head / per_head_ar
            w_h = apply_map(logit_h, self.mapping, self.alpha)   # [B,H,L]
            w_h = w_h * m
            ctx_h = torch.einsum("bhl,bhld->bhd", w_h, v)        # [B,H,hd]
            rep = ctx_h.reshape(B, self.dim)
            expl = w_h.mean(1)                                   # [B,L]
            heads_w = w_h
        if return_heads:
            return rep, expl, heads_w
        return rep, expl


class SBRNet(nn.Module):
    def __init__(self, n_items, dim=100, heads=1, agg="single", mapping="softmax",
                 alpha=1.5, encoder="gru", maxlen=19, dropout=0.25):
        super().__init__()
        self.n_items, self.dim, self.maxlen = n_items, dim, maxlen
        self.emb = nn.Embedding(n_items + 1, dim, padding_idx=0)
        self.pos = nn.Embedding(maxlen + 1, dim)                 # reversed position (0 = most recent)
        self.encoder = encoder
        if encoder == "gru":
            self.gru = nn.GRU(dim, dim, batch_first=True)
        elif encoder == "sa":
            self.sa_q = nn.Linear(dim, dim); self.sa_k = nn.Linear(dim, dim); self.sa_v = nn.Linear(dim, dim)
            self.sa_ln = nn.LayerNorm(dim)
        self.readout = AttnReadout(dim, heads, agg, mapping, alpha)
        self.last = nn.Linear(dim, dim, bias=False)
        self.comb = nn.Linear(2 * dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)
        self.reset()

    def reset(self):
        sd = 1.0 / math.sqrt(self.dim)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.uniform_(p, -sd, sd)
        nn.init.constant_(self.emb.weight[0], 0.0)

    def contextualise(self, seqs, mask):
        B, L = seqs.shape
        x = self.emb(seqs)                                        # [B,L,d] (right-padded)
        lens = mask.sum(1, keepdim=True)                          # [B,1]
        ar = torch.arange(L, device=seqs.device).unsqueeze(0)     # [1,L]
        rev = torch.clamp((lens - ar) * mask, min=0, max=self.maxlen).long()  # most recent=1, 0 on pad
        x = x + self.pos(rev)
        x = self.drop(x)
        if self.encoder == "gru":
            lens = mask.sum(1).clamp(min=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(x, lens, batch_first=True, enforce_sorted=False)
            out, _ = self.gru(packed)
            ctx, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=L)
        elif self.encoder == "sa":
            qv = self.sa_q(x); kv = self.sa_k(x); vv = self.sa_v(x)
            att = qv @ kv.transpose(1, 2) / math.sqrt(self.dim)
            att = att.masked_fill(~mask.unsqueeze(1), NEG)
            att = torch.softmax(att, -1) * mask.unsqueeze(1)
            ctx = self.sa_ln(x + vv.transpose(1, 2).bmm(att.transpose(1, 2)).transpose(1, 2)
                             if False else x + att.bmm(vv))
        else:
            ctx = x
        return ctx

    def last_item_rep(self, ctx, mask):
        idx = mask.sum(1).long() - 1                              # last real item (right-padded)
        return ctx[torch.arange(ctx.size(0), device=ctx.device), idx]

    def forward(self, seqs, mask, return_expl=False):
        ctx = self.contextualise(seqs, mask)
        qlast = self.last_item_rep(ctx, mask)
        out = self.readout(ctx, qlast, mask, return_heads=return_expl)
        rep, expl = out[0], out[1]
        heads_w = out[2] if return_expl else None
        sess = self.comb(torch.cat([rep, self.last(qlast)], -1))
        logits = sess @ self.emb.weight[1:].t()                   # [B, n_items]
        if return_expl:
            return logits, expl, heads_w, ctx
        return logits

    # ------- faithfulness helper: score a session with a chosen subset of positions kept
    def forward_masked(self, seqs, mask, keep):
        return self.forward(seqs, mask & keep)


def agreement_penalty(heads_w, mask):
    """Mean per-item disagreement across heads (variance of head weights), masked.

    Our fix MINIMISES a transformed version: we want heads to keep DIVERSE weights but agree on
    the SUPPORT. The regulariser rewards support agreement (Jensen-Shannon of head weight
    distributions is low) while a separate diversity term keeps per-head entropy up. Returned
    here as the raw cross-head variance for logging; training uses js_support below.
    """
    m = mask.unsqueeze(1).float()
    mu = heads_w.mean(1, keepdim=True)                          # [B,1,L] mean over heads
    var = (((heads_w - mu) ** 2) * m).sum() / (m.sum() * heads_w.size(1)).clamp(min=1)
    return var


def js_support(heads_w, mask, eps=1e-9):
    """Jensen-Shannon divergence among head weight distributions (support agreement signal)."""
    m = mask.unsqueeze(1).float()
    p = heads_w * m
    p = p / p.sum(-1, keepdim=True).clamp(min=eps)               # [B,H,L] distributions
    mbar = p.mean(1, keepdim=True)                               # [B,1,L]
    kl = (p * (torch.log(p.clamp(min=eps)) - torch.log(mbar.clamp(min=eps)))).sum(-1)  # [B,H]
    return kl.mean()
