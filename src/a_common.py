"""Paper A common layer: datasets, session pools and a GPU engine for the session-kNN family.

Datasets are the GCE-GNN preprocessed pickles (Diginetica, Tmall, Nowplaying):
  all_train_seq.txt  -> full training sessions (the neighbour pool / training data)
  test.txt           -> (prefixes, next-item targets), SR-GNN style
Item ids are 1..n_items; 0 is padding.

The neighbour pool is the only thing an injection attacker changes, so every
recommender here takes an explicit `Pool` and can be re-evaluated on a poisoned pool
without retraining (threat model T1) or retrained on it (T2, neural models).
"""
from __future__ import annotations

import json
import os
import pickle
from dataclasses import dataclass

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW = os.path.join(ROOT, "data", "raw")
RES = os.path.join(ROOT, "results")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATASETS = ["diginetica", "Tmall", "Nowplaying"]
LMAX = 30  # pool sessions are truncated to their last LMAX items (Tmall/Nowplaying max 40/30; Diginetica 70)


def load_raw(name):
    a = pickle.load(open(os.path.join(RAW, name, "all_train_seq.txt"), "rb"))
    te = pickle.load(open(os.path.join(RAW, name, "test.txt"), "rb"))
    n_items = max(max(s) for s in a)
    n_items = max(n_items, max(max(s) for s in te[0]), max(te[1]))
    return a, te, n_items


@dataclass
class Pool:
    seqs: list            # list of lists of item ids (chronological order assumed)
    n_items: int
    pad: torch.Tensor = None      # [n, LMAX] item ids, right-aligned to the end (0 pad on the left)
    upad: torch.Tensor = None     # same, with earlier duplicates zeroed (set semantics)
    lens: torch.Tensor = None     # [n]
    X: torch.Tensor = None        # sparse CSR [n, n_items+1] binary item-set matrix
    nset: torch.Tensor = None     # [n] item-set sizes
    is_fake: torch.Tensor = None  # [n] bool

    @staticmethod
    def build(seqs, n_items, n_fake_tail=0):
        p = Pool(list(seqs), n_items)
        n = len(seqs)
        pad = np.zeros((n, LMAX), dtype=np.int64)
        upad = np.zeros((n, LMAX), dtype=np.int64)
        lens = np.zeros(n, dtype=np.int64)
        rows, cols = [], []
        for r, s in enumerate(seqs):
            s = s[-LMAX:]
            pad[r, LMAX - len(s):] = s
            seen = set()
            for j in range(len(s) - 1, -1, -1):   # keep the last occurrence of repeated items
                if s[j] not in seen:
                    seen.add(s[j]); upad[r, LMAX - len(s) + j] = s[j]
            lens[r] = len(s)
            u = np.unique(s)
            rows.append(np.full(len(u), r))
            cols.append(u)
        rows = np.concatenate(rows); cols = np.concatenate(cols)
        idx = torch.tensor(np.vstack([rows, cols]))
        X = torch.sparse_coo_tensor(idx, torch.ones(len(rows)), (n, n_items + 1)).coalesce()
        p.X = X.to_sparse_csr().to(DEV)
        p.pad = torch.tensor(pad, device=DEV)
        p.upad = torch.tensor(upad, device=DEV)
        p.lens = torch.tensor(lens, device=DEV)
        p.nset = torch.tensor(np.bincount(rows, minlength=n), dtype=torch.float32, device=DEV)
        fake = np.zeros(n, dtype=bool)
        if n_fake_tail:
            fake[n - n_fake_tail:] = True
        p.is_fake = torch.tensor(fake, device=DEV)
        return p

    def with_fakes(self, fakes):
        return Pool.build(self.seqs + [list(f) for f in fakes], self.n_items, n_fake_tail=len(fakes))


def query_tensors(prefixes, n_items, qmax=LMAX):
    """Right-aligned padded query sequences + dense binary item-set matrix."""
    B = len(prefixes)
    pad = np.zeros((B, qmax), dtype=np.int64)
    for r, s in enumerate(prefixes):
        s = s[-qmax:]
        pad[r, qmax - len(s):] = s
    return torch.tensor(pad, device=DEV)


def qset_dense(qpad, n_items):
    B = qpad.shape[0]
    Q = torch.zeros(B, n_items + 1, device=DEV)
    Q.scatter_(1, qpad, 1.0)
    Q[:, 0] = 0
    return Q


def eval_split(name, n_test=10000, seed=7):
    """Fixed random subset of test (prefix, target) pairs used throughout Paper A."""
    a, te, n_items = load_raw(name)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(te[0]), size=min(n_test, len(te[0])), replace=False)
    idx.sort()
    pre = [te[0][i] for i in idx]
    tgt = np.array([te[1][i] for i in idx])
    return a, pre, tgt, n_items


def item_popularity(seqs, n_items):
    c = np.zeros(n_items + 1, dtype=np.int64)
    for s in seqs:
        for i in set(s):
            c[i] += 1
    return c


def pick_targets(seqs, n_items, n_targets=10, seed=11, lo=10, hi=50):
    """Unpopular-but-alive target items (pool popularity in [lo, hi])."""
    pop = item_popularity(seqs, n_items)
    cand = np.where((pop >= lo) & (pop <= hi))[0]
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(cand, size=n_targets, replace=False).tolist())


def save_json(obj, *path):
    p = os.path.join(RES, *path)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        json.dump(obj, f, indent=1, default=float)


def load_json(*path):
    return json.load(open(os.path.join(RES, *path)))


# ----------------------------------------------------------------------------- kNN family
class KNNRec:
    """Session-kNN family on GPU.

    kind = 'sknn'  : cosine on binary item sets, score = sum_n sim(s,n) 1[i in n]       (Jannach & Ludewig 2017)
    kind = 'vsknn' : linearly position-decayed query vector, IDF-weighted scores        (Ludewig & Jannach 2018)
    kind = 'stan'  : STAN without the time factor (pickles carry no timestamps)         (Garg et al. 2019)
    Neighbour selection: among pool sessions sharing >= 1 item with the query, keep the `sample`
    most recent (highest index) and then the top-k by similarity.  Fake sessions are appended at
    the end of the pool, i.e. they are the most recent, which is what a live injector achieves.
    """

    def __init__(self, kind="sknn", k=100, sample=1000, lam1=None, lam3=None):
        self.kind, self.k, self.sample = kind, k, sample
        self.lam1, self.lam3 = lam1, lam3

    # ---------------- neighbour retrieval
    def query_weights(self, qpad):
        L = (qpad > 0).sum(1, keepdim=True).float()
        pos = torch.arange(qpad.shape[1], device=DEV).float().unsqueeze(0) - (qpad.shape[1] - L)  # 0..L-1 for real items
        if self.kind == "vsknn":
            w = 1.0 - 0.1 * (L - 1 - pos)
            w = w.clamp(min=0.1)
        elif self.kind == "stan":
            lam1 = self.lam1 if self.lam1 else L
            w = torch.exp((pos - (L - 1)) / lam1)
        else:
            w = torch.ones_like(pos)
        return w * (qpad > 0)

    def neighbours(self, pool: Pool, qpad, exclude=None):
        """Return (idx [B,k], sim [B,k]) of the k nearest pool sessions."""
        B = qpad.shape[0]
        n_items = pool.n_items
        w = self.query_weights(qpad)
        Qw = torch.zeros(B, n_items + 1, device=DEV)
        Qw.scatter_reduce_(1, qpad, w, reduce="amax")
        Qw[:, 0] = 0
        Qb = (Qw > 0).float()
        dot = torch.sparse.mm(pool.X, Qw.t()).t()          # [B, n_pool] weighted overlap
        ov = torch.sparse.mm(pool.X, Qb.t()).t()           # [B, n_pool] raw overlap count
        if exclude is not None:
            ov[torch.arange(B, device=DEV), exclude] = 0
        qn = Qb.sum(1, keepdim=True)
        sim = dot / torch.sqrt(qn * pool.nset.unsqueeze(0)).clamp(min=1e-9)
        has = ov > 0
        if self.sample and self.sample < pool.X.shape[0]:
            rec = torch.where(has, torch.arange(1, pool.X.shape[0] + 1, device=DEV).float().unsqueeze(0), torch.zeros(1, device=DEV))
            top_rec = rec.topk(self.sample, dim=1).indices
            sim_c = sim.gather(1, top_rec) * (rec.gather(1, top_rec) > 0)
            s_top = sim_c.topk(min(self.k, self.sample), dim=1)
            idx = top_rec.gather(1, s_top.indices)
            return idx, s_top.values
        sim = sim * has
        s_top = sim.topk(self.k, dim=1)
        return s_top.indices, s_top.values

    # ---------------- scoring given neighbours
    def score_from(self, pool: Pool, qpad, idx, sim, idf=None):
        B, k = idx.shape
        n_items = pool.n_items
        nb = pool.upad[idx]                                  # [B, k, LMAX]
        valid = (nb > 0).float()
        if self.kind == "stan":
            lam3 = self.lam3 if self.lam3 else 1.0 * pool.lens.float().mean()
            # most recent query item shared with each neighbour -> its (last) position in the neighbour
            Lq = qpad.shape[1]
            m = (nb.unsqueeze(3) == qpad.unsqueeze(1).unsqueeze(2)) & (qpad.unsqueeze(1).unsqueeze(2) > 0)  # [B,k,L,Lq]
            qpos = torch.arange(Lq, device=DEV).view(1, 1, 1, Lq).expand_as(m)
            last_q = torch.where(m, qpos, torch.full_like(qpos, -1)).amax(dim=(2, 3))  # [B,k]
            sel = m & (qpos == last_q.unsqueeze(2).unsqueeze(3))
            npos = torch.arange(LMAX, device=DEV).view(1, 1, LMAX)
            anchor = torch.where(sel.any(3), npos.expand(B, k, LMAX), torch.full((B, k, LMAX), -1, device=DEV)).amax(2)  # [B,k]
            dist = (npos - anchor.unsqueeze(2)).abs().float()
            w3 = torch.exp(-dist / lam3) * valid
            contrib = sim.unsqueeze(2) * w3
        else:
            contrib = sim.unsqueeze(2) * valid
        S = torch.zeros(B, n_items + 1, device=DEV)
        S.scatter_add_(1, nb.view(B, -1), contrib.view(B, -1))
        if self.kind == "vsknn" and idf is not None:
            S = S * idf.unsqueeze(0)
        S[:, 0] = -1e9
        return S

    def scores(self, pool: Pool, qpad, idf=None):
        idx, sim = self.neighbours(pool, qpad)
        return self.score_from(pool, qpad, idx, sim, idf), idx, sim


def idf_vector(pool: Pool):
    df = torch.zeros(pool.n_items + 1, device=DEV)
    ones = torch.ones_like(pool.X.values())
    df.scatter_add_(0, pool.X.col_indices(), ones)
    n = pool.X.shape[0]
    return torch.log(n / df.clamp(min=1))


def topk_items(S, K):
    return S.topk(K, dim=1).indices


def hit_mrr(topk, tgt):
    t = torch.as_tensor(tgt, device=topk.device).view(-1, 1)
    eq = topk == t
    hit = eq.any(1).float()
    rank = torch.where(eq.any(1), eq.float().argmax(1) + 1, torch.zeros_like(hit, dtype=torch.long))
    mrr = torch.where(rank > 0, 1.0 / rank.clamp(min=1).float(), torch.zeros_like(hit))
    return hit, mrr


def batched(n, bs):
    for a in range(0, n, bs):
        yield a, min(n, a + bs)
