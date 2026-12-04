"""Idea 3 data: SR-GNN-style (prefix -> next item) training/eval batches on GPU.

Uses the GCE-GNN preprocessed pickles. train.txt / test.txt are already expanded into
(prefix, target) pairs. We left-pad prefixes to a fixed length and keep a reversed-position
index so position 0 is the most recent item (NARM/STAMP convention).
"""
from __future__ import annotations

import os
import pickle

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW = os.path.join(ROOT, "data", "raw")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

N_NODE = {"diginetica": 43098, "Tmall": 40728, "Nowplaying": 60417}


def _load(name, which):
    return pickle.load(open(os.path.join(RAW, name, which + ".txt"), "rb"))


def n_items(name):
    return N_NODE[name]


class Batches:
    def __init__(self, name, which, maxlen=19, bs=256, shuffle=False, cap=None, seed=0):
        x, y = _load(name, which)
        if cap and len(x) > cap:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(x), cap, replace=False)
            x = [x[i] for i in idx]; y = [y[i] for i in idx]
        self.maxlen = maxlen
        self.y = np.asarray(y, dtype=np.int64)
        n = len(x)
        seqs = np.zeros((n, maxlen), dtype=np.int64)   # right-padded (pad on the right)
        lens = np.zeros(n, dtype=np.int64)
        for i, s in enumerate(x):
            s = s[-maxlen:]
            seqs[i, :len(s)] = s
            lens[i] = len(s)
        self.seqs = seqs
        self.lens = lens
        self.bs = bs
        self.shuffle = shuffle
        self.n = n

    def __len__(self):
        return int(np.ceil(self.n / self.bs))

    def __iter__(self):
        order = np.random.permutation(self.n) if self.shuffle else np.arange(self.n)
        for a in range(0, self.n, self.bs):
            idx = order[a:a + self.bs]
            s = torch.tensor(self.seqs[idx], device=DEV)
            y = torch.tensor(self.y[idx], device=DEV)
            mask = (s > 0)
            yield s, mask, y
