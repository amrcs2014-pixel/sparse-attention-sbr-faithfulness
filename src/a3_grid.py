"""Idea 3 training grid — resumable, self-healing friendly.

Trains the 7 readout configurations on each dataset (full training data). A config is skipped
if its checkpoint already exists AND a metrics row for its tag is present, so a scheduled task
can restart freely. Order: diginetica first (fastest signal), then Tmall, then Nowplaying.
"""
from __future__ import annotations

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pylib"))
sys.path.insert(0, HERE)

from a3_train import train_one, OUT  # noqa: E402

DATASETS = ["diginetica", "Tmall"]

# tag -> kwargs
CONFIGS = {
    "single_softmax":      dict(agg="single", heads=1, mapping="softmax"),
    "single_sparsemax":    dict(agg="single", heads=1, mapping="sparsemax"),
    "single_entmax15":     dict(agg="single", heads=1, mapping="entmax15"),
    "hspa_sparsemax_H8":   dict(agg="avg_logit", heads=8, mapping="sparsemax"),
    "perhead_sparsemax_H8": dict(agg="per_head", heads=8, mapping="sparsemax"),
    "perhead_entmax15_H8": dict(agg="per_head", heads=8, mapping="entmax15"),
    "ourfix_entmax15_H8":  dict(agg="per_head_ar", heads=8, mapping="entmax15",
                                lam_ar=0.05, lam_div=0.02),
}
COMMON = dict(dim=128, encoder="gru", epochs=14, lr=1e-3, bs=256, patience=3)
LOG = os.path.join(HERE, "..", "logs", "a3grid.log")


def done_tags(name):
    f = os.path.join(OUT, name, "metrics.jsonl")
    tags = set()
    if os.path.exists(f):
        for line in open(f):
            try:
                tags.add(json.loads(line)["tag"])
            except Exception:
                pass
    return tags


def log(msg):
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def main():
    for name in DATASETS:
        have = done_tags(name)
        for tag, kw in CONFIGS.items():
            ck = os.path.join(OUT, name, tag + ".pt")
            if tag in have and os.path.exists(ck):
                continue
            log(f"START {name}/{tag}")
            try:
                rec = train_one(name, tag, **COMMON, **kw, log=log)
                log(f"DONE  {name}/{tag} R@20 {rec['recall@20']:.4f} MRR@20 {rec['mrr@20']:.4f}")
            except Exception as e:
                log(f"FAIL  {name}/{tag}: {e!r}")
                raise
    log("ALL DONE")


if __name__ == "__main__":
    main()
