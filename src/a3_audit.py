"""Idea 3 post-grid audit: identity check + faithfulness + identifiability for every banked config,
then collect + figures. Resumable (skips configs whose outputs exist). Run AFTER the training grid
finishes (GPU audits must not share the card with training).
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pylib"))
sys.path.insert(0, HERE)

from a3_train import OUT  # noqa
import a3_identity, a3_faith, a3_ident, a3_collect  # noqa

DATASETS = ["diginetica", "Tmall"]
SPARSE = {"single_sparsemax", "single_entmax15", "hspa_sparsemax_H8",
          "perhead_sparsemax_H8", "perhead_entmax15_H8", "ourfix_entmax15_H8"}


def banked(name):
    f = os.path.join(OUT, name, "metrics.jsonl")
    if not os.path.exists(f):
        return []
    tags = []
    for line in open(f):
        try:
            tags.append(json.loads(line)["tag"])
        except Exception:
            pass
    return sorted(set(tags))


def main():
    # Proposition 1 numeric certificate (random tensors + any trained hspa checkpoint)
    res = {"random": a3_identity.check_identity()}
    for name in DATASETS:
        res[name] = a3_identity.check_on_checkpoint(name, "hspa_sparsemax_H8")
    os.makedirs(os.path.join(OUT), exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "identity.json"), "w"), indent=1)
    print("[audit] identity done")

    for name in DATASETS:
        for tag in banked(name):
            fp = os.path.join(OUT, name, f"faith_{tag}.json")
            if not os.path.exists(fp):
                print(f"[audit] faith {name}/{tag}")
                r = a3_faith.run_faithfulness(name, tag, n=4000)
                json.dump(r, open(fp, "w"), indent=1)
            if tag in SPARSE:
                ip = os.path.join(OUT, name, f"ident_{tag}.json")
                if not os.path.exists(ip):
                    print(f"[audit] ident {name}/{tag}")
                    r = a3_ident.run_ident(name, tag, n=4000)
                    json.dump(r, open(ip, "w"), indent=1)
    a3_collect.collect()
    print("[audit] collected -> results/a3/summary.md")
    try:
        import a3_figs
        a3_figs.main()
    except Exception as e:
        print("[audit] figures failed:", e)
    open(os.path.join(OUT, "audit_done.flag"), "w").write("done\n")
    print("[audit] ALL DONE")


if __name__ == "__main__":
    main()
