"""Generate paperA/si.tex: S1 dataset statistics, S2 full accuracy+faithfulness+identifiability tables."""
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RAW = os.path.join(HERE, "..", "data", "raw")
OUT = os.path.join(HERE, "..", "results", "a3")
TEX = os.path.join(HERE, "..", "paperA", "si.tex")
DS = ["diginetica", "Tmall"]
TAGS = ["single_softmax", "single_sparsemax", "single_entmax15", "hspa_sparsemax_H8",
        "perhead_sparsemax_H8", "perhead_entmax15_H8", "ourfix_entmax15_H8"]
NICE = {"single_softmax": "softmax (H1, dense)", "single_sparsemax": "sparsemax (H1)",
        "single_entmax15": "entmax1.5 (H1)", "hspa_sparsemax_H8": "HSPA sparsemax (H8)",
        "perhead_sparsemax_H8": "per-head sparsemax (H8)", "perhead_entmax15_H8": "per-head entmax (H8)",
        "ourfix_entmax15_H8": "per-head entmax + agree (ours)"}
N_NODE = {"diginetica": 43098, "Tmall": 40728, "Nowplaying": 60417}


def g(x, nd=3):
    try:
        return f"{x:.{nd}f}"
    except Exception:
        return "--"


def dataset_stats():
    rows = []
    for name in DS:
        try:
            a = pickle.load(open(os.path.join(RAW, name, "all_train_seq.txt"), "rb"))
            te = pickle.load(open(os.path.join(RAW, name, "test.txt"), "rb"))
            L = [len(s) for s in a]
            rows.append((name, N_NODE[name], len(a), len(te[0]), np.mean(L)))
        except Exception:
            rows.append((name, N_NODE[name], "--", "--", "--"))
    return rows


def main():
    summ = json.load(open(os.path.join(OUT, "summary.json")))
    L = [r"\documentclass[11pt]{article}", r"\input{scirep_style.tex}", r"\begin{document}",
         r"\section*{Supplementary material}",
         r"\subsection*{S1. Dataset statistics}",
         r"\begin{table}[h]\centering\small",
         r"\caption{Benchmark statistics after standard SR-GNN preprocessing.}",
         r"\begin{tabular}{lcccc}", r"\toprule",
         r"Dataset & items & train sessions & test pairs & avg.\ length \\", r"\midrule"]
    for name, it, ntr, nte, ml in dataset_stats():
        L.append(f"{name} & {it} & {ntr} & {nte} & {g(ml,2) if ml!='--' else '--'} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    for name in DS:
        ds = summ["datasets"].get(name, {})
        if not any(ds.get(t) for t in TAGS):
            continue
        L += [fr"\subsection*{{S2. Full results: {name}}}",
              r"\begin{table}[h]\centering\small",
              fr"\caption{{Accuracy, faithfulness (attn/ig/random) and identifiability on {name}. "
              r"del = deletion AUC (lower better), comp = comprehensiveness (higher better), "
              r"flip = top-1 flip rate on removing the top item (vs random), uz = unfaithful-zero rate.}",
              r"\begin{tabular}{lcccccccc}", r"\toprule",
              r"config & R@20 & MRR@20 & del$_{\text{attn}}$ & del$_{\text{ig}}$ & del$_{\text{rnd}}$ "
              r"& flip & flip$_{\text{rnd}}$ & uz \\", r"\midrule"]
        for t in TAGS:
            if t not in ds:
                continue
            acc = ds[t].get("acc", {}); fa = ds[t].get("faith", {}); idn = ds[t].get("ident", {})
            L.append(" & ".join([
                NICE[t],
                g(acc.get("recall@20")), g(acc.get("mrr@20")),
                g(fa.get("attn", {}).get("del_auc")), g(fa.get("ig", {}).get("del_auc")),
                g(fa.get("random", {}).get("del_auc")),
                g(fa.get("attn", {}).get("flip")), g(fa.get("random", {}).get("flip_rand")),
                g(idn.get("unfaithful_zero_rate")) if idn else "--",
            ]) + r" \\")
        L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    L.append(r"\end{document}")
    open(TEX, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("wrote", TEX)


if __name__ == "__main__":
    main()
