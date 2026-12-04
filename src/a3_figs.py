"""Idea 3 figures (saved to figs/ and paperA/). Reads results/a3/summary.json + identity.json.

Figures:
  a3_fig_identity : (a) max abs error of the head-averaged = single-head identity vs H (log scale);
                    (b) mean sparsemax support size vs H -> H is a temperature knob.
  a3_fig_faith    : grouped bars of attn vs ig vs grad vs random on del_auc(lower=better),
                    comp(higher=better), flip-gap(attn flip - random flip) for the sparse configs.
  a3_fig_curves   : deletion and insertion curves (attn/ig/random) for one representative config.
  a3_fig_ident    : support size vs temperature tau, and unfaithful-zero vs influential-kept bars.
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "results", "a3")
FIGS = os.path.join(ROOT, "figs")
PAPER = os.path.join(ROOT, "paperA")
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150})

NICE = {"single_softmax": "softmax (H1)", "single_sparsemax": "sparsemax (H1)",
        "single_entmax15": "entmax1.5 (H1)", "hspa_sparsemax_H8": "HSPA sparsemax (H8)",
        "perhead_sparsemax_H8": "per-head sparsemax (H8)", "perhead_entmax15_H8": "per-head entmax (H8)",
        "ourfix_entmax15_H8": "per-head entmax + agree (ours)"}


def save(fig, name):
    for d in (FIGS, PAPER):
        os.makedirs(d, exist_ok=True)
        fig.savefig(os.path.join(d, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_identity(summ):
    idn = summ.get("identity", {}).get("random")
    if not idn:
        return
    Hs = sorted(int(h) for h in idn)
    err = [idn[str(h)]["max_abs_err"] for h in Hs]
    sup = [idn[str(h)]["mean_support"] for h in Hs]
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.6))
    ax[0].semilogy(Hs, err, "o-", color="#c0392b")
    ax[0].set_xlabel("heads $H$"); ax[0].set_ylabel("max abs error"); ax[0].set_title("(a) head-avg $=$ single head")
    ax[0].axhline(1e-12, ls=":", color="gray")
    ax[1].plot(Hs, sup, "s-", color="#2471a3")
    ax[1].set_xlabel("heads $H$"); ax[1].set_ylabel("mean sparsemax support"); ax[1].set_title("(b) $H$ is a temperature knob")
    save(fig, "a3_fig_identity")


def fig_faith(summ, dataset):
    rows = summ["datasets"].get(dataset, {})
    tags = [t for t in NICE if t in rows and "faith" in rows[t]]
    if not tags:
        return
    expl = ["attn", "ig", "grad", "random"]
    col = {"attn": "#c0392b", "ig": "#27ae60", "grad": "#8e44ad", "random": "#95a5a6"}
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    x = np.arange(len(tags)); w = 0.2
    for i, ex in enumerate(expl):
        d = [rows[t]["faith"].get(ex, {}).get("del_auc", np.nan) for t in tags]
        ax[0].bar(x + (i - 1.5) * w, d, w, label=ex, color=col[ex])
    ax[0].set_xticks(x); ax[0].set_xticklabels([NICE[t] for t in tags], rotation=35, ha="right")
    ax[0].set_ylabel("deletion AUC (lower = more faithful)"); ax[0].set_title("(a) deletion faithfulness")
    ax[0].legend(fontsize=7)
    for i, ex in enumerate(expl):
        d = [rows[t]["faith"].get(ex, {}).get("comp", np.nan) for t in tags]
        ax[1].bar(x + (i - 1.5) * w, d, w, label=ex, color=col[ex])
    ax[1].set_xticks(x); ax[1].set_xticklabels([NICE[t] for t in tags], rotation=35, ha="right")
    ax[1].set_ylabel("comprehensiveness (higher = better)"); ax[1].set_title("(b) comprehensiveness")
    save(fig, f"a3_fig_faith_{dataset}")


def fig_curves(summ, dataset, tag="single_entmax15"):
    rows = summ["datasets"].get(dataset, {})
    if tag not in rows or "faith_curves" not in rows[tag]:
        tag = next((t for t in rows if "faith_curves" in rows[t]), None)
        if tag is None:
            return
    fc = rows[tag]["faith_curves"]
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7))
    col = {"attn": "#c0392b", "ig": "#27ae60", "random": "#95a5a6"}
    xs = np.linspace(0, 1, len(next(iter(fc.values()))["del"]))
    for ex in ("attn", "ig", "random"):
        if ex in fc:
            ax[0].plot(xs, fc[ex]["del"], "o-", ms=3, label=ex, color=col[ex])
            ax[1].plot(xs, fc[ex]["ins"], "o-", ms=3, label=ex, color=col[ex])
    ax[0].set_xlabel("fraction removed"); ax[0].set_ylabel("rel. pred prob"); ax[0].set_title("(a) deletion")
    ax[1].set_xlabel("fraction inserted"); ax[1].set_ylabel("rel. pred prob"); ax[1].set_title("(b) insertion")
    ax[0].legend(fontsize=7)
    save(fig, f"a3_fig_curves_{dataset}")


def fig_ident(summ, dataset):
    rows = summ["datasets"].get(dataset, {})
    tags = [t for t in NICE if t in rows and "ident" in rows[t]]
    if not tags:
        return
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for t in tags:
        sup = rows[t]["ident"].get("support", {})
        if sup:
            taus = sorted(float(k) for k in sup)
            ax[0].plot(taus, [sup[str(k) if str(k) in sup else k] for k in taus], "o-", ms=3, label=NICE[t])
    ax[0].set_xlabel(r"temperature $\tau$"); ax[0].set_ylabel("mean support size")
    ax[0].set_title("(a) support vs temperature"); ax[0].legend(fontsize=6)
    x = np.arange(len(tags)); w = 0.35
    uz = [rows[t]["ident"].get("unfaithful_zero_rate", np.nan) for t in tags]
    uk = [rows[t]["ident"].get("influential_kept_rate", np.nan) for t in tags]
    ax[1].bar(x - w / 2, uz, w, label="zeroed-but-influential", color="#c0392b")
    ax[1].bar(x + w / 2, uk, w, label="kept-and-influential", color="#2471a3")
    ax[1].set_xticks(x); ax[1].set_xticklabels([NICE[t] for t in tags], rotation=35, ha="right")
    ax[1].set_ylabel("flip rate on removal"); ax[1].set_title("(b) are the zeros irrelevant?")
    ax[1].legend(fontsize=7)
    save(fig, f"a3_fig_ident_{dataset}")


def main():
    summ = json.load(open(os.path.join(OUT, "summary.json")))
    fig_identity(summ)
    for ds in summ["datasets"]:
        fig_faith(summ, ds); fig_curves(summ, ds); fig_ident(summ, ds)
    print("figures written to", FIGS)


if __name__ == "__main__":
    main()
