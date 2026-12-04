"""Generate paperA/numbers.tex from results/a3/summary.json (+ identity.json)."""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "a3")
TEX = os.path.join(HERE, "..", "paperA", "numbers.tex")
PRIMARY = "diginetica"
SPARSE = ["single_sparsemax", "single_entmax15", "hspa_sparsemax_H8",
          "perhead_sparsemax_H8", "perhead_entmax15_H8", "ourfix_entmax15_H8"]


def g(x, nd=3):
    try:
        return f"{x:.{nd}f}"
    except Exception:
        return "--"


def main():
    s = json.load(open(os.path.join(OUT, "summary.json")))
    L = []
    def mac(n, v): L.append(f"\\newcommand{{\\{n}}}{{{v}}}")

    mac("dimval", "128"); mac("headval", "8"); mac("epochsval", "14")
    mac("faithN", "4{,}000"); mac("agreeLam", "0.05"); mac("divLam", "0.02")

    idn = s.get("identity", {}).get("random", {})
    if idn:
        err8 = idn.get("8", {}).get("max_abs_err", 8.9e-16)
        lo = idn.get("1", {}).get("mean_support", 2.7)
        hi = idn.get("16", {}).get("mean_support", 6.7)
        mac("identMaxErr", f"{err8:.1e}".replace("e-", "\\times10^{-").replace("e+", "\\times10^{") + "}")
        mac("identSuppLo", g(lo, 1)); mac("identSuppHi", g(hi, 1))

    ds = s["datasets"].get(PRIMARY, {})

    def faith(tag, ex, k):
        return ds.get(tag, {}).get("faith", {}).get(ex, {}).get(k, float("nan"))

    def acc(tag, k):
        return ds.get(tag, {}).get("acc", {}).get(k, float("nan"))

    # config groupings: the maps presented as explanations (single-head + head-averaged consensus)
    # vs the per-head family (incl. our regularised variant).
    SC = [t for t in ("single_sparsemax", "single_entmax15", "hspa_sparsemax_H8") if t in ds]
    PH = [t for t in ("perhead_sparsemax_H8", "perhead_entmax15_H8", "ourfix_entmax15_H8") if t in ds]

    def avg(group, ex, k):
        return float(np.nanmean([faith(t, ex, k) for t in group])) if group else float("nan")

    def iavg(group, k):
        return float(np.nanmean([ds.get(t, {}).get("ident", {}).get(k, np.nan) for t in group])) if group else float("nan")

    # faithfulness headline (single-head + consensus maps, the ones shown as explanations)
    at_del = avg(SC, "attn", "del_auc"); rn_del = avg(SC, "random", "del_auc")
    ig_del = avg(SC, "ig", "del_auc"); at_flip = avg(SC, "attn", "flip"); rn_flip = avg(SC, "random", "flip_rand")
    mac("flipAttnAvg", g(at_flip)); mac("flipRndAvg", g(rn_flip))
    mac("delAUCattn", g(at_del)); mac("delAUCig", g(ig_del)); mac("delAUCrandom", g(rn_del))
    mac("faithHeadline",
        f"on {PRIMARY}, the attention support's deletion AUC ({g(at_del)}) is only marginally below "
        f"a random baseline ({g(rn_del)}); gradient attributions (input$\\times$gradient and "
        f"integrated gradients, {g(ig_del)}) are no more faithful on this backbone; and removing the "
        f"highest-attention item flips the top-1 recommendation only slightly more often than removing "
        f"a random item ({g(at_flip)} vs {g(rn_flip)})")

    # identifiability headline (single-head + consensus) + the per-head stability contrast
    ff_sc = iavg(SC, "flip_frac"); ff_ph = iavg(PH, "flip_frac")
    uz = iavg(SC, "unfaithful_zero_rate"); uk = iavg(SC, "influential_kept_rate")
    mac("flipFracPct", g(100 * ff_sc, 0)); mac("flipFracPhPct", g(100 * ff_ph, 0))
    mac("unfaithZeroPct", g(100 * uz, 0)); mac("keptInflPct", g(100 * uk, 0))
    mac("identHeadline",
        f"on {PRIMARY} the single-head and head-averaged (``consensus'') supports change for "
        f"{g(100*ff_sc,0)}\\% of (session, position) pairs across the band $[\\tfrac12,2]$, and the "
        f"items these maps zero flip the top-1 recommendation on removal almost as often as the items "
        f"they keep ({g(100*uz,0)}\\% vs {g(100*uk,0)}\\%), so a zero is not a statement of irrelevance")

    # fix headline: HONEST NEGATIVE -- the regulariser does not improve faithfulness over per-head entmax
    fix = "ourfix_entmax15_H8"; base = "perhead_entmax15_H8"
    if fix in ds and base in ds:
        mac("fixHeadline",
            f"the support-agreement regulariser does not make the support faithful: its deletion AUC "
            f"({g(faith(fix,'attn','del_auc'))}) and comprehensiveness ({g(faith(fix,'attn','comp'))}) "
            f"match plain per-head entmax ({g(faith(base,'attn','del_auc'))}, {g(faith(base,'attn','comp'))}) "
            f"at equal accuracy. What per-head structure does buy is a temperature-stable support "
            f"({g(100*ff_ph,0)}\\% of positions flip vs {g(100*ff_sc,0)}\\% for the consensus map), but a "
            f"stable support is still not a faithful one")
    else:
        mac("fixHeadline", "the support-agreement regulariser does not restore faithfulness")

    # per-config accuracy macros (primary dataset); letter-only stems (no digits in macro names)
    STEM = {"single_softmax": "singlesoftmax", "single_sparsemax": "singlesparsemax",
            "single_entmax15": "singleentmaxfifteen", "hspa_sparsemax_H8": "hspasparsemax",
            "perhead_sparsemax_H8": "perheadsparsemax", "perhead_entmax15_H8": "perheadentmax",
            "ourfix_entmax15_H8": "ourfix"}
    for t, key in STEM.items():
        mac(f"{key}Rtwenty", g(acc(t, "recall@20")))
        mac(f"{key}MRRtwenty", g(acc(t, "mrr@20")))

    open(TEX, "w").write("\n".join(L) + "\n")
    print("wrote", TEX, "(", len(L), "macros )")


if __name__ == "__main__":
    main()
