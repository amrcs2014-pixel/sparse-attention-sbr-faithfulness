"""Idea 3: collect the grid's accuracy + faithfulness + identifiability results into one table.

Reads results/a3/<ds>/metrics.jsonl (keeps the best row per tag), results/a3/<ds>/faith_<tag>.json,
results/a3/<ds>/ident_<tag>.json, and results/a3/identity.json, and writes results/a3/summary.json
plus a human-readable results/a3/summary.md. Safe to run at any time; missing pieces are skipped.
"""
from __future__ import annotations

import glob
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "results", "a3")
DATASETS = ["diginetica", "Tmall"]
TAGS = ["single_softmax", "single_sparsemax", "single_entmax15", "hspa_sparsemax_H8",
        "perhead_sparsemax_H8", "perhead_entmax15_H8", "ourfix_entmax15_H8"]


def best_metrics(name):
    f = os.path.join(OUT, name, "metrics.jsonl")
    best = {}
    if not os.path.exists(f):
        return best
    for line in open(f):
        try:
            r = json.loads(line)
        except Exception:
            continue
        t = r["tag"]
        if t not in best or r["recall@20"] > best[t]["recall@20"]:
            best[t] = r
    return best


def load(name, pre, tag):
    p = os.path.join(OUT, name, f"{pre}_{tag}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def collect():
    summary = {"identity": None, "datasets": {}}
    idp = os.path.join(OUT, "identity.json")
    if os.path.exists(idp):
        summary["identity"] = json.load(open(idp))
    for name in DATASETS:
        bm = best_metrics(name)
        rows = {}
        for tag in TAGS:
            row = {}
            if tag in bm:
                m = bm[tag]
                row["acc"] = {k: m[k] for k in ("recall@10", "recall@20", "mrr@10", "mrr@20")}
            fa = load(name, "faith", tag)
            if fa:
                row["faith"] = {ex: {k: fa[ex][k] for k in ("del_auc", "ins_auc", "comp", "suff", "flip", "flip_rand")}
                                for ex in ("attn", "grad", "ig", "random") if ex in fa}
                row["faith_curves"] = {ex: {"del": fa[ex]["del_curve"], "ins": fa[ex]["ins_curve"]}
                                       for ex in ("attn", "grad", "ig", "random") if ex in fa}
            idn = load(name, "ident", tag)
            if idn and "skipped" not in idn:
                row["ident"] = {k: idn[k] for k in ("support", "flip_frac", "unfaithful_zero_rate",
                                                    "influential_kept_rate") if k in idn}
            if row:
                rows[tag] = row
        summary["datasets"][name] = rows
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    _write_md(summary)
    return summary


def _write_md(summary):
    L = ["# Idea 3 results summary", ""]
    if summary["identity"] and "random" in summary["identity"]:
        r = summary["identity"]["random"]
        L.append("## Theorem 1 (head-averaged = single head at temperature sqrt(H))")
        L.append(f"- Random-tensor max abs error at H=8: {r['8']['max_abs_err']:.2e} (float64).")
        L.append(f"- Mean sparsemax support vs heads: " +
                 ", ".join(f"H{h}={r[str(h)]['mean_support']:.2f}" for h in (1, 2, 4, 8, 16) if str(h) in r))
        L.append("")
    for name, rows in summary["datasets"].items():
        L.append(f"## {name}")
        L.append("")
        L.append("| config | R@20 | MRR@20 | attn del_auc | rand del_auc | attn flip | rand flip | comp | suff |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for tag, row in rows.items():
            acc = row.get("acc", {})
            fa = row.get("faith", {})
            a = fa.get("attn", {}); rnd = fa.get("random", {})
            L.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                tag,
                f"{acc.get('recall@20', float('nan')):.4f}" if acc else "-",
                f"{acc.get('mrr@20', float('nan')):.4f}" if acc else "-",
                f"{a.get('del_auc', float('nan')):.3f}" if a else "-",
                f"{rnd.get('del_auc', float('nan')):.3f}" if rnd else "-",
                f"{a.get('flip', float('nan')):.3f}" if a else "-",
                f"{rnd.get('flip_rand', float('nan')):.3f}" if rnd else "-",
                f"{a.get('comp', float('nan')):.3f}" if a else "-",
                f"{a.get('suff', float('nan')):.3f}" if a else "-"))
        L.append("")
        # identifiability
        has_id = any("ident" in r for r in rows.values())
        if has_id:
            L.append("### Identifiability (sparse configs)")
            L.append("| config | flip_frac (tau band) | unfaithful-zero | influential-kept |")
            L.append("|---|---|---|---|")
            for tag, row in rows.items():
                if "ident" in row:
                    d = row["ident"]
                    L.append(f"| {tag} | {d.get('flip_frac', float('nan')):.3f} | "
                             f"{d.get('unfaithful_zero_rate', float('nan')):.3f} | "
                             f"{d.get('influential_kept_rate', float('nan')):.3f} |")
            L.append("")
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    s = collect()
    print(open(os.path.join(OUT, "summary.md"), encoding="utf-8").read())
