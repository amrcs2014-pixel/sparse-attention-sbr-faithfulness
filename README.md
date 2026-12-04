# Evaluating sparse attention as explanations of discovered patterns in session-based recommendation

Reproducibility code for the paper **"Evaluating sparse attention as explanations of discovered
patterns in session-based recommendation: a faithfulness and identifiability study."**

Sparse attention (sparsemax, α-entmax) is widely used in session-based recommendation (SBR) to produce
short, human-readable explanations, and a recent model (ST-AHM) averages attention logits across heads
and calls the result a *cross-head consensus*. This repository contains the complete audit behind the
paper:

1. **A head-averaging identity.** A head-averaged sparse-attention layer is numerically identical to
   single full-width attention at temperature √H, verified on random tensors and on the released ST-AHM
   readout. The head count is only a temperature; the "consensus" carries no agreement information.
2. **Faithfulness.** Across softmax / sparsemax / α-entmax readouts, inducing sparsity does not make
   attention a more faithful explanation (deletion/insertion AUC, comprehensiveness/sufficiency, a
   top-1 decision-flip test), measured against integrated gradients, input×gradient, and a random control.
3. **Identifiability.** A sparse support is largely a temperature artefact: its zeros flip the top-1
   recommendation on removal almost as often as the kept items, so a zero is not a statement of
   irrelevance.
4. **An honest negative.** A per-head entmax readout with a support-agreement regulariser makes the
   support temperature-stable but no more faithful.

## Repository layout

```
src/
  a3_data.py       SR-GNN-style (prefix -> next item) batches
  a3_model.py      configurable attention-readout SBR network + support utilities
  a3_train.py      train/eval one readout configuration
  a3_grid.py       training grid over the 7 readout configurations x datasets (resumable)
  a3_faith.py      faithfulness metrics (deletion/insertion, comprehensiveness, flip)
  a3_ident.py      identifiability-of-support analysis
  a3_identity.py   the head-averaging = single-head numerical identity check
  a3_audit.py      post-grid audit orchestrator (identity + faithfulness + identifiability)
  a3_collect.py    collect results -> results/a3/summary.json (+ summary.md)
  a3_numbers.py    emit the paper's result macros
  a3_figs.py       figures
  a3_si.py         supplementary tables
  a_common.py      shared helpers
```

## Requirements

Python 3.10+, a CUDA GPU is recommended for training. See `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Data

The experiments use the standard **Diginetica** and **Tmall** SBR benchmarks with the usual SR-GNN
preprocessing (session prefixes → next item). Place the preprocessed splits at
`data/raw/<dataset>/train.txt` and `data/raw/<dataset>/test.txt` (pickled `(sessions, targets)`
as in the SR-GNN release), with `<dataset>` in `{diginetica, Tmall}`. The datasets are public and are
not redistributed here.

## Reproduce

```bash
cd src
python a3_grid.py        # 1. train the 7 readout configs per dataset  -> results/a3/<ds>/*.pt
python a3_audit.py       # 2. identity + faithfulness + identifiability -> results/a3/<ds>/*.json
python a3_collect.py     # 3. collect -> results/a3/summary.json, identity.json, summary.md
python a3_numbers.py     # 4. result macros
python a3_figs.py         # 5. figures
python a3_si.py           # 6. supplementary tables
```

All randomness uses fixed seeds; the head-averaging identity holds to machine precision for every head
count tested.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`). The audited model is ST-AHM:
Chen, Wen, He & Huang, *Expert Systems with Applications* 334:134574 (2027),
doi:10.1016/j.eswa.2026.134574.

## License

MIT — see `LICENSE`.
