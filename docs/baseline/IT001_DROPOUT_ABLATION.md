# Extension of the baseline: zero modality dropout (RCA IT-001)

**Question.** What does the training outage curriculum (modality dropout, `wp05.replay.training_view`: natural share
falls to 40% after 5 epochs; permanent modality loss 30%, block 20%, packet 10%) contribute?

**Design.** Config switch `training_outages` (default `true` = registered behaviour; `wp09/train.py:train_view`; test
`tests/unit/test_wp09_training_outages.py`). With `false`, every training view is natural and the sampler draws are
unchanged, so only the outages are removed; evaluation views are unaffected. Arms A1 and A1rw, Nonastreda, 5 folds x 4
inner rotations, seed 0, A100, paired fit by fit with the baseline run `IT-000-full-62330da-1208-074802` (inner
out-of-fold, equal-tool MAE in seconds, 10 tools).

Runs: `IT-001-proxy-f77645c-1208-101624` (A1 all folds, A1rw fold 0; proxy jobs hit the 01:30 limit),
`IT-001-proxy-f66110b-1208-125921` (A1rw folds 1-2), `IT-001-proxy-8d43c09-1208-125945` (A1rw folds 3-4). Two earlier
retries were lost to faulty GPU nodes ruche-gpu16 (CUDA launch failures) and ruche-gpu13 (GPU0 unreachable); both are
excluded (notes/bad_gpu_nodes.md).

| view | A1 with dropout | A1 no dropout | diff | A1rw with dropout | A1rw no dropout | diff |
|---|---|---|---|---|---|---|
| natural | 673 | 728 | +55 (worse on 8/10 tools) | 658 | 655 | -3 (5/10) |
| first passage | 1594 | 1513 | -81 | 1706 | 1580 | -126 (10/10) |
| force only (F) | 804 | 921 | +116 | 875 | 922 | +48 |
| image only (I) | 816 | 817 | +1 | 794 | 817 | +23 |
| text only (T, feed) | 809 | 1061 | +252 | 734 | 751 | +17 |
| force+image (FI) | 798 | 919 | +122 | 765 | 966 | +202 |
| force+text (FT) | 646 | 693 | +46 | 673 | 692 | +19 |
| image+text (IT, feed) | 745 | 1064 | +319 | 722 | 811 | +90 |
| mean outage view | 774 | 865 | +91 | 773 | 826 | +53 |
| worst outage view | 992 | 1064 | +72 | 1038 | 1076 | +38 |

**Conclusion.** Modality dropout is important and stays. Without it robustness to missing modalities collapses (mean
outage-view MAE +91 s for A1, +53 s for A1rw; image+text and text-only views up to +319 s), A1's natural-view accuracy
also falls (+55 s, 8/10 tools), and A1rw's natural view is unchanged. The curriculum acts as a strong regulariser at
no natural-view cost. First passage improves slightly without it but stays ~2x the elapsed-life error (the H-003
timing defect is independent of dropout). Training without dropout is ~2.8x slower (median fit 3444 s vs 1234 s, more
epochs before early stopping). Decision: hypothesis supported; the registered curriculum is kept (switch default true).
