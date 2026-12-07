# RCA IT-018 (PIPELINE_BUG + M2 evaluation): batch-invariant encoding; PatchTST T1 vs frozen Mantis. RQ1 null

**Runs:**
- IT-018-proxy-630517e-1206-205254 (partial): 2 of 3 array elements died on the bad GPU node ruche-gpu16. Its tests
  passed, including the new bitwise prefix test, and its probe was ok on 8 fits. It is not used for metrics.
- **IT-018-proxy-f5d807e-1206-210902** (valid, decision run): A1t1 and A1t1nc, 5 folds, seed 0, inner0-3, gpua100,
  40/40 fits, tests COMPLETED, 1.571 GPU-h. The model code is the same as 630517e; only a notes script and the code map
  changed. The user's exclusion of ruche-gpu16 was active.
- **Integrity:** causality probe ok on 8 fits. Max |prefix − full| = 0.0024 s, within the relative 1e-6 tolerance;
  plain A1 shows 0.00015 s. The encoder itself is bitwise prefix-invariant (unit test). The IT-017 failure is fixed.
- **Reference:** IT-002-replay-5539e71-1206-104101 (A1, same scope, GPU model and harness). `ledger.py evaluate`
  compares only matching architecture names, so the comparison is computed from both metrics.json files with the
  same equal-tool rule.

| inner OOF, equal-tool | A1 (frozen Mantis) | A1t1 (PatchTST + cross) | A1t1nc (PatchTST, no cross) |
|---|---|---|---|
| MAE (s) | 1004.9 | 1029.3 (+24.4) | 1047.5 (+42.6) |
| first-passage MAE (s) | 1409.3 | 1429.8 | 1363.8 |
| near-end MAE (s) | 1224.4 | 1250.3 | 1308.5 |
| coverage90 / NLL | 0.870 / 8.533 | 0.880 / 8.542 | 0.903 / 8.444 |
| generalization ratio | 1.89 | 1.36 | 1.43 |
| train-tool / predict-tool MAE (s) | 548 / 930 | 713 / 942 | 737 / 975 |
| worst view MAE (s) | 1376 | 1302 | 1325 |
| objective J | 1245.7 | 1200.3 | 1193.6 |
| tools better than A1 | – | 3/10 | 6/10 |
| HMM stage_time_corr | 0.665 | 0.659 | 0.742 |

**Reading:**
- **RQ1 (PatchTST vs Mantis):** no improvement. A1t1 is 24 s worse than A1, within the MDE, on 3/10 tools; A1t1nc is
  43 s worse. A temporal encoder trained per fit on 5 fit tools does not give the fusion a more useful force
  representation than frozen Mantis plus the 60 descriptors. This matches IT-008, where frozen Mantis embeddings carried
  no linear signal beyond the descriptors.
- The lower generalization ratio is not better generalization. It comes from a worse fit on training tools
  (713 vs 548 s) at a similar error on predicted tools (942 vs 930 s).
- The better worst view and composite J (1200 vs 1246) are secondary metrics, and their differences are of the size
  of the seed noise (sd 37 s). They do not decide.
- **RQ2 (cross-channel attention):** cross vs no cross is −18 s MAE, within noise. The two conflict on first passage
  (+66 s for cross) and on near-end error (−58 s for cross). No supported effect.

**Decision:** rejected as an improvement (hypothesis false). The PatchTST implementation stays available as an
unregistered VLT architecture: it sits in `vlt_architectures`, outside the WP09 plan, scoring and selection. The
M3/M7 ablations (T1/T2 comparisons, §32.1) need it. Status (§41): T1 `implemented`, `tested`, `trained`,
`evaluated`, not `supported`. Mantis (T0) stays the temporal default.
