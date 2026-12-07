# RCA IT-022 (VLT M3 E10/E11): F2 fusion on the tempered HMM. Indicative only (unit test failed)

**Run:** IT-022-proxy-7172c50-1207-065504: F2w16 and F2rw16, 5 folds, seed 0, inner0-3, gpua100, 40/40 fits,
1.333 GPU-h.
- **Tests FAILED:** 1 of 174. The new strict test_f2_fusion.test_event_outputs_do_not_depend_on_batch_size requires
  bitwise prefix equality. Path B's residual LayerNorm and output projection ran on a variable number of events, so
  float rounding depends on batch size, the same class of problem as IT-017.
- The harvest causality probe passed (8 fits, max diff 0.00074 s, within its relative tolerance). No information
  flows backward; the failure is rounding only.
- Reference: IT-020 A1w16 (same scope and harness).

| inner OOF, equal-tool | A1 | A1w16 | F2w16 | F2rw16 |
|---|---|---|---|---|
| MAE (s) | 1004.9 | 989.7 | 932.6 (−57.1 vs A1w16; −72.3 vs A1; MDE 105.6) | 942.0 |
| near-end MAE (s) | 1224 | 1081 | 991 | 990 |
| worst view (s) | 1376 | 1267 | 1204 | 1232 |
| NLL / coverage90 | 8.533 / 0.870 | 8.491 / 0.876 | 8.410 / 0.896 | 8.400 / 0.910 |
| J | 1245.7 | 1217.8 | 1147.9 | 1168.0 |
| views F / FI / FIT / I (s) | 941/985/1005/1046 | 919/989/990/1036 | 872/907/933/968 | 881/912/942/976 |

**Reading:**
- F2 improves every metric over the F1 base, and the multimodal views improve most (FI 989 → 907). This is consistent
  with H-012: time-centric attention gives photos and force a path at every event.
- The reliability bias (F2r) adds nothing beyond F2.
- The primary gain is within the MDE, and the run is not decision-grade.

**Decision:** inconclusive (failed test). Next iteration: fixed-size chunking of every per-event operation after the
attention, plus full-grid fallback and age projections, keeping the strict test; then rerun F2w16.
