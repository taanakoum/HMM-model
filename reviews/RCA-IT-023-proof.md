# RCA IT-023 (PIPELINE_BUG): F2 batch invariance, plus the decision run of F2w16 (VLT M3 E10)

**Run:** IT-023-proxy-93d06bf-1207-073430: F2w16, 5 folds, seed 0, inner0-3, gpua100, 20/20 fits, 0.681 GPU-h.
- Tests COMPLETED: tests/unit 174 OK, including the strict bitwise test_f2_fusion prefix test that failed in IT-022;
  tests/ 41 OK. The fix works.
- Causality probe ok (8 fits, max diff 0.00082 s).

| inner OOF, equal-tool | A1 (IT-002) | A1w16 (IT-020) | F2w16 indicative (IT-022) | F2w16 (IT-023) |
|---|---|---|---|---|
| MAE (s) | 1004.9 | 989.7 | 932.6 | 950.6 |
| near-end (s) | 1224.4 | 1080.6 | 991.2 | 999.4 |
| worst view (s) | 1376.5 | 1267.1 | 1204.3 | 1216.8 |
| J | 1245.7 | 1217.8 | 1147.9 | 1173.3 |
| tools better than A1w16 / A1 | | | | 8/10 / 5/10 |

**Reading:**
- Chunking changed the F2w16 MAE by 18 s, within the seed noise (sd 37 s).
- F2w16 is the best VLT configuration: −54 s vs A1, −39 s vs A1w16, and better near-end, worst view and J.
- The primary gain is within the MDE (105.6 s).
- M3 gate passed: finite valid predictions on all seven non-empty modality subsets (view_mae present for every subset).

**Decision:** rejected as a change of the registered model (primary within the MDE). The F2 arm and the
batch-invariance fix are kept; F2w16 is the base for the next VLT experiments.
