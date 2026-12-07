# RCA IT-024 (CALIBRATION_UNCERTAINTY): median point readout of the neural mixture (F2w16m)

**Run:** IT-024-proxy-3d449bd-1207-080801: F2w16m, 5 folds, seed 0, inner0-3, gpua100, 20/20 fits, 0.652 GPU-h.
- Tests COMPLETED (tests/unit 179 OK, including tests/unit/test_point_readout.py).
- Causality probe ok (8 fits, max diff 0.00082 s).
- **Paired reference:** IT-023-proxy-93d06bf-1207-073430 (F2w16, the same training with the mean readout). The two
  runs share weights_sha256, and the IT-024 "expected" field equals the IT-023 "mean" field exactly (max diff 0.0,
  fold0 inner0). Only the reported point differs, so passage, NLL and coverage are identical by construction.
- `ledger.py evaluate` returns INVALID only because the architecture names differ; the comparison below is computed
  from both metrics.json files with the same equal-tool rule.

| inner OOF, equal-tool | A1 (IT-002) | F2w16 (IT-023) | F2w16m (IT-024) |
|---|---|---|---|
| MAE (s) | 1004.9 | 950.6 | 909.2 (−41.4 paired; −95.8 vs A1; MDE 105.6) |
| near-end MAE (s) | 1224.4 | 999.4 | 642.2 |
| worst view (s) | 1376.5 | 1216.8 | 1113.5 |
| J | 1245.7 | 1173.3 | 1109.3 |
| skill vs elapsed | 0.055 | 0.106 | 0.145 |
| tools beating elapsed | 6 | 5 | 6 |
| NLL / cov90 / passage | 8.533 / 0.870 / 1409 | 8.477 / 0.892 / 1449 | identical to F2w16 |

**Per tool, F2w16m − F2w16 (s):** T5 −690, T6 −575, T3 −511, T8 −252, T1 −231 (short and medium lives improve); T2 +198,
T9 +307, T7 +332, T10 +469, T4 +538 (long lives worsen). 5/10 better.

**Reading:**
- The median shifts every point forecast down (bias −378 s, against +182.5 s for the paired mean readout, IT-023; +253 s was the A1 value).
- Short-lived tools, which the mean over-predicts most, gain more than long-lived tools lose, so the equal-tool MAE
  falls by 41 s and the near-end MAE by 357 s.
- This is the expected behaviour of the MAE-optimal point under a large per-tool offset, but it is a bias trade-off
  across tools. Its size depends on the mix of short- and long-lived tools, and it is not a uniform improvement.
- The cumulative chain from A1 (tempering + F2 + median readout) is −95.8 s, just inside the MDE.

**Reviewer (reviews/RCA-IT-024-review.md, REQUEST_CHANGES):**
- The per-tool delta sign matches the sign of the IT-023 bias on 10/10 tools. Pooled bias +182 → −378 s
  (prediction "toward 0" falsified).
- Tool bootstrap 95% CI for the paired delta [−312, +226] s; sign-flip p = 0.78; leaving out T3, T5 or T6 flips
  the sign. MSE +6%.
- The generalization ratio mixed readouts (train-tool MAE uses the expected value, prediction-tool MAE the median),
  so the ratio and 17.6 s of the J gain are invalid.
- Near-end MAE improves on 10/10 tools (999 → 642).

**Decision:** inconclusive; commit 3d449bd reverted (the loop rule for inconclusive changes, and the readout mixing
is a defect).
Next, zero-GPU on the saved IT-023 fits: median against the expected value minus a constant offset fitted on the
training tools only. This separates skew from plain bias correction. A seed repeat cannot settle the tool-mix
question, because the paired delta is fixed by the weights.
