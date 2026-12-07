# RCA IT-004 (HYPERPARAMETERS, H-013): Huber point-loss weight 0.1 -> 1.0. REJECTED

Proxy IT-004-proxy-7f0bef6-1206-124536 vs reference IT-002-replay-5539e71-1206-104101 (A1, 5 folds, seed 0, gpua100,
same scope). Tests COMPLETED (tests/unit including tests/unit/test_point_weight.py; tests/). `ledger.py evaluate`:
INCONCLUSIVE.

| metric (inner OOF, equal-tool) | reference | candidate |
|---|---|---|
| neural mae_s (primary) | 1004.9 | 1003.4 |
| neural bias | +253 | +204 |
| median-readout bias | -379 | -574 |
| mean/exp(mu) | 1.47 | 1.54 |
| passage_mae_s | 1409 | 1404 |
| near_end_mae_s | 1224 | 1173 |
| nll | 8.533 | 8.511 |
| coverage90 | 0.870 | 0.899 |
| generalization_ratio | 1.888 | 2.103 |
| worst_view_mae_s | 1376 | 1338 |
| objective_J | 1245.7 | 1233.3 |

## Reading
- My stated FALSE branch held: the bias stays above +200 s and the MAE stays at about 1005. A 10x point weight moved
  the mean only 49 s toward the target, and the lognormals got wider (mean/exp(mu) rose).
- The bias is not a loss-balance artefact.
- The generalization ratio rose 0.21, so the stronger point loss mostly fits the training tools.
- The guardrail-type metrics (coverage, worst view, near end) improved slightly, but all within noise, and they do
  not justify a protocol change.

## Decision
Rejected. The pipeline files of 7f0bef6 are reverted.
