# RCA IT-019 (M2, T0x): frozen Mantis + zero-initialized cross-axis attention (A1x). Null result

**Run:** IT-019-proxy-908883e-1206-224616: A1x, 5 folds, seed 0, inner0-3, gpua100, 20/20 fits, tests COMPLETED,
0.789 GPU-h, ruche-gpu16 excluded.
- Causality probe ok on 8 fits (max diff 0.0019 s, within the relative tolerance).
- Reference: IT-002-replay-5539e71-1206-104101 (A1, same scope and harness).

| inner OOF, equal-tool | A1 | A1x |
|---|---|---|
| MAE (s) | 1004.9 | 986.3 (−18.6; MDE 105.6) |
| first-passage MAE (s) | 1409.3 | 1413.3 |
| near-end MAE (s) | 1224.4 | 1197.4 |
| coverage90 / NLL | 0.870 / 8.533 | 0.823 / 8.727 (worse) |
| generalization ratio | 1.89 | 1.65 |
| train-tool MAE (s) | 548 | 583 |
| worst view (s) | 1376 | 1348 |
| J | 1245.7 | 1234.8 |
| tools better | – | 4/10 (per-tool deltas from −230 to +174 s) |
| stage_time_corr | 0.665 | 0.628 |

**Decision:** rejected as an improvement. The MAE gain is within the seed noise (sd 37 s), calibration is worse, and
only 4/10 tools improve. M2 closes: T0 (frozen Mantis) stays the temporal default; T1 PatchTST (IT-018) and T0x are
kept as unregistered VLT architectures for the M7/M9 ablations.

**What M2 shows:** none of the three temporal encoders changes the error, which agrees with the zero-GPU decomposition
recorded in notes/rca_error_decomposition.md. About 60% of the error is a per-tool lifetime offset and the forecasts
freeze when the HMM posterior saturates. These are not encoder problems.
