# RCA IT-003 (TRAINING_SETUP, H-011): lifetime likelihood in the HMM objective. REJECTED

Proxy IT-003-proxy-a6b56e5-1206-120934 vs reference IT-002-replay-5539e71-1206-104101 (A1, 5 folds, seed 0, gpua100,
same scope). Smoke IT-003-smoke-a6b56e5-1206-115638: tests green (tests/unit 117 OK, 4 CUDA skips; tests/ 41 OK).

| metric (inner OOF, equal-tool) | reference | candidate | delta |
|---|---|---|---|
| neural mae_s (primary) | 1004.9 | 1050.9 | +46.0 (worse; MDE 105.6) |
| passage_mae_s | 1409.3 | 1171.4 | -237.9 |
| near_end_mae_s | 1224.4 | 1247.7 | +23.3 |
| nll | 8.533 | 8.569 | +0.036 |
| coverage90 | 0.870 | 0.865 | -0.005 |
| generalization_ratio | 1.888 | 1.830 | -0.058 |
| worst_view_mae_s | 1376.5 | 1400.1 | +23.6 |
| objective_J | 1245.7 | 1218.3 | -27.3 |
| stage_time_corr | 0.66 | 0.57 | down |

## Mechanism
The prediction of H-011 held. In the smoke fits (fold0/A1 inner0-1), passage at the first event moved from
465-794 s to 2140-3728 s for lives of 3000-4543 s, and per-tool passage MAE fell (T9 1464 -> 566). On the proxy,
passage MAE fell by 238 s.

## Why rejected
- The primary (neural) MAE did not improve. It worsened by 46 s, within noise.
- `ledger.py evaluate` returned INVALID: the causality probe flagged one value, `lo` at T1R3B2 (fold0/A1 inner1), with
  a difference of 0.000427 s, about 1.4e-6 relative against a 1e-6 relative tolerance.
  - The unchanged reference already shows prefix/full differences of up to 0.0024 s (IT-000: 0.0009 s) on larger
    values, so this is a pre-existing float32 numerical floor (fusion over differently padded sequences). It is not
    future information, but it blocks acceptance and must be addressed on its own.

## Side finding (inner OOF, diagnostic)
- Reference blend `(1-w)*neural + w*passage`: w=0.25 gives 920 s, against 1005 for neural alone. The gain is bias
  cancellation: neural +253 s, passage strongly negative.
- In the candidate the blend helps less (1025 at w=0.25).
- So the neural forecast's systematic positive bias is the more direct target.

## Decision
Rejected. The code change is reverted. The DECISIONS.md entry stays (append-only) with a rejection note.
