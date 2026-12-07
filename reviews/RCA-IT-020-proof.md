# RCA IT-020 (VLT M5 E24, H-016): fresh-evidence tempering. Mechanism confirmed; primary MAE unchanged

**Run:** IT-020-proxy-933854f-1206-235035: A1w16 (ω0 = 1/16) and A1w4 (ω0 = 1/4), 5 folds, seed 0, inner0-3,
gpua100, 40/40 fits, tests COMPLETED (tests/unit 161 OK including tests/unit/test_evidence_temper.py), 1.467 GPU-h.
- Causality probe ok on 8 fits (max diff 0.00049 s).
- Reference: IT-002-replay-5539e71-1206-104101 (A1, ω0 = 1, same scope and harness).

| inner OOF, equal-tool | A1 (ω0 = 1) | A1w4 (1/4) | A1w16 (1/16) |
|---|---|---|---|
| MAE (s), primary | 1004.9 | 999.9 | 989.7 (−15.2; MDE 105.6) |
| stage_time_corr | 0.665 | 0.858 | 0.867 |
| near-end MAE (s) | 1224.4 | 1115.3 | 1080.6 (−143.8) |
| worst view MAE (s) | 1376.5 | 1338.1 | 1267.1 (−109.4) |
| NLL | 8.533 | 8.493 | 8.491 |
| coverage90 | 0.870 | 0.874 | 0.876 |
| J | 1245.7 | 1221.7 | 1217.8 |
| first-passage MAE (s) | 1409.3 | 1417.2 | 1458.3 |
| generalization ratio | 1.89 | 1.80 | 1.97 |
| tools better | – | 7/10 | 5/10 |

**Mechanism (proof criterion 2): confirmed.**
- The stage posterior now tracks life: stage_time_corr goes from 0.665 to 0.86–0.87 at both doses.
- No posterior "revivals" remain in the inspected fits (fold0/A1w16/inner0, T2: monotone stage mass).
- Near-end error and worst outage view improve with dose (none → 1/4 → 1/16).

**Primary prediction: FALSE branch.**
- The neural MAE stays within the MDE.
- The first passage does not improve: the generator rates stay fast, with passage ≈ 150–550 s on T2. Emission dominance
  is therefore not what drives the timing defect (H-011) or the per-tool lifetime offset (D1). This agrees with
  notes/rca_error_decomposition.md D5–D7: the offset is a data limit with the available signals.

**Decision:** rejected as a primary improvement. The proof standard needs primary > MDE. H-016 is supported for the
filter mechanism (stage tracking, near-end, outage robustness) and refuted as a driver of the primary error.
Tempering stays available as unregistered VLT architectures A1w16 and A1w4 (M5 E24). It is the best secondary-metric
configuration so far and a candidate base for the M5 and M9 combinations; the registered WP09 model is unchanged.
