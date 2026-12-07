# RCA IT-030 proof: stacked F2w16s (F2 fusion + tempering 1/16 + 50/50 fit-tool ridge stack), proxy result

**Run:** IT-030-proxy-4af3b9b-1207-183646.
- Commit 4af3b9b, run on gpua100 (ruche-gpu13).
- Scope: nonastreda, folds 0-4, seed 0, inner0-3.
- 20/20 fits, median fit 768 s, 0.661 GPU-h.
- Tests job COMPLETED. Smoke IT-030-smoke-4af3b9b-1207-181654 was fully green, including the new LifecycleF2w16s e2e tests and
  test_params_are_strict_json_and_round_trip.
- The only "failed fit" line is the test fixture nonastreda/fold1/A2/seed2/inner2, which is also present in the reference run.
- Integrity: leakage_ok true, causality probe ok (8 fits, max abs diff 0.00082 s).

**Prediction (IT-025 zero-GPU probe on the IT-023 fits):** 857.0 s on natural.
**Observed:** 856.98 s. The neural-mean component reproduces F2w16 (IT-023) at 950.6 s, as batch invariance (IT-023)
predicts for identical training. So the gain comes entirely from the stacked readout, and the in-model implementation
matches the offline probe (stackfits.py: scored stack equals the recomputed stack on every view).

## Inner OOF, equal-tool, same scope (A0 comes from the full run's inner fits, same folds/seed/roles)

| metric | A1 ref (IT-002) | A0 (IT-000) | F2w16 (IT-023) | **F2w16s (IT-030)** |
|---|---|---|---|---|
| MAE (s) | 1004.9 | 926.4 | 950.6 | **857.0** |
| near-end MAE (s) | 1224.4 | 1041.7 | 999.4 | **826.9** |
| worst view (s) | 1376.5 | 1230.0 | 1216.8 | **1103.1** |
| mean view MAE (s) | 1019.7 | 949.6 | 947.6 | **885.4** |
| J | 1245.7 | 1125.7 | 1173.3 | **1057.5** |
| skill vs elapsed | 0.055 | 0.129 | 0.106 | **0.194** |
| tools beating elapsed | 6/10 | 7/10 | 5/10 | 7/10 |
| bias (s) | +252.5 | +111.3 | +182.5 | +142.3 |
| generalization ratio / gap (s) | 1.888 / 457 | 1.668 / 363 | 2.085 / 464 | 1.787 / 378 |
| NLL / cov90 / width (s) | 8.533 / 0.870 / 5184 | 8.400 / 0.886 / 4491 | 8.477 / 0.892 / 4910 | 8.477 / 0.892 / 4910 |
| first-passage MAE (s) | 1409 | 1422 | 1449 | 1449 |

NLL, coverage, width and first-passage are unchanged relative to F2w16 by construction: the stack changes only the point.

**Per-tool deltas, F2w16s minus reference (s), with 20 000-resample tool bootstrap and sign-flip test:**
- **vs A1 (proxy reference):** −147.9; better on 7/10 tools; 95% CI [−264, −21.5]; p_signflip 0.058.
  - Per tool: T1 −385, T2 −359, T5 −368, T3 −242, T4 −234, T9 −147, T7 −120, T10 +55, T8 +128, T6 +193.
- **vs A0:** −69.4; better on 7/10; CI [−150, +20]; p 0.17.
- **vs F2w16 (paired, same weights):** −93.6; better on 7/10; CI [−193, −5]; p 0.077.
  - Per tool: T1 −451, T7 −198, T2 −130, T4 −132, T3 −131, T9 −84, T5 −39, T10 +34, T6 +80, T8 +115.

Views:
- The stack improves all 15 view MAEs relative to F2w16. The worst view is now physical/subset/T at 960.3 s (F2w16: 1009.9 s).
- In the summary, the worst-view figure of 1103 s is the per-tool worst-view mean.

## Decision rule
- Loop rule (proxy reference A1, MDE 105.6 s): −147.9 s is beyond the MDE, and no guardrail is broken. Near-end,
  worst view, J, skill, generalization ratio, NLL and coverage all improve, or are equal to A1 for first-passage
  (+40 s, an unchanged component inherited from F2w16).
- User overnight rule Q-018 (B): significant for the milestone workflow only if the MAE is ≤ 820.8 s (A0 − MDE).
  At 857.0 s it is **not significant against A0** (−69.4 s, under one MDE). So, per Q-018 and Q-019, no full run and
  no outer read tonight.

## Caveats
- One seed. The seed sd is 37.3 s, so the 69 s gain over A0 is about 1.9 seed sd and inside the MDE.
- A0 inner numbers come from the full-run fits. They have the same scope and code path for A0, but they ran in a
  different job on A100, and A0 was not re-run on this commit.
- The stack ridge is fitted on the fit tools only, inside each inner rotation (view-aware); the leakage probe and
  causality probe pass.
- Bias stays positive (+142 s). T6, T8 and T10 get worse: the ridge pulls long-lived tools down.

## Requested decision
Accept as the new proxy best (loop rule against reference A1), keeping A0 as the published confirmatory model
until a milestone confirms F2w16s on the outer test (planned IT-031, documented as future work).
Tests added in IT-028 to IT-030 are new tests only: test_stack.py::test_params_are_strict_json_and_round_trip and
test_wp09_e2e.py::LifecycleF2w16s.
