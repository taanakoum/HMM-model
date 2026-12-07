# RCA IT-014 (PIPELINE_BUG): multi-output ridge fix; §46.5 diagnostics of the synthetic logs. Fixed, gate passed

**Run:** IT-014-smoke-d7aae33-1206-183800 (CPU, 0 GPU-h, wall 20.1 min). Tests COMPLETED, including the new regression
test `test_ridge_multi_output_matches_per_column`; under the old code it would raise the IT-013 broadcasting error.
The diagnostics completed; a copy is in notes/data/it014_text_diagnostics.json.

**§46.5 results** (inner splits only: the 20 inner fits of the proxy reference; equal-tool means):

| | K-full | K-noforce | exposure ridge | elapsed life | constant (K-null) |
|---|---|---|---|---|---|
| text-only RUL MAE (s) | 1001.9 | 1000.4 | 946.5 | 1063.0 | 992.7 |
| R² K → current log RMS (3 axes) | −0.155 | −0.176 | −0.084 | | |
| AUC "final inspection" | 0.581 | 0.581 | 0.903 | | |

**Reading:**
- **Text-only skill.** K-noforce does not beat the uninformed constant (1000 vs 993 s). Its 63 s margin over
  elapsed life is the same margin the constant has (elapsed life is a weak control on these inner splits). No leakage
  signal. K-full is no better than K-noforce, so the coarse, noisy force sentences add nothing measurable to the
  text-only RUL.
- **Independence.** All R² values are negative out of sample, because absolute force levels differ between tools. K
  explains no current-force variance across tools, and K-full is only slightly above K-noforce (+0.02). Limit: the
  force sentences are relative to each tool's early life, while this target is absolute. A relative-descriptor target
  would be a sharper test; it is left for M3.
- **Endpoint.** Inspection entries do not identify the final inspection (AUC 0.58). Exposure alone does (0.90),
  because the latest inspection has the largest exposure. The text is far below exposure, so no outcome leaks through
  the inspection entries.

**M1b gate** (MILESTONES): the §46.6 tests pass, and K-noforce text-only does not clearly beat elapsed life beyond
what an uninformed constant does. PASSED.

**Decision:** inconclusive (bug fix in a diagnostic, no model claim); kept.
