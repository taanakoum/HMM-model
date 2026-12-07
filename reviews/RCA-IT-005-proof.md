# RCA IT-005 (INSTRUMENTATION, H-015 vs H-014): causal force-trend discriminator

CPU smoke IT-005-smoke-e242767-1206-132056 at commit e242767, 0 GPU-h. Tests: tests/unit 118 OK, including the
4 new causality tests in tests/unit/test_trend_features.py (4 CUDA skips); tests/ 41 OK. The probe ran in
wp09.diagnose and wrote artifacts/wp09/score/trend_probe.json.

**Data:** the 20 inner splits of IT-002-replay (A1, seed 0), inner fit and validation tools only, equal-tool MAE.
- **Ridge test:** a tool-balanced ridge with penalty 0.1, as the registered control.
- **Residual test:** a leave-one-tool-out regression of the reference model's out-of-fold errors.

| set (inputs) | ridge MAE | model MAE after residual correction |
|---|---|---|
| model A1 reference | 1004.9 | 1004.9 (uncorrected) |
| R: usage_abs design (40 values) | **920.8** | 1061.2 |
| RT: R + 30 trend features | 1061.7 | 1117.3 |
| T: trend alone (30) | 1071.8 | 1094.3 |
| C: cumulative and bookkeeping (6) | 970.2 | 1111.7 |

Per tool, RT beats R on only 3 of 10 tools (T3, T8, T9), and C beats R on 2 (T6, T8).

## Reading against the prediction
- **H-015 (missing temporal information): not supported.** Trend features worsen the ridge by 141 s and explain
  none of the model's residuals out of tool.
- **H-014 (learning problem): supported.** A linear ridge on the current inputs beats the model by 84 s on identical
  inner splits. The information is in the current inputs, and the model fails to turn it into accurate forecasts on
  unseen tools.
- **No feature set predicts the model's error on a held-out tool.** Every residual correction makes the MAE worse,
  so the error is a tool-specific offset, not a function of these features.

## Caveat
The penalty is 0.1 for all sets, and RT has 70 inputs. A penalty sweep runs in IT-006, a separate change, because
this iteration can no longer be patched after staging.

## Decision
Inconclusive with --keep: instrumentation only, and no model reads the features.
- The decision for the user's proposal (no trend input slot until the sweep is in) is recorded in the ledger.
- The features and their causality test stay available if the sweep reverses this.
