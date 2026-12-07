# RCA IT-007 (ARCHITECTURE, H-014): direct linear readout path. INCONCLUSIVE, reverted

**Runs** (A1, 5 folds, inner, gpua100, same scope):
- seed 0: IT-007-proxy-59aa3c5-1206-141446 against reference IT-002-replay-5539e71-1206-104101. Tests COMPLETED:
  tests/unit 118 OK; tests/ 47 OK, including the 6 new tests in tests/test_linear_path.py.
- seed 1: IT-007-proxy-59aa3c5-1206-144524 against reference seed 1 in IT-002-calib-seeds-5539e71-1206-104058.
- CPU smoke IT-007-smoke-59aa3c5-1206-140104: green.

| | reference | candidate | delta | tools better |
|---|---|---|---|---|
| seed 0 neural MAE | 1004.9 | 966.1 | -38.8 | 8/10 |
| seed 1 neural MAE | 1014.1 | 1006.9 | -7.2 | 5/10 |
| 2-seed mean | | | **-23.0** | 8/10 |

**Seed 0 guardrails:** near-end 1224 -> 1121, J 1246 -> 1196, generalization ratio 1.89 -> 1.82, worst view
1376 -> 1327, tools beating elapsed 6 -> 7, NLL 8.533 -> 8.517, coverage90 0.870 -> 0.880, bias +253 -> +201.
`ledger.py evaluate`: INCONCLUSIVE.

## Reading
- The direction is consistent: every seed-0 guardrail improved, and the bias fell slightly at both seeds.
- The size is small. A 23 s two-seed gain is far below the MDE of 105.6 s (one seed) or about 75 s (two seeds).
- The ridge on the same inputs reaches 875 s. The linear path inside the model does not recover that signal, so
  the loss of information is not just a missing readout connection. Plausible reasons:
  - the trunk and heads still overfit and dominate the mixture location;
  - the path acts in log space on the "rel" descriptors, where the ridge uses "abs" in linear RUL space.
- H-014 stays supported, but this fix does not resolve it.

## Decision
Inconclusive. Reverted, so it does not confound later iterations. The idea stays in the backlog as tried, with
these numbers. A combined test (linear path + reduced trunk capacity) is a separate suggestion.
