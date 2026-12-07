# RCA IT-028 proof: smoke caught two more stack bugs (no proxy staged)

Smoke IT-028-smoke-ef981d8-1207-174550 (commit ef981d8, CPU):
- **2 fits trained.** Tests job 3020789 FAILED: 202 tests, 2 failures, 5 errors, all from the new IT-028 tests.
- **Harvest 3020791 cancelled** by the user's decision (2026-12-07: "stop the run, make changes and then run the
  correct run").

The new tests found two bugs:

1. **The params encoding flattened the shape.** IT-028's `_json` ravelled the usage_abs fallback (shape (3, 8)) to
   (24,).
   - Caught by test_stack.test_params_are_strict_json_and_round_trip: shapes (24,) vs (3, 8).
   - The IT-027 NaN crash is fixed by the null encoding, but the shape must be kept.
2. **The bag of stacked fits was broken since IT-026.**
   - wp09/ensemble.py:107 wrapped the whole `(point, ridge)` tuple returned by `stack.apply` into the member's
     "mean", a 2 x n tensor.
   - The refit's equal-weight bag failed: "forecast lengths differ from the 16 query events". KeyError 'predictions'
     followed in 5 LifecycleF2w16s bag and score tests.
   - The IT-026 test only checked that the call is present (`inspect.getsource`), not its result.
   - Inner OOF fits are not affected (train.forecast and reforecast unpack the tuple). The bag only affects
     refit/outer, so a proxy would not have shown it, but the milestone full run would have.

**Decision:** inconclusive, code kept. IT-029 fixes both (nested null-encoded lists keep the shape; the ensemble
unpacks the tuple), then smoke, then proxy.
