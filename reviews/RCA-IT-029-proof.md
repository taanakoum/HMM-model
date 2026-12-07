# RCA IT-029 proof: smoke caught a third stack bug (unstacked refit member in the bag)

Smoke IT-029-smoke-aa770fd-1207-175834 (commit aa770fd, CPU):
- **The IT-028 failures are fixed:** the params JSON round trip keeps every shape, and the ensemble unpacks the pair.
- **Tests job 3020850:** 1 failure.
  - LifecycleF2w16s.test_bag_equals_the_average_of_the_saved_members, on view feed/block/15/1/F: 16/16 means differ,
    max 78.5 s.
- **Cause:** train.bag (wp09/train.py:737) adds the live refit `core` as the 5th member.
  - fit_and_forecast keeps the RidgeStack in a local variable and never attaches it to `core`, so the ensemble
    (`core.__dict__.get("stack")`) treats the refit member as unstacked.
  - Members rebuilt from disk (reforecast.rebuild) are stacked.
  - Result: the bag mixed 4 stacked inner members with 1 unstacked refit, on every view. The natural-view assertion
    comes later in the same test.
- **Scope:** inner OOF fits are unaffected (their forecasts use the closure's stack). The defect only affects the
  refit's bag (outer, milestone).
- **Harvest 3020852 cancelled** (user permission 2026-12-07 to stop runs and fix).
- **Decision:** inconclusive, code kept. IT-030 attaches the stack to the live core (`core.__dict__["stack"]`, as
  rebuild does).
