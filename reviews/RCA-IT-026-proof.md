# RCA IT-026 (ARCHITECTURE, H-014): stacked point forecast (F2w16s): run cancelled, no measurement

- **Run:** IT-026-proxy-8aa759d-1207-100142 (commit 8aa759d).
- **Tests job FAILED,** 1 of 185 tests:
  - test_stack.test_only_fit_tool_labels_enter_the_ridge compared the saved ridge parameters with a plain dict `==`.
  - The parameters contain NaN entries: the registered usage_abs control's fallback is all-NaN and the context
    values are unknown on Nonastreda. NaN never equals NaN, so the test failed although nothing changed.
  - This is a defect in the test, not in the stack code. The other 6 stack tests passed: ridge equals the
    registered control, causality, view-aware hidden force, round trip, every forecast path, registered plan.
- **Fits:** the training array never started (more than 2 h pending; 4 of 9 gpua100 nodes down). Its jobs
  3014376/3014377 were cancelled, because a run with a failed tests job cannot be the accepted candidate, and the
  rerun produces identical fits (deterministic training).
- **Decision:** inconclusive, no measurement; the stack code is kept. IT-027 fixes the comparison (NaN-aware) and
  reruns the proxy.
