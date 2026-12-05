---
name: rul-metrics
description: The metrics, decision rule and exposure rules of the Project 14 RCA loop - equal-tool RUL MAE, first-passage MAE, elapsed-life skill, generalization ratio and gap, near-end MAE, NLL, coverage, outage-view robustness, the composite objective J, and when outer-test numbers may be read. Use when evaluating any run.
---

# Metrics and decisions

Unit: the physical tool. Errors in cutting seconds; per tool first, then equal-tool means (contract §18.5:
RMSE = sqrt(mean tool MSE)). Datasets never pooled (Nonastreda now).

| Metric | Meaning | Direction |
|---|---|---|
| mae_s (primary) | neural mean forecast MAE on inner validation tools, natural physical view | lower |
| passage_mae_s | first-passage-time forecast MAE | lower |
| elapsed_mae_s / skill_vs_elapsed | elapsed-life control on the same events; skill = 1 - MAE/elapsed | skill higher |
| tools_beating_elapsed | consistency across tools | higher |
| near_end_mae_s | true RUL <= 600 s | lower |
| nll, coverage90, width_s, interval_score_s | raw predictive distribution quality (scale 1) | nll lower, coverage near 0.90 |
| generalization_ratio / gap | prediction-tool MAE / and minus training-tool MAE (memorisation) | lower |
| view_mae, view_mae_mean_s, worst_view_mae_s | modality-outage robustness (7 subsets x 2 policies) | lower |
| objective_J | MAE + 0.5*(mean view - MAE)+ + 0.25*(worst view - MAE)+ + 0.1*MAE*(ratio - 1.5)+ + 0.5*MAE*abs(cov - 0.9) + 0.25*(passage - elapsed)+ | lower |

## Decision rule (tools/rca/compare.py; thresholds from calibration)
IMPROVED only if: paired equal-tool delta <= -MDE; at least 60% of tools better; no guardrail broken (first-passage
+5%, near-end +10%, NLL +5%, mean view +5%, worst view +10%, generalization ratio +15%, coverage drop 0.05); J not
worse; no failed fits; integrity clean (leakage audit, causality probe, tests job, guard_tests). INVALID (no override)
on any integrity failure, different tool sets, scope/device/GPU mismatch. INCONCLUSIVE: at most one more seed
(only if the calibrated design allows), otherwise reject and revert.

## Exposure
- Decide only on inner out-of-fold metrics. Outer-test numbers (refit forecasts, test.json, recompute, studies,
  full-run diagnostics) are readable only inside a milestone on a harvested FULL run; each milestone counts as a
  test peek and is listed in RCA_LOG.md. The first milestone on the unchanged baseline is the confirmatory result of
  the registered v6 protocol; later ones are post-hoc and must be recorded as exposure in DECISIONS.md.
- Never select among candidates by outer test. Never report target-exposed adaptation numbers as strict results.
