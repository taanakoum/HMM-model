---
name: hmm-rca-triage
description: Classify a Project 14 failure (poor RUL accuracy, poor generalization, instability, fragility to missing modalities) into root-cause classes - model, overfitting, underfitting, architecture, training setup, hyperparameters, split/cross-validation, fusion, preprocessing, encoding, adaptation, calibration, data limits, infrastructure - with the evidence fields and discriminating experiments for each. Use after every harvested run and whenever the root-cause board needs updating.
---

# Triage for the WP09 HMM pipeline

1. Gather symptoms from `.rca/runs/<run>/metrics.json` (inner OOF only):
   `summary.<arch>` (mae_s, passage_mae_s, elapsed_mae_s, skill_vs_elapsed, tools_beating_elapsed, near_end_mae_s,
   coverage90, nll, view_mae, worst_view_mae_s, generalization_ratio, generalization_gap_s, objective_J),
   `health.<arch>` (per phase: hit_ceiling, best_epoch, epochs_run, grad_norm_median, clipped_share,
   monitor_rise_after_best; stage_time_corr, mean_top_state_prob, stage_advance; fresh_*, gate_*,
   f1_interaction_rate), `warnings.by_kind`, `per_tool` (which tools fail), `occurrences` (fold/rotation detail).
   Field meanings: references/evidence_fields.md.
2. Map symptoms to classes with references/taxonomy.md. Always keep at least two competing hypotheses alive.
3. Prefer **zero-GPU discriminators** first: reforecast saved fits on other views (`wp09.reforecast ... --view`),
   per-tool/per-fold breakdowns, learning-curve study results, target-exposed adaptation diagnostics (inner
   validation tools only), synthetic fixtures (tests/unit/synthetic_wp09.py) where the truth is known.
4. Then the cheapest training discriminator (smoke, then proxy).
5. Locate code with references/code_lookup.md and the code-cartographer.
6. Record every candidate as `ledger.py hypo add --class ... --statement ... --evidence ...`.

Key project facts that shape triage (PIPELINE.md, RESULTS.md):
- Elapsed life is a strong control (development: 929 s Nonastreda). Beating it on most tools is the bar.
- About 300k parameters vs 5 to 8 lifetimes per fit: overfitting and between-tool offsets dominate risk;
  longer strict training raised unseen-tool error in development.
- F1 cross-attention almost never fires on Nonastreda by design: A0 vs A1 null results mean "rarely used", not
  "fusion is useless".
- Nonastreda has no operating conditions: A2 regimes can only switch at constant rates.
- The HMM learning rate deviation (1e-3) was decided on synthetic tools; watch hmm hit_ceiling and stage_time_corr.
- The refit trains 8 tools (4 updates/epoch) for the median of inner best epochs learned with 5 tools
  (3 updates/epoch): a known source of refit/inner mismatch.
- Monitor-based early stopping uses ONE monitor tool: noisy; large inner best-epoch spread makes the refit epoch
  count unreliable.
