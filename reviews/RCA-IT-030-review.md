# RCA IT-030 review: stacked F2w16s (F2 + tempering 1/16 + 50/50 fit-tool ridge stack), proxy acceptance request

Reviewer: rca-reviewer (fresh, did not do the work). Date: 2026-12-07.
Inputs read:
- reviews/RCA-IT-030-proof.md;
- .rca/ledger.json (IT-020 to IT-030, Q-017 to Q-021, reference);
- .rca/calibration.json and rca.config.json (metrics, invariants);
- meta.json and metrics.json of IT-030-proxy-4af3b9b-1207-183646, IT-002-replay-5539e71-1206-104101,
  IT-000-full-9f9e2a4-1206-002730 and IT-023-proxy-93d06bf-1207-073430;
- the 20 inner*.json fit results of the IT-030 run (inner only);
- `git diff a3fa93b..4af3b9b` (whole stack: IT-026 to IT-030) and `git diff 3dcf49c..4af3b9b -- tests/`;
- tools/rca/metrics.py and tools/rca/leakage_probe.py (read-only), wp02/probes.py, wp02/data.py,
  notes/codemap_notes.md and DECISIONS.md.

No outer-test file was opened: no test_metrics.json, no refit JSON, no test-tool labels.

## Verdict

**NEEDS_MORE.** Do not accept or publish now. Close IT-030 as **inconclusive (positive, below the user's bar)**. This is
not a revert recommendation: the measurement and the implementation are sound.

What holds:
- The numbers reproduce exactly.
- Scopes match.
- The ridge sees only fit-tool labels and causal, view-aware inputs.
- The bag and refit are stacked consistently.
- Integrity is clean, and the mechanism is visible in the fit files.

Why acceptance is not justified:
1. **The acceptance rule used conflicts with the user's explicit rule for this iteration.** Q-018 ("Significance
   criterion for the F2w16s proxy (IT-030)") offered A, "beat A1 by the MDE", which is exactly the loop rule the proof
   invokes. The user chose B instead (≤ 820.8 s). Q-020 then says: without reviewer APPROVE, a local inconclusive
   commit, and A0 stays the published best. Splitting Q-018 into "milestone only" is the proof's reading, not the
   user's.
2. **The −148 s against A1 is a bundle of three ingredients, and none passed alone.** Tempering was rejected in IT-020
   and F2w16 in IT-023 (−54 s against A1). The only clean paired test of the change under review, the stack against
   F2w16 with identical weights, gives −93.6 s: below the MDE, p 0.08, driven by one tool.
3. **Records:** there is no DECISIONS.md entry. The invariant question below was never put to the user.

## Findings

### 1. Claim vs numbers: PASS

- I recomputed every figure from per_tool in the four metrics.json files: equal-tool means over the same 10 tools, each
  with 4 occurrences (40 per run).
  - F2w16s 856.98; A1 1004.91; A0 926.38; F2w16 950.58.
  - Deltas: −147.93, −69.40 and −93.60.
  - Per-tool deltas match the proof to the second. Example against A1: T1 −385.4, T5 −367.9, T2 −359.1, T3 −242.0,
    T4 −233.6, T9 −146.7, T7 −120.1, T10 +54.7, T8 +128.1, T6 +192.8.
- Tool bootstrap (20 000 resamples), my CIs:
  - against A1: [−264.0, −21.5];
  - against A0: [−150.0, +20.3];
  - against F2w16: [−192.6, −5.2].
- Exact two-sided sign-flip p over the 1024 enumerations: 0.061 against A1, 0.172 against A0 and 0.080 against F2w16.
  The proof's Monte-Carlo values 0.058, 0.17 and 0.077 are consistent.
- All secondary rows of the proof table match metrics.json: near-end, mean view, J, skill, tools beating elapsed, bias,
  generalization ratio and gap, NLL, cov90, width and passage.
- Decomposition from the 20 IT-030 inner fit files, natural view (`mean`, `neural_mean`, `ridge`):
  - neural 950.6 = IT-023 F2w16;
  - ridge alone 920.8 = the IT-025 ridge;
  - stack 857.0;
  - mean = 0.5·neural_mean + 0.5·ridge to 0 on every view.
  - So the in-model stack reproduces the offline probe, as claimed.
- Note: the "prediction 857.0 / observed 856.98" match recomputes the same weights deterministically (the IT-027
  weights are bit-identical to IT-023). It verifies the implementation. It is not independent evidence of a gain.

### 2. Statistics: CONCERN, decisive for the verdict

- **Against A1:** −147.9 is 1.4 MDE. 7 of 10 tools improve (≥ 0.6). The CI excludes 0. Leaving out any single tool
  keeps the delta between −121.5 (without T1) and −185.8, still beyond the MDE. On this comparison alone the loop rule
  is met.
- **But the comparison is not one change** (finding 5). The decision-grade paired estimate of the stack itself, against
  F2w16 with the same weights, is −93.6 s:
  - below the MDE of 105.6;
  - p 0.080;
  - 14 of 40 occurrences worse.
  - **T1 alone carries it:** −450.7 s. Without T1 the paired delta is −53.9 s. On T1, the neural (855) and ridge (689)
    errors cancel to 404.
- **Against A0** (the registered, published model): −69.4 s, CI crossing 0, p 0.17, 1.9 seed sd. Not significant, as
  the proof correctly says.
- One seed only (seed sd 37.3 s). No replicate of F2w16s exists.
- Context: the ridge alone (920.8) already beats A0 and F2w16 on inner OOF. Against its own linear component, the stack
  gains −64 s, also below the MDE.

### 3. Integrity: PASS

- `python3 tools/rca/guard_tests.py --base 3dcf49c --head 4af3b9b` gives INTEGRITY OK. Over the whole stack,
  `--base a3fa93b --head 4af3b9b`, also INTEGRITY OK.
- **Test diff 3dcf49c..4af3b9b is not purely additive, contrary to the proof's statement.** In IT-027,
  tests/unit/test_stack.py changed `self.assertEqual(a, b)` to `np.testing.assert_equal(a, b)`.
  - This is NaN-aware equality: values are otherwise compared exactly. The original assertion could not pass with
    NaN entries.
  - It came with a new positive control: a fit tool's labels must change the intercept.
  - I judge it a correction, not a weakening, and the guard agrees.
  - Everything else is new: test_params_are_strict_json_and_round_trip and the LifecycleF2w16s subclass, which
    inherits the rebuild, bag-average and outage-view bag tests.
- Tests jobs:
  - IT-030 proxy tests job 3021012 COMPLETED. The only "failed fit" line is the long-standing test fixture
    nonastreda/fold1/A2/seed2/inner2, which is also present in IT-002, IT-023 and IT-000.
  - Smoke IT-030-smoke-4af3b9b-1207-181654: all 4 jobs COMPLETED.
- metrics.json integrity: leakage_ok true, 0 violations. Causality probe ok: 8 checked, max_abs_diff 0.000818 s.
  crosscheck against wp09.score: ok, max relative diff 6.5e-16.
- **No prediction-tool labels reach the ridge:**
  - wp09/train.py:589 calls `RidgeStack.fit(s, labels, fit, w)`. `labels` holds fit and monitor labels only
    (report_labels are merged into `out_labels`, not into `labels`), and `fit` excludes monitor and predict tools
    (overlap check at wp09/train.py:352).
  - wp09/stack.py:60-66 keeps only labels of `tools` that are finite and > 0.
  - wp02.probes.fit_probe fits the Scaler on the fit-tool blocks only.
  - In all 20 inner fits, `stack.units == fit_scope`, with no fit/monitor overlap with query_scope.
- **No future data reaches the ridge:**
  - The usage_abs design (wp02/probes.py:10-44) is strictly per row: tool operating settings (speed, feed, depth from
    physical-context.json, wp02/data.py:64-68; label-free), tau/100, and the event's own 24+12 force descriptors.
  - tests/unit/test_stack.py:69 checks that perturbing later readings leaves earlier ridge forecasts unchanged.
- **View awareness:** wp09/stack.py:93 marks force columns unknown where the view hides F. In the fit files, the ridge
  in the I, T and IT views (both policies) differs from the natural-view ridge in 240 of 240 tool-occurrence checks.
- **Probe blind spot (informational):** tools/rca/leakage_probe.py truncates `events` but passes the full `series`.
  The ridge reads `series[u]` rows by event id, so the pipeline probe cannot detect a cross-row (future) dependence in
  the ridge path. Today the per-row design and the unit test above cover this. A future change to the ridge design
  must keep that unit test, because the probe will not catch it. The identical max_abs_diff to IT-023 is explained:
  the probe takes the maximum over mean, passage, lo and hi, and the last three are unchanged by construction.
- **Nothing protected was edited.** Files changed a3fa93b..4af3b9b:
  - configs/wp09.json: a `vlt_architectures` entry only; the registered table is still A0/A1/A1r/A2/A1c;
  - wp09/{stack, train, ensemble, reforecast, jobs}.py;
  - tests;
  - codemap files and notes.
  - Untouched: score.py, recompute.py, artifacts/wp01, outage views and evaluation keys. No tool was dropped.
- The decision uses inner OOF only.

### 4. Modality robustness and guardrails: PASS (with a correction to the proof)

- Against A1, every guardrail holds:
  - near-end −32%;
  - mean view −13%;
  - worst view −20%;
  - NLL −0.7%;
  - generalization ratio −5%;
  - cov90 +0.021.
  - **Passage is +40.1 s (+2.8%), inside the 5% guardrail but worse, not "equal" as the proof's decision-rule
    paragraph says.**
- Against F2w16 (paired): all 15 view MAEs improve, from −14.5 s (feed/subset/T) to −93.6 s. Passage, NLL, cov90 and
  width are identical (max per-occurrence difference 0).
- J is 1057.5, against 1245.7 (A1), 1125.7 (A0) and 1173.3 (F2w16).
- **The worst-view interpretation is right in substance but imprecise.** tools/rca/metrics.py:183-185 computes
  `worst_view_mae_s` per occurrence (fold × rotation × tool) as the max over the 15 outage views (physical/natural
  excluded, feed/natural included). metrics.py:229-247 then averages it over the 4 occurrences of each tool and over
  the tools.
  - So 1103.1 is an equal-tool mean of per-occurrence maxima. It is necessarily ≥ the max of the equal-tool view means.
  - That max is physical/subset/T at 960.3 s, verified (F2w16: 1009.9 s).
  - The proof's "per-tool worst-view mean" should say "per-occurrence worst view, averaged over occurrences and then
    tools".
  - The guardrail and J use the 1103 figure, which improves against every reference.
- Pre-existing and not caused here: physical/subset/IT equals physical/subset/I in every run, including the references.

### 5. Confounds: CONCERN

- **More than one logical change against the reference.** F2w16s against A1 combines three things:
  - F2 fusion (IT-022/023; F2w16 **rejected** in IT-023, −54 s against A1);
  - evidence tempering 1/16 (IT-020, **rejected**, −15 s);
  - the stack (−93.6 s paired).
  - None of the three passes the MDE alone. Accepting F2w16s "against A1" accepts both rejected ingredients through
    the stack.
  - The IT-025 probe of A1+stack (885.7, −119) suggests the stack is the operative part. But it is a probe, not a
    pipeline run.
- IT-030's own logical change (the refit carries its stack into the bag, wp09/train.py:590) is not exercised by a
  proxy at all: there are no refit or bag roles. The proxy measures the IT-026 architecture. The acceptance is
  therefore of IT-026 to IT-030 as a block. That is acceptable as one logical change (the stack plus its three
  serialization and bag fixes), but the record should say so.
- **Scope:** all four runs have nonastreda, folds 0-4, seed 0, roles inner0-3, device cuda, partition gpua100 (A100),
  and caches linked from IT-000. Same tools and occurrences.
  - The freeze hashes differ (b95d…, 443c… for A1/A0, b9fc…), as expected from the registry additions.
    other_freeze_fits is 0 in each run.
  - The A1 reference is at commit 5539e71, the standard loop practice.
- The A0 reference comes from IT-000, whose tests job FAILED (hub snapshot checksum; baseline accepted under the Q-005
  exception). That is acceptable for context, but A0 should not anchor an acceptance without that caveat.
- The change does not move early stopping: the neural training is bit-identical to IT-023. Best epochs are identical
  (fusion 10.5, HMM 30.5, joint 4.0), and so is stage_time_corr (0.8757).

### 6. Mechanism: PASS (plausible, partly shown)

- H-014 predicts that an overfit neural readout and a regularized linear control make partly independent errors.
- From the IT-030 inner fits:
  - median per-occurrence correlation of neural and ridge errors 0.60 (range −0.17 to 0.95);
  - the stack beats both components (950.6 / 920.8 → 857.0).
- Generalization:
  - predict-tool MAE 860.8 → 746.5;
  - train-tool MAE nearly flat, 487.1 → 479.0 (ridge in-sample on fit tools);
  - ratio 2.085 → 1.787.
  - This is the direction expected from variance reduction on unseen tools.
- The HMM diagnostics are unchanged, as expected for a readout-only change. The gain is in the point readout, not in
  the filter: it is a remedy, not a confirmed root cause.
- **Correction to the proof's caveat:** "the ridge pulls long-lived tools down" fits T10 only. Bias: T10 −963 → −1118,
  T6 +1425 → +1508, T8 +631 → +797.
  - T6 and T8 are over-predicted more, so for them the ridge pushes the forecast up.
  - The accurate statement: the ridge (largely operating settings and the clock) shrinks toward the fit-tool life
    scale, and hurts tools whose life departs from it in either direction.

### 7. Records: FAIL (fixable)

- **DECISIONS.md has no dated entry** for the stacked point forecast (IT-026 to IT-030). The last commit touching it is
  IT-017.
  - This is a behavioural change: when `stack_ridge` is set, the scored `mean` is no longer the mixture mean.
  - The project itself treated this as notable: DECISIONS.md:195 records "the scored point forecast stays the mixture
    mean".
- **Invariant not raised with the user.** rca.config.json lists the invariant "Two forecasts from the filtered state:
  neural lognormal mixture and first-passage time".
  - In F2w16s, half of the scored point is a ridge that does not read the filtered state.
  - The intervals, NLL and coverage still come from the unshifted mixture, so the point and its predictive
    distribution are no longer coherent: the point is not the mixture mean.
  - Q-017 shows the user knows a "stacked model F2w16s" exists, but no question asked whether this satisfies the
    invariant. Per CLAUDE.md, silence is not approval.
- CODEMAP: `codemap.py --check` gives "CODEMAP up to date". notes/codemap_notes.md:669-684 describe wp09.stack, the
  bag path and the tests. PASS.
- Ledger: the IT-030 status is `analyzing`, and the 22:36 note's numbers match the evidence. `ledger.py evaluate` is
  INVALID only because the architecture names differ: metrics.json shows identical tool sets and occurrences. That
  verdict should be recorded with a manual paired comparison, as above.

## Required fixes

1. **Decision:** close IT-030 as **inconclusive** under Q-018 (B) and Q-020: local commit, no publish.py, and A0 stays
   the published best. Accepting under the loop rule against A1 requires the user to explicitly revise Q-018 for this
   iteration (ask-the-user). The agent cannot reinterpret Q-018 as milestone-only.
2. **DECISIONS.md:** append a dated entry for IT-026 to IT-030. It must state what changed (the scored point =
   0.5·mixture mean + 0.5·fit-tool ridge when `stack_ridge` is set; unregistered `vlt_architectures` F2w16s), why
   (H-014, IT-025), what is unchanged, and its status.
3. **Invariant:** ask the user whether a point forecast that is half a non-HMM ridge is compatible with "two forecasts
   from the filtered state". Alternatively, document the stack as a reported third forecast next to the mixture mean,
   rather than a replacement of the mixture mean. Resolve this before any future acceptance or milestone of F2w16s.
4. **Proof corrections:**
   - (a) The tests in 3dcf49c..4af3b9b are not only additions: IT-027 replaced `assertEqual` with the NaN-aware
     `np.testing.assert_equal`, plus a positive control. This is not a weakening; guard_tests is clean.
   - (b) First-passage against A1 is +40 s (+2.8%), worse but inside the 5% guardrail, not "equal".
   - (c) Worst view 1103 s = mean over tools of the per-occurrence worst outage view (max over 15 views per fold ×
     rotation × tool, averaged over occurrences, then tools). The worst equal-tool view mean is physical/subset/T at
     960.3 s.
   - (d) The bias caveat: the ridge worsens T6 and T8 by over-predicting and T10 by under-predicting (shrinkage toward
     the fit-tool life scale), not "pulls long-lived tools down".
   - (e) State that the paired stack effect against F2w16 (−93.6 s) is below the MDE and depends on T1 (−53.9 s
     without it), and that the gain against A1 combines two previously rejected ingredients with the stack.
   - (f) The 857.0 "prediction" is a deterministic recomputation on identical weights (implementation check), not
     independent confirmation.
5. **If acceptance is pursued later** (only after the user revises the rule), provide evidence on the stack as a
   single change:
   - at least 2 more seeds of F2w16s and of F2w16 (paired); or
   - a pipeline proxy of A1 + stack (A1s) against A1, so that the reference differs by one logical change. The probe
     predicts 885.7 s, −119 s.
   - Report the paired delta, the leave-one-tool-out range and the exact sign-flip p.
6. **Informational:** keep tests/unit/test_stack.py::test_ridge_input_is_causal_and_view_aware as the causality guard
   for the ridge path. The pipeline causality probe truncates events but not the series, so it cannot see a cross-row
   dependence in the ridge design.
