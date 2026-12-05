---
name: integrity-guard
description: Non-negotiable integrity rules of the Project 14 loop - never make tests or the evaluation easier, and prevent data leakage across force, image and text - with the tools that enforce them and the penalties. Use before editing any test, protocol, outage, scaling, reference, replay or split code, and before every acceptance.
---

# Integrity: tests, evaluation, leakage

Any integrity failure makes a candidate INVALID. There is no agent override; only the user can change the
strictness of a test or the evaluation, outside the loop.

## Tests may only get stronger
`python3 tools/rca/guard_tests.py [--base <commit_open>]` compares test files with AST and refuses: a test removed
or renamed, fewer assertions in a test, a new skip/skipIf/skipTest/expectedFailure (also class-level), a loosened
tolerance (places down; delta/atol/rtol/tol up), a deleted test file. post_tool hook warns at once; compare.py and
ledger close refuse. A failing test means the change is wrong or the test found a real regression: fix the code.
Add a test for every bug you fix (it must fail before the fix and pass after: record both in the ledger).

## The evaluation is fixed
Never change: configs/wp09.json evaluation keys (outer_folds, datasets, near_end_s, warning_horizon_s, metrics,
controls_at_scoring, test_predictions, selection, calibration, seal_test, target_exposed_at_scoring,
control_ridge, studies), configs/outages.yaml, wp05/pilot.py `suites`/`criterion`, wp05/replay.py `SUBSETS`,
wp09/score.py, wp09/recompute.py, the release (artifacts/wp01/**). Never drop a tool, fold or view from scoring;
compare.py refuses different tool sets.

## Leakage, all three modalities
Checked automatically on every run (harvest job):
- Split audit (metrics.py): fit, monitor and inner-validation tools disjoint; no outer-test tool inside any inner
  fit; inner validation tools within the outer-training set; empty support scope in strict fits.
- Causality probe (leakage_probe.py): forecasts on causal prefixes (25/50/75% of a tool's events, removing future
  force, photos and reports together) must equal the full-sequence forecasts on shared events; every normalisation
  module (CoordinateScale per modality/token kind) must be fitted on the fit tools only.
- Label isolation: training loads targets of fit/monitor tools only (`load_outer`); test labels are attached after
  training (`report_labels_for`); tests prove they cannot change forecasts.
Check by reading code (code-cartographer) whenever you touch the area:
- Force/descriptors: prefix references use operations <= 4 and earlier events only; copied recordings carry no
  future force; scaling statistics from fit tools.
- Images: a photo is evidence only from its inspection event on; the age of the latest photo is used, never a
  stale photo counted as fresh; the endpoint-defining inspection must not inform forecasts at or before the pass
  it labels except causally after it is taken.
- Text: reports are withdrawn when their force source is hidden; they restate force (not independent evidence).
- References (A1r): built inside each outage view from visible readings only; fallback from fit tools only.
- Conditions: none on Nonastreda; on MATWI the condition input can identify tools (A1c exists for this).
- Selection/calibration: inner OOF only; never outer test; never target-exposed adaptation.
- Decisions across many iterations on the same 10 tools are themselves adaptive exposure: keep the count of
  iterations and milestones in the ledger and report it.

## Penalties
INVALID verdict, refusal to accept and to publish, and a mandatory hypothesis entry
(`hypo add --class PIPELINE_BUG --statement "leak: ..."`) for any leak found; a lesson skill once fixed.
