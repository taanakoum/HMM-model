# RCA IT-024 review: median point readout of the neural mixture (VLT arch F2w16m)

Reviewer: rca-reviewer (fresh, did not do the work). Date: 2026-12-07.
Commit under review: 3d449bd (`IT-024: median point readout option ...`), parent 93d06bf.
Candidate: `.rca/runs/IT-024-proxy-3d449bd-1207-080801` (F2w16m). Paired reference: `.rca/runs/IT-023-proxy-93d06bf-1207-073430` (F2w16).
Registered proxy reference: `.rca/runs/IT-002-replay-5539e71-1206-104101` (A1).

## Verdict

VERDICT: REQUEST_CHANGES

Recommended ledger decision: **inconclusive**. Keep the option in the code as an unregistered VLT study architecture. Do not accept it as an improvement and do not record a root cause yet.

- **Integrity is clean.** The change is leak-free and causal. The registered model and the scoring code are unchanged. As an estimator change it is honest: training and the predictive distribution stay the same, and only the point summary of that distribution changes.
- **The paired −41.4 s is not a robust improvement.** In this paired comparison the median readout is in effect a downward shift. The sign of each tool's delta equals the sign of that tool's reference bias in 10 of 10 tools. The gain therefore depends on the tool mix:
  - tool bootstrap 95% CI is [−312, +226] s;
  - the exact sign-flip test gives p = 0.78;
  - leaving out any one of T3, T5 or T6 flips the sign.
- **The mechanism prediction is falsified on the pooled bias.** The hypothesis expected the bias to move toward 0. Instead it went from +182 s to −378 s.
- **Part of the J gain is an artifact.** The generalization ratio compares a median on the prediction tools with an expected value on the training tools.
- **Records are missing.** S-007's own risk note asks for a DECISIONS.md entry, and there is none.

## Findings

1. **PASS: claim vs numbers.** I recomputed from the `per_tool` tables of both metrics.json files:
   - Equal-tool means: F2w16m 909.15 s, F2w16 950.58 s, delta −41.43 s.
   - Per-tool deltas match the claim: T1 −231, T2 +198, T3 −511, T4 +538, T5 −690, T6 −575, T7 +332, T8 −252, T9 +307, T10 +469.
   - Both runs have the same scope: nonastreda, folds 0-4, seed 0, roles inner0-3, `devices ["cuda"]`, gpu_names `NVIDIA A100-SXM4-40GB`, partition gpua100. Both use caches linked from IT-000-full.
   - Both runs report `fits 43/20 failed 1`, so this is the same harvest artefact on both sides and still gives 40 occurrences. The crosscheck is ok in both (max_rel_diff 5.9e-16).
   - Passage MAE (1449.4), NLL (8.477), cov90 (0.8916) and width are bit-identical, which is consistent with "training unchanged".
   - The −95.8 s vs A1 is a cumulative chain of three changes (tempering + F2 + readout), not the effect of IT-024.

2. **FAIL (as an acceptance claim): statistics.**
   - The paired delta −41.4 s is below the MDE of 105.6 s (`.rca/calibration.json`). It is larger than the seed sd of 37.3 s, but the seed sd is not the relevant noise for a paired deterministic readout change. The relevant noise here is tool-to-tool variation.
   - 5 of 10 tools improve.
   - Tool bootstrap of the mean delta (20k resamples): 95% CI [−311.6, +226.5] s, P(delta > 0) = 0.39.
   - Exact sign-flip permutation over the 10 tools: p = 0.78.
   - Leave-one-tool-out mean delta: dropping T3 gives +10.8, T5 +30.7, T6 +17.9. Any single one of these three tools flips the conclusion.
   - Squared-error metrics get worse: MSE 1.302e6 → 1.384e6 (+6.3%), RMSE 1141 → 1177 s.
   - The ledger's own FALSE criterion ("under 20 s or tool-level losses on most tools") is not triggered. The predicted size (~60 s) was not reached.

3. **PASS: integrity.**
   - `python3 tools/rca/guard_tests.py --base 93d06bf --head 3d449bd` prints `INTEGRITY OK`.
   - The tests job is COMPLETED.
   - `leakage_ok: true`, causality probe `ok` (8 fits, max diff 0.00082 s, the same as the reference).
   - The commit touches no scoring (wp09/score.py, recompute.py), release, outage suite or evaluation key. The `rca.config.json` and `tools/rca/stage.py` diffs since 93d06bf belong to the user commit bd4f43d, not to IT-024.
   - No tool was dropped (10/10).
   - The decision is based only on inner OOF numbers.
   - Line-by-line audit of the code:
     - `point_readout` (wp09/train.py:48-55) is keyword-only and defaults to "mean".
     - `point_forecast` (train.py:58-59) uses `q[:,1]`. This comes from `quantiles(log_gamma, mu, sd)` of the causal filtered posterior, so it introduces no label or future dependence.
     - The ensemble mixture median (wp09/ensemble.py:79) uses the pooled member quantiles, which is consistent.
   - The registered model is unchanged:
     - `test_architecture_resolves_and_stays_out_of_the_registered_plan` asserts that every entry of `P["architectures"]` resolves to "mean" and that F2w16m is not in `jobs.configs()`.
     - F2w16m lives only in `vlt_architectures` (configs/wp09.json).
   - tests/unit/test_point_readout.py is new and only adds assertions. `test_all_forecast_paths_use_the_same_readout` checks source strings (`inspect.getsource`), so it is brittle, but it weakens nothing.

4. **CONCERN: modality robustness.**
   - Summary level is better: worst view 1216.8 → 1113.5, J 1173.3 → 1109.3.
   - The subset-view picture is mixed:
     - physical/subset/I 983.6 → 995.0 (+11.5) and physical/subset/IT 983.6 → 995.0 (+11.5) get worse;
     - feed/subset/T 943.6 → 948.2 (+4.6) gets worse;
     - physical/subset/T 1009.9 → 970.1 and FT 897.9 → 866.1 improve.
   - `view_mae_mean - mae` turned positive (+21.2 s; it was −2.9 s), so the J view-mean penalty rises by +10.6 s.
   - Per tool, the worst view gets worse on all five tools where the reference bias was negative: T2 1198 → 1516, T4 1056 → 1593, T7 1230 → 1568, T9 850 → 1019, T10 1475 → 1816.
   - J decomposition (my recomputation from tools/rca/metrics.py:88-108): MAE −41.4, view-mean +10.6, worst-view −15.5, generalization −17.6, coverage −0.2, passage 0. Total −64.1.
   - The −17.6 s generalization term is an artifact (see 5b).

5. **CONCERN / FAIL-adjacent: confounds.**
   - a. **One logical change.** Yes: a readout-only change, with weights_sha256 identical to IT-023 (stated in the claim and in reviews/RCA-IT-024-proof.md). Seeds, ceilings and scope are unchanged, and the reference was run on the same partition and GPU model. This is not an early-stopping effect, because training is identical.
   - b. **Generalization ratio mixes readouts.**
     - `fit_diagnostics` computes the training-tool MAE from `o["mean"]`, i.e. the expected value (wp09/train.py:263-264).
     - The prediction-tool MAE uses `p["mean"]`, the scored field, which holds the median under F2w16m (train.py:291-297).
     - So `generalization_ratio` 2.085 → 1.918 and `generalization_gap_s` 463.5 → 422.1 compare a median with an expected value. Train-tool MAE 487.08 is identical in both runs, which shows it was not recomputed.
     - The generalization health claim and 17.6 s of the J gain are not valid as reported.
   - c. **Lost provenance downstream.** `rec["expected"]` is written only on `full` views in `fit_and_forecast` (train.py:610-611). `reforecast.forecast` (wp09/reforecast.py:52) and `ensemble.mixture` (ensemble.py:79-81) do not keep the expected value. The refit/bag forecasts of a full run would therefore lose the expected value. The claim "expected kept" holds only for the inner-fit physical/natural records.

6. **FAIL (mechanism falsified as stated; the end-metric gain has only a partial mechanism).**
   - The hypothesis (ledger IT-024; S-007) predicted that the median removes the skew-driven positive bias, "cutting bias toward 0". What happened instead:
     - Pooled equal-tool bias went from +182.5 to −377.5 s, which is twice the magnitude with the opposite sign.
     - Per-tool reference bias (s): T1 +825, T2 −366, T3 +899, T4 −519, T5 +1242, T6 +1425, T7 −1011, T8 +631, T9 −338, T10 −963.
     - Every tool with a positive reference bias improves. Every tool with a negative reference bias gets worse, and its bias becomes more negative (for example T10 −963 → −1528, T4 −519 → −1194).
   - This is the signature of a near-uniform downward shift that trades errors between tool groups. It is not evidence that the median is the better summary for each tool. Mean |bias| per tool only moves from 822 to 769 s.
   - The claim says "short-lived improve, long-lived worsen". By H-001's life ordering (T5 shortest at 1538 s, T10 longest at 5121 s) this is roughly right. The exact split, though, is by the sign of the reference bias.
   - **What does support a mechanism:** near-end MAE improves on all 10 tools (999 → 642 equal-tool). Near the end the right tail of the mixture matters most, which is consistent with a skew effect at least late in life.
   - **Missing discriminator:** median readout against the mean minus a constant offset, with the offset fitted on the training tools inside each inner fit. Without this test, "median is MAE-optimal" cannot be told apart from "any downward shift helps on this tool mix".
   - **Gain depends on the base model's bias.** The zero-GPU pre-checks agree in sign (A1 −68, A1w16 −65, A0 −22), but the gain shrinks as the base model's pooled bias shrinks (A1 +253, F2w16 +182 → −41). This again suggests bias correction rather than a readout effect that holds regardless of the base model.

7. **FAIL: records.**
   - DECISIONS.md has no entry for IT-024, nor for IT-020 to IT-023. Backlog item S-007 states its own risk as "median vs mean changes the scored forecast definition: if adopted, needs DECISIONS entry". A change to the semantics of the scored "mean" field, even behind an unregistered option, needs a dated DECISIONS entry before any acceptance or full run.
   - CODEMAP: notes/codemap_notes.md:661-666 documents `point_readout` and `point_forecast`, and CODEMAP.md/.rca/codemap.json were regenerated in the commit. This part is OK.
   - Ledger: the IT-024 entry is still `analyzing`. reviews/RCA-IT-024-proof.md says "bias −378 s, against +253 s for the mean readout". The correct paired value is +182.5 s (IT-023 F2w16). +253 s is the A1 value.

## Answers to the caller's questions

1. **Leak-free, registered model unchanged?** Yes. Guard, leakage, causality and tests are clean. Registered architectures keep the expected value, and a test enforces this.
2. **Honest estimator change or evaluation-easing?** It is an honest estimator change. The point is a causal, label-free summary of the same predictive distribution, and scoring is untouched. Two problems remain: the scored field is still named "mean", and there is no DECISIONS entry. It also contaminates the generalization diagnostics (5b).
3. **Robust improvement or bias trade-off?** A bias trade-off. The delta's sign follows the reference bias sign in 10/10 tools, the CI spans 0 widely, and leaving out one of three tools flips it. On a tool mix with more long-lived (under-predicted) tools, for example the outer test tools or MATWI, the sign can reverse.
4. **Decision:** inconclusive (see Required fixes).

## Required fixes

1. Record IT-024 as **inconclusive**, not accepted. Do not register `point_readout: "median"` and do not use the −95.8 s chain as a reason to open a milestone.
2. Fix the generalization diagnostic so that the training-tool MAE uses the same readout as the scored field: apply `point_forecast` with the training-tool quantiles in `fit_diagnostics` (wp09/train.py:263). Add a test that fails before the fix and passes after. Then recompute J for F2w16m.
3. Run the discriminator from finding 6 at zero GPU on the saved IT-023 fits. Compare the median readout against (a) the mean minus a per-inner-fit constant estimated on the training tools only, and (b) a bias-corrected mean. If (a) matches the median, the effect is bias correction (H-013/H-001), not a skew effect, and the fix belongs in the training objective or heads, not in the readout.
4. Report a tool-mix robustness check: tool bootstrap CI and leave-one-out on the paired deltas, already computed here, to be added to the ledger. If this ever moves toward registration, also check MATWI inner OOF.
5. Keep the expected value alongside the median in every forecast path (`reforecast.forecast`, `ensemble.mixture`), or document that only inner-fit natural views keep it.
6. Add a dated DECISIONS.md entry describing the option and the change in meaning of the scored field for F2w16m (append-only).
7. Correct the proof note's bias reference (+182.5 s, not +253 s) through the ledger rather than by editing the existing review file.
8. A seed-1 repeat (proposed in the proof note) measures training noise but does not answer the tool-mix question, because the paired delta is deterministic given the weights. Do follow-ups 3 and 4 before spending GPU.
