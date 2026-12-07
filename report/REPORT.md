# Project 14 HMM (WP09): root-cause analysis of the unseen-tool error, and results

*Status: final, 2026-12-07. **Final model: A0, the registered baseline.** The user decided (Q-022 = B) that the
stacked point forecast is not allowed as the scored forecast, because it does not come from the HMM filtered state.
So F2w16s (857.0 s inner) is reported as a post-hoc analysis only.
Data for slides: the CSV files in this folder (see "Files" at the end).*

## 1. Question and setup

**The model:** multimodal frozen-encoder fusion (force, photos, text) feeding a factorial continuous-time HMM. It
produces two forecasts: the neural mixture's expected RUL and the first-passage RUL.

**The question:** why the model does not beat simple controls (elapsed life, constant, ridge) on tools it has never
seen, and how to fix that with evidence.

**Data and evaluation:**
- Nonastreda: 10 tools, tool-level locked splits, 5 outer folds × 4 inner rotations.
- Every decision uses the **inner out-of-fold** equal-tool RUL MAE (seconds, natural view). The outer test was read
  only once, for the confirmatory baseline (milestone M-001).
- **Noise:** the seed standard deviation of the inner MAE is 37.3 s, so the minimum detectable effect at 1 seed is
  **MDE = 105.6 s**.
- **Decision rule (user, Q-018):** an improvement counts as significant only if it beats the best registered model
  (A0, 926.4 s) by the MDE, i.e. **≤ 820.8 s**.

**Process:**
- **Iterations:** 30 RCA iterations (IT-000 to IT-030), one hypothesis and one change each.
- **Runs:** each change got a CPU smoke run and/or a 20-fit A100 proxy run on Ruche.
- **Review:** an independent reviewer audited each one before any acceptance.

## 2. Baseline (IT-000, registered v6 protocol, 115 fits, 4.4 GPU-h)

| | A0 | A1 | A1r | A2 | elapsed life | constant | ridge (usage+abs) |
|---|---|---|---|---|---|---|---|
| Inner OOF MAE (s) | **926.4** | 1004.9 | 1070.5 | 992.2 | 1063 | – | 920.8 (probe) |
| Outer test MAE (s), M-001 | 1044 (bag 1003) | 1142 | 1164 | 1124 | 1045 | 986 | **959** |

- **On the outer test, no model arm beat the constant or ridge controls.** A0 vs elapsed: −0.7 s [−262, +224], with
  5/10 tools better.
- **Strong overfitting:** generalization ratio 1.5–1.9 (train-tool MAE about 300 s vs unseen 926–1070 s), and the
  first-passage MAE (1367–1439 s) is worse than elapsed life.

## 3. What the RCA established (root-cause board)

**Main finding:** the unseen-tool error is mostly an **information limit**, not a training defect.

- **H-017 (supported).** Tool lifetimes vary strongly (CV 0.36, 1538–5121 s) for reasons the inputs do not record:
  Nonastreda has no speed, feed, depth or workpiece data.
  - IT-021: capacity fits reach 300 s in-sample against 1005 s unseen.
  - The learning curve is flat across 2–5 fit tools (1001 / 1111 / 997 / 1005 s), so more capacity or more training
    does not help.
- **H-001 / H-013 / H-014 (supported).** Between-tool offsets and a systematic high bias dominate the error. A simple
  tool-balanced ridge on the same causal inputs transfers better (921 s) than the neural network.
  - Learned out-of-target offsets hurt by 80–122 s.
- **H-016 (supported, fixed in the unregistered architectures).** The untempered 16-dimensional emissions saturated
  the HMM filter.
  - IT-020 evidence tempering raised stage-time correlation from 0.67 to 0.87, cut the near-end MAE by 144 s and
    the worst view by 109 s, but left the main MAE within noise (989.7 s).
- **H-005 (supported).** Frozen image and Mantis tokens carry tool identity more than wear. The physical force
  descriptors are what transfers.
- **H-015 (refuted).** Missing temporal trend information is not the cause: causal trend features did not help.
- **Still open:** H-004 (optimizer), H-007 (per-tool calibration), H-009 (early-stopping objective), H-012 (photos
  never fresh at force events).

## 4. Experiments (inner OOF MAE, A1 reference 1004.9 s, A0 926.4 s)

| Iteration | Change | MAE (s) | Outcome |
|---|---|---|---|
| IT-003 | Emission-free lifetime likelihood in the HMM objective | 1050.8 | rejected |
| IT-004 | Point-loss weight 0.1 → 1.0 | 1003.3 | rejected |
| IT-007 | Zero-initialized linear readout on current inputs | 966.1 / 1006.8 | inconclusive |
| IT-009 | Modality dropout (force-only training views) | 995.8 / 1066.7 | rejected |
| IT-015–18 | PatchTST temporal encoder (VLT M2) | 1029.3 (T1), 1047.4 (T1nc) | no gain |
| IT-019 | Mantis + cross-channel attention (A1x) | 986.3 | null |
| IT-020 | Fresh-evidence tempering (A1w16) | 989.7 | mechanism confirmed, MAE within noise |
| IT-022/23 | F2 reliability-aware fusion + tempering (F2w16) | 932.6 / 950.6 | within noise |
| IT-024 | Median instead of mean as the point forecast (F2w16m) | 909.2 | trade-off between tools (CI [−312, +226]) |
| IT-025 | Zero-GPU stack probe: 50/50 neural + fit-tool ridge | 854.9–868.8 on 4 saved fit sets | beats both parts on 4/4 sets |
| IT-026–30 | Stacked model F2w16s inside the pipeline | see section 5 | engineering, then proxy |

**Zero-GPU findings not adopted:**
- **Hiding photos at prediction:** 30–70 s better, but the user chose to keep photos (Q-016).
- **Ensembles:** different architectures gain about 40 s; replicate seeds of the same architecture only 2–7 s.
- **Ridge penalty tuned inside each fit:** about 45 s worse than the fixed registered penalty.

## 5. Final result: A0 (registered baseline), plus a post-hoc analysis of the stacked forecast F2w16s (IT-030)

**Final model: A0.**
- A0 is the registered baseline: inner OOF 926.4 s; outer test 1044 s, or 1003 s bagged (M-001).
- No variant that keeps the scored point inside the model (neural mixture or first passage from the filtered state)
  beat A0 by the MDE on the inner folds. The closest was F2w16 at 950.6 s.
- The user decided (Q-022 = B, 2026-12-07) that the stacked point below is not an admissible scored forecast, under
  the invariant "two forecasts from the filtered state". It is reported as a post-hoc analysis: it measures how much
  transferable signal the network leaves unused.

**Post-hoc analysis: F2w16s**, the best inner number of the study, is defined as follows:
- F2 fusion with fresh-evidence tempering of 1/16.
- Its point forecast is 0.5 × the neural expected value + 0.5 × the registered ridge control.
  - The ridge (usage_abs, penalty 0.1) is fitted in closed form on each fit's own fit tools after training.
  - The weight is fixed, never tuned. The ridge input is causal and view-aware.

**Expected (zero-GPU, IT-025 on the identical networks):** 857.0 s. The networks trained by IT-027 are bit-identical
to IT-023's.

**Proxy result (IT-030-proxy-4af3b9b-1207-183646):** **857.0 s**, exactly as predicted.
- Run setup: A100, 5 folds, seed 0, inner0-3, 20/20 fits, 0.66 GPU-h.
- Integrity: tests green; leakage check ok; causality probe ok (max diff 0.0008 s).
- The neural part alone reproduces F2w16 (950.6 s), so the whole gain comes from the stacked readout.

| inner OOF, equal-tool | A1 ref (IT-002) | A0 (IT-000) | F2w16 (IT-023) | **F2w16s (IT-030)** |
|---|---|---|---|---|
| MAE (s) | 1004.9 | 926.4 | 950.6 | **857.0** |
| near-end MAE (s) | 1224.4 | 1041.7 | 999.4 | **826.9** |
| worst view, per-tool (s) | 1376.5 | 1230.0 | 1216.8 | **1103.1** |
| mean view MAE (s) | 1019.7 | 949.6 | 947.6 | **885.4** |
| objective J | 1245.7 | 1125.7 | 1173.3 | **1057.5** |
| skill vs elapsed life | 0.055 | 0.129 | 0.106 | **0.194** |
| tools beating elapsed | 6/10 | 7/10 | 5/10 | 7/10 |
| bias (s) | +253 | +111 | +182 | +142 |
| generalization ratio | 1.89 | 1.67 | 2.09 | 1.79 |
| NLL / 90% coverage | 8.53 / 0.870 | 8.40 / 0.886 | 8.48 / 0.892 | 8.48 / 0.892 |
| first-passage MAE (s) | 1409 | 1422 | 1449 | 1449 |

**Significance** (per-tool deltas; 95% tool-bootstrap CI; sign-flip p):
- **vs A1** (the proxy reference): −147.9 s, beyond the MDE of 105.6 s. Better on 7/10 tools; CI [−264, −22]; p 0.058.
- **vs A0** (the best registered model): −69.4 s, inside the MDE, about 1.9 seed sd. Better on 7/10 tools; CI [−150, +20]; p 0.17.
  - By the user's overnight rule (Q-018: significant only if ≤ 820.8 s) this is **not significant**, so no milestone
    full run and no outer-test read were made. A0 stays the confirmed model on the outer test.
- **vs F2w16** (same networks): −93.6 s. Better on 7/10 tools; CI [−193, −5].
- **Per tool vs A1:**
  - Improved: T1 −385, T5 −368, T2 −359, T3 −242, T4 −234, T9 −147, T7 −120.
  - Worse: T10 +55, T8 +128, T6 +193. The ridge pulls the long-lived tools down.
- NLL, coverage and first-passage are unchanged relative to F2w16 by construction: the stack changes only the point forecast.

**Independent review (reviews/RCA-IT-030-review.md): NEEDS_MORE.** The measurement and the code are sound.
- The numbers reproduce exactly.
- The scopes are identical.
- The ridge is fitted on fit tools only (20/20 fits) and is view-aware.
- Leakage and causality checks pass.
- The bag and refit paths are stacked consistently.

It was not accepted, for these reasons:
1. The user's significance bar (Q-018: ≤ 820.8 s) is not met.
2. The −148 s against A1 bundles three changes: tempering, F2 and the stack. The stack alone, paired against the same
   networks, gives −93.6 s: below the MDE, and −54 s without T1.
3. Half of the scored point now comes from a ridge that does not read the HMM filtered state. This is an invariant
   question for the user (Q-022), and it needs a DECISIONS.md entry before any registration.

**Decision (IT-030, inconclusive, code kept locally):**
- F2w16s is the best inner number, kept locally for reproducibility (4af3b9b; proof and review 9934b6b). After the
  user's decision Q-022 = B, it is a post-hoc analysis only, not a candidate model.
- A0 stays the published and outer-confirmed model.
- Notes on the table:
  - The worst-view row is the per occurrence × tool worst view, averaged. The worst equal-tool view mean is
    physical/subset/T at 960.3 s (F2w16: 1009.9 s).
  - First-passage MAE is 40 s (2.8%) worse than A1, inherited from F2w16 and within the 5% guardrail.
  - The stack shrinks forecasts toward the fit-tool life scale: T10 is under-predicted more (−963 → −1118 s), and T6
    and T8 are over-predicted more.

### 5.1 Changes from the baseline to F2w16s (cumulative, post-hoc; steps 1–3 keep the invariants, steps 5–6 do not under Q-022)

The invariants are: CT-HMM core, frozen encoders, causal label-free inputs, locked splits, scoring untouched.

| Step | Iteration | Change | Where | Why (evidence) | Inner MAE after the step |
|---|---|---|---|---|---|
| 0 | IT-000 | Registered baseline A1 (F1 fusion), reference for every proxy | – | – | 1004.9 s |
| 1 | IT-020 | **Fresh-evidence tempering** ω = 1/16: the log-emission of each event is scaled down before the HMM filter (VLT M5 E24) | wp09 HMM emission / options `evidence_temper` | H-016: untempered 16-d emissions saturated the stage posterior. Stage-time correlation 0.67 → 0.87, near-end −144 s, worst view −109 s | 989.7 s (A1w16) |
| 2 | IT-022 | **F2 reliability-aware fusion** (VLT M3 E10/E11): Path A is a reliability-gated modality attention; Path B a time-centric attention with fallback query and mask, reliability and count biases | wp09 fusion (arm "F2") | Fusion that can down-weight unreliable or stale modalities on unseen tools | 932.6 s (F2w16) |
| 3 | IT-023 | **Batch invariance of F2:** every per-event operation after the attention runs in fixed-size chunks, so forecasts on a prefix equal those on the full sequence | wp09 fusion | The causality probe must pass on every run (leak-free evaluation) | 950.6 s (F2w16, valid run) |
| 4 | IT-025 | **Zero-GPU stack probe:** blend the neural forecast with the tool-balanced ridge control fitted on the fit tools only | wp09/stack_probe.py | H-014/H-001: the ridge transfers better than the network, and the errors of the two are partly independent. The blend beat both parts on 4/4 saved fit sets | 854.9–868.8 s (probe) |
| 5 | IT-026 | **Stacked point forecast inside the model:** mean = 0.5 × neural expected value + 0.5 × ridge. The ridge is fitted in closed form after training, on the fit's own fit tools. It is causal and view-aware: force columns become unknown when a view hides the force reading. The weight is fixed in advance, never tuned | wp09/stack.py, train.py, reforecast.py, ensemble.py; configs `F2w16s` | Turns the probe into the scored forecast. The neural expected value and the ridge forecast are kept in every record | – |
| 6 | IT-027–30 | **Engineering so that every forecast path is stacked and saved correctly:** strict-JSON parameters (NaN stored as null, shapes kept); the bag unpacks the stacked point; the live refit carries its stack into the bag | wp09/stack.py, ensemble.py, train.py; tests | 3 bugs found by the new tests and by smoke runs before any GPU proxy | **857.0 s (IT-030 proxy, as predicted)** |

**What stayed the same:**
- The registered protocol and the registered architectures A0, A1, A1r and A2.
- Photos stay in the deployed forecast (Q-016).
- Scoring code, splits and encoders are untouched.

F2w16s lives in the unregistered `vlt_architectures` table. Under Q-022 = B it will not be registered or scored: the code stays in the repository (local commits 3617ff7 to 4af3b9b) only so the post-hoc analysis can be reproduced.

## 6. Future work: the planned VLT course (on the mixture-only models, A0 or F2w16; mainly for robustness)

**0. Bring the ridge's signal inside the model (follows from Q-022 = B).**
- The stack gained 94 s paired on the same networks: the usage signal the ridge uses transfers better than what the network learns from it (H-014).
- Admissible ways to use it keep the scored point coming from the filtered state:
  - the ridge's usage_abs features as an extra observation or covariate of the CT-HMM transition rates;
  - a head that reads the filtered state together with these covariates;
  - a ridge-like linear prior on the head's output layer.
- Each of these is one proxy against F2w16, judged with the usual rule and paired seeds.

**1. Milestone only for a mixture-only model that beats A0 by the MDE.**
- Inner OOF ≤ 820.8 s (user rule Q-018).
- Then register it with A0 in a new protocol version (Q-017 B) and run one milestone full run (about 65 fits, about
  3.5 GPU-h) with one counted outer-test read, reporting the per-tool difference against A0, paired.

**2. M3 remaining: text controls (RQ5).**
- Compare K-full, K-noforce, K-shuffled and K-null maintenance-log embeddings on the F2 fusion.
- This needs a pre-training log-embedding step (the stage caches are protected). A plan of at most 8 files exists.

**3. M4 robustness (E12/E13, RQ8–RQ9).**
- Content and status pathways, learnable missing tokens, reliability (fixed and learned), and structured outages.
- The missing-modality matrix over all seven modality subsets, plus a corruption benchmark.
- Caveat: modality dropout on A1 hurt in IT-009, so it must be re-tested on F2.
- Goal: lower the worst-view error, not the natural-view MAE.

**4. M5 HMM integration (E21–E28).**
- Tempering (E24) is done.
- Still open: the no-HMM head and neural-mixture variants, one vs three regimes, and the first passage. The
  first-passage forecast is still worse than elapsed life (H-003).

**5. M6 optimization:** AGE, CCL and full-to-partial distillation (E15–E20).

**6. M7 optional temporal enhancements:** statistics, FFT, causal history and Time-MoE. Low priority: H-015 (missing
trend information) was refuted.

**7. M8 advanced robustness and fine-tuning:** unfreezing encoders and LoRA. This needs a user decision to change
the frozen-encoder invariant.

**8. M9 final research evaluation:** nested grouped evaluation, robustness matrix, calibration, ablations and the
full report.

**Ideas beyond VLT, from this RCA:**
- **Cross-architecture ensembles:** about −40 s in zero-GPU checks.
- **Photo-as-privileged information:** −30 to −70 s, declined by the user (Q-016).
- **A stack weight chosen by nested CV inside each fit:** untested. The weight 0.5 was fixed in advance to avoid
  selection on validation.
- **Per-tool calibration (H-007)** and an RUL-aligned early-stopping objective (H-009).

**Data limit (H-017):** the lifetime variation between tools is mostly unobservable in the inputs. Large further gains
on unseen tools probably need new information, such as cutting conditions, workpiece or operator logs, or more
tools, rather than architecture changes.

## 7. Engineering lessons

- **Smoke before proxy.** The stacked architecture needed 4 fix iterations (IT-027 to IT-030), which surfaced three
  bugs:
  1. NaN in saved parameters, refused by the strict JSON writer. All 20 IT-027 fits crashed while saving (0.7 GPU-h
     lost).
  2. The ensemble packed a (forecast, ridge) pair into the forecast.
  3. The live refit model joined the bag unstacked.
- Bugs 2 and 3 affect only the refit and its bag, so a proxy would never have shown them, but they would have
  corrupted the final outer numbers.
- **Guards added:** a full end-to-end lifecycle test for the stacked architecture, and a CPU smoke run before every
  GPU proxy.
- **Batch invariance:** fixed-size chunking keeps forecasts identical between prefix and full sequences (IT-018,
  IT-023). The causality probe checks it on every run.

## 8. Caveats

- The proxy uses 1 seed. The MDE is 105.6 s and differences below it are not distinguishable from seed noise.
- Only 10 tools: per-tool results swing a lot, and an equal-tool mean over 10 tools is a coarse estimate.
- 857.0 s matched the IT-025 prediction because it is a recomputation on identical networks (batch invariance). It is
  not an independent replication: a second seed is still needed.
- The outer test was read only for the baseline (2 counted peeks, both for the same baseline run). Any later outer
  number needs a milestone full run.

## Files (CSV, in this folder)

| File | Content |
|---|---|
| `inner_runs_summary.csv` | One row per run × architecture: every inner metric (MAE, first-passage, skill, near-end, NLL, coverage, generalization ratio, J, worst view), scope and integrity |
| `inner_runs_views.csv` | MAE per outage view per run/architecture |
| `inner_runs_per_tool.csv` | Per-tool metrics per run/architecture |
| `iterations.csv` | All 31 iterations: hypothesis, prediction, decision, reasoning |
| `hypotheses.csv` | Root-cause board with status and evidence |
| `user_decisions.csv` | Every question asked and the user's answer |
| `baseline_outer_test_M001.csv` | Baseline outer-test MAE per arm and control (milestone M-001) |
| `stack_probe_IT025.csv` | Zero-GPU stack probe: neural only, ridge only, stacked, per fit set |
| `final_comparison_inner.csv` | A1, A0, F2w16, F2w16s side by side: every inner metric (slide table) |
| `final_comparison_per_tool.csv` | Per-tool MAE and elapsed-life MAE for the same four models (slide bar chart) |
