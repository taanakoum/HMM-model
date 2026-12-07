# Label registration: wear-threshold RUL (framing A), censored survival (framing B), capped RUL (D)

**Registered:** 2026-12-07, in `rca_analysis/tool_lab`, before any score of the arms below was computed.

**Status:** a draft for the owner's review. It is a lab study only. The pipeline, its labels, the
evaluation keys and the scoring code are unchanged. Adopting it in WP09 needs the owner's decision and a
new entry in DECISIONS.md and EXPERIMENT_REGISTRY.yaml.

**Prior exposure, disclosed.** Before writing this I had seen the following:
- the current-label results of the lab (README follow-ups 1-3);
- a probe that used two wear thresholds:
  - Nonastreda at 70.6 µm on release-truncated data. That threshold was an artefact of the truncation
    and is not used here.
  - MATWI at 200 µm: lifetime CV 0.54, 5 of 13 sets censored, P skill -0.26 against elapsed time.
- wear-as-target results: Nonastreda R² 0.38, MATWI R² -0.62.

The thresholds below were fixed from label-only statistics and the project's earlier registration,
without using any model score.

## 1. Endpoint: first passage of measured flank wear through a fixed threshold W

**Wear observations**, expert-graded, in µm:
- **Nonastreda:** `raw/nonastreda/labels_reg.csv`, column `flank_wear`, one row per pass.
- **MATWI:** `extracted/matwi/labels.csv`, column `wear`.
  - Rows with `type` in {flank_wear, flank_wear+adhesion} are used.
  - Adhesion-only rows and rows with no type are excluded, because they do not grade flank wear.
  - Sensitivity check: all rows with a number.

**Exposure clock.** Cumulative cutting seconds, the same clock as the current labels.
- **Nonastreda:** the release stops each tool at its "dulled" declaration. Later passes are added from
  the release's own native source index, as cumulative `duration_s`.
  - The rebuilt clock must equal the release clock on every pass in the release (maximum error
    < 1e-9 s).
  - The force of each added pass must match its native hash.
- **MATWI:** the release already covers the whole recording.

**Crossing time.** The tool's wear readings are made monotone with isotonic regression against the
clock. The crossing time T_W is the first time the monotone curve reaches W, interpolated linearly
between passes.
- Sensitivity check: the first pass whose raw reading is >= W, without interpolation.
- If the curve never reaches W, the tool is right-censored at its last observed time C.

**Labels.**
- For an event at time tau < T_W: RUL = T_W - tau, with an event indicator of 1.
- For a censored tool: the residual is greater than C - tau, with an indicator of 0.

**Thresholds**, fixed on physical and label-only grounds:

| dataset | primary W | why | sensitivity grid |
|---|---:|---|---|
| Nonastreda | **110 µm** | The dataset's experts declared a tool "dulled" at a median flank wear of 111.6 µm over the 8 outer-training tools (65-119 µm), rounded down. | 90, 110, 130 µm |
| MATWI | **200 µm** | The wear target already registered in the project (RESULTS.md, archived diagnostics). | 150, 200, 250 µm |

Every threshold in the grid is reported. No threshold is chosen after scoring.

## 2. Scope, splits and integrity

- **Scope.** Outer fold 0 source tools, the four inner rotations, inner validation tools only. Nothing
  outside fold 0's source tools is read: Nonastreda T3 and T5, and the MATWI outer-test sets, are
  excluded.
- **Fitting scope.** Every fitted object sees training tools only: the wear estimator and its
  calibration, the degradation prior, the time transform, the survival model, the penalties, the cap,
  and the RULix calibration.
- **Validation tools.**
  - Their wear readings are never inputs to the label-free arms.
  - The inspection-informed arm A-meas uses the tool's own past readings only (the past is
    inspectable). It is reported separately.
- **Causality.** A forecast at pass t uses inputs from passes <= t only.

## 3. Arms

| arm | framing | what it predicts | uses |
|---|---|---|---|
| `KM-elapsed` | control | Kaplan-Meier median training lifetime minus tau | training lifetimes, censoring-aware |
| `constant` | control | the mean RUL of the uncensored training tools | |
| `P-direct` | current practice, new label | a tool-balanced ridge on the P design, regressed on the wear-threshold RUL | uncensored training tools |
| **`A-est`** (primary A) | A | Wear-state estimation and first passage: a ridge wear estimator on the P design, de-attenuated on the training tools' leave-one-tool-out estimates. Bayesian linear degradation in transformed time Lambda = tau^c (c and the prior from the training tools' measured wear), updated online with the tool's own **estimated** wear. Inverse-Gaussian first-passage draws give the median and the 10-90 % interval. | label-free inputs |
| `A-meas` | A, inspection-informed | the same, updated with the tool's own past **measured** wear | past inspections |
| **`B-weibull`** (primary B) | B | A ridge-penalised Weibull AFT on residual life with right-censoring. Covariates: tau and 8 bank principal components fitted on the training tools. Tool-balanced weights; penalty tuned on the tuning tools by censored NLL. Median and 10-90 % interval. | all training tools, censored ones included |
| `RULix` | external baseline | zero training, calibrated on the uncensored training tools | |
| `D-capped` | D | P-direct trained on min(RUL, cap), with cap = 0.5 x the KM median training lifetime | |

A-est is fitted once and answers every W in the grid without refitting. P-direct, B and D are refitted
for each W.

## 4. Metrics, per dataset and per W; nothing is pooled across datasets

1. **Equal-tool MAE (s)** of the median, over uncensored validation tools. Also reported by life
   third (early, mid, late), from tau / T_W.
2. **Skill against KM-elapsed:** 1 - MAE / MAE_KM-elapsed.
3. **Censored hinge (s):** the mean of max(0, (C - tau) - prediction) over the censored validation
   tools' events.
4. **Cross-tool C-index at matched operation index.** Pairs are formed from different validation
   tools at the same operation number.
   - A pair is comparable when the shorter observed residual is an event.
   - The pair is concordant when that tool's predicted residual is also shorter.
   - This measures whether the model ranks which tool will last longer, which is the offset question.
5. **80 % interval coverage** (q10-q90) on uncensored events. For censored events, "not contradicted"
   means q90 >= C - tau. Only arms with intervals report this: A, B and RULix.
6. **Wear-state estimation:** equal-tool MAE in µm and pooled R² of the wear estimator on validation
   tools, against constant wear.
7. **For D only:** the capped MAE, MAE(min(pred, cap), min(y, cap)), next to the uncapped MAE, plus the
   early-third uncapped MAE of D-capped against P-direct. D is also scored on the current labels.

Paired bootstrap intervals over tools use 1,000 resamples, seed 0, and are descriptive.

## 5. Decision rules, fixed now

- **A is a viable framing on a dataset** if both conditions hold at the primary W:
  1. A-est beats KM-elapsed in equal-tool MAE, with a paired interval excluding 0;
  2. its cross-tool C-index is > 0.5.
  - Otherwise A is reported as not yet better than the control on that dataset.
- **B adds value on MATWI** if, at the primary W, B-weibull's censored hinge is lower than P-direct's
  and its C-index is higher. Censoring matters on MATWI: 5 of 13 sets are censored at 200 µm.
- **D's concern is confirmed** if D-capped's uncapped early-third MAE is higher than P-direct's while
  its capped MAE is lower.
- **Threshold-agnosticism**, descriptive: the spread of A-est's skill across the grid, against
  P-direct refitted for each W.

## 7. Results (2026-12-07; full tables in results/FRAMING_REPORT.md)

**Data checks that held:**
- The Nonastreda clock was continued past dulling under the contiguity rule (0 mismatches on 267
  release pairs).
- All added passes match their native hashes.
- Release rows are unchanged.

**Bug found by the checks and fixed before these results:** extended event IDs were truncated
(`T6R10B1/en`), which dropped later wear readings and falsely censored T6 and T8. There is now a
regression test.

**Implementation issues on this machine:** scipy's compiled L-BFGS-B fails silently here, so framing B
uses BFGS. Its gradient was checked (relative error 4e-6) and parameter recovery under 50 % censoring
was tested.

### Primary thresholds, equal-tool MAE in seconds

| | KM-elapsed | constant | P-direct | **A-est** | A-meas | **B-weibull** | RULix | D-capped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Nonastreda, W = 110 µm (0 censored) | 724 | 1,067 | 763 | 888 | **379** | 802 | 674 | 925 |
| MATWI, W = 200 µm (5 of 13 censored) | 2,738 | **1,283** | 2,145 | 21,386 | 2,855 | 2,039 | 1,663 | 1,602 |

### Decisions under section 5

| rule | Nonastreda | MATWI |
|---|---|---|
| A viable (A-est beats KM with an interval excluding 0, and C > 0.5) | **No.** +163 [-98, +394], C 0.27 | **No.** The precondition fails: the wear estimator is anti-correlated across tools (de-attenuation beta < 0 in 3 of 4 rotations; wear R² -0.34), so A-est is invalid |
| B adds value on MATWI (hinge lower and C higher than P-direct) | not applicable (no censoring) | **Formally met:** hinge 997 against 1,487, C 0.43 against 0.41. But C < 0.5 means the ranking is still worse than chance, and B becomes unstable at W = 250 µm (8 of 13 censored, 29,837 s) |
| D concern confirmed (capped MAE lower and early-third MAE higher than P-direct) | **Not as written.** D's capped MAE (338) is not lower than P-direct's (297), but D doubles early-life error (1,562 against 808) | **Not confirmed.** Capping acts as regularisation: uncapped 1,602 against 2,145, early third 1,745 against 2,230 |

### Descriptive results

- **Inspection-informed A (A-meas) on Nonastreda** beats KM at every threshold:
  - 90 µm: -255 [-406, -68];
  - 110 µm: -345 [-521, -146];
  - 130 µm: -194 [-425, +35].
  - Its C-index is 0.68-0.74, the only arm that ranks tools above chance.
  - Its intervals are overconfident: 46-58 % coverage at an 80 % target.
- **Wear-state estimation, label-free from force.**
  - Nonastreda: 17.5 µm MAE, R² 0.65 on unseen tools, against 30.7 µm for constant.
  - MATWI: it fails (R² -0.34).
- **The endpoint definition matters on Nonastreda.** The wear-threshold lifetime CV is 0.17 at 110 µm,
  against 0.25 for the dulled declaration. The KM control error drops to 724 s. This corrects README
  follow-up 3, whose probe ran on release-truncated data.
  - On MATWI the CV grows: 0.55 at 200 µm, against 0.45 for the end of recording.
- **Sensitivity.**
  - Raw first-crossing instead of isotonic interpolation moves the endpoint by 263 s on Nonastreda
    (single noisy readings trigger early crossings) and by 54 s on MATWI. The smoothing rule matters
    and must be stated.
  - MATWI with all wear types: endpoint shift 29 s, the same censored sets.
- **D's reporting hazard.** For the same model, the capped metric is 1.4-2.7x smaller than the uncapped
  MAE. Reporting only the capped metric would overstate accuracy.
- **RULix on the current labels.**
  - MATWI: 1,498 s, the first arm below constant (1,629 s), though not significantly (-131
    [-314, +64]).
  - Nonastreda: 987 s, worse than P (832 s).

## 8. Is this framing still the project, and can it generalise?

**The objective is unchanged.**
- The quantity is still RUL in cutting seconds on unseen tools.
- The failure event is still the absorbing state reached by first passage.
- The label stops being a declared event and becomes a measured, parameterised criterion: first
  passage of flank wear through W.
- The CT-HMM's forward-only stages and absorbing failure map directly onto "wear state; failure =
  wear >= W". This framing gives the hidden state a physical anchor without replacing the model.

**The evidence assigns roles to the modalities.**
- Force estimates the current wear state on unseen Nonastreda tools (R² 0.65).
- Inspections that measure wear make first-passage RUL much more accurate (A-meas, C 0.74).
- That is a testable case for the image modality: photos are the inspection channel. If DINOv2
  features estimate wear well, A-est moves toward A-meas.
- This sharpens the multimodal hypothesis instead of abandoning it.

**Generalisability, within what was measured:**
- **Threshold-agnostic.** One A fit answers every W. A-meas skill against KM stays at +0.30 to +0.48
  across 90-130 µm. P-direct, refitted for each W, varies from -0.05 to -0.32.
- **Dataset-agnostic code.** The same code runs on both datasets with no per-dataset tuning.
- **Diagnosable failure.** Where the wear-estimation precondition fails (MATWI), the failure shows up
  explicitly (beta < 0, wear R² < 0) instead of degrading silently.
- **Domain-agnostic definition.** The definition (a measured degradation indicator, a threshold, first
  passage) is the standard statistical RUL formulation:
  - Wiener and random-drift degradation models (Si et al., EJOR 2011);
  - battery capacity at 80 %;
  - bearing vibration thresholds;
  - C-MAPSS health indices.

**Why it is a precursor to a foundation model.** The framing splits the problem into three parts:
1. a health/wear-state encoder, shareable across assets and trainable on any data with degradation
   readings, including self-supervised and synthetic data;
2. degradation dynamics: a population prior plus a per-asset Bayesian update from that asset's own
   observations, which gives few-shot adaptation without RUL labels;
3. a threshold-conditional first-passage head that encodes the user's failure criterion.

This is the decomposition RULix uses. RULix pretrains on synthetic data only, and is the first arm to
go below constant on MATWI here, with zero training. The CT-HMM is its discrete-state analogue.

**What is not yet shown:**
- **Label-free A does not beat the control.** The gap between A-est and A-meas comes from
  wear-estimation error (17.5 µm) and overconfident intervals: the diffusion was estimated at 0, and
  the model assumes iid estimate noise with no tool-level bias.
- **Concrete next steps, each to be registered separately:**
  1. an image-based wear estimator;
  2. a tool-bias term in the estimate-noise model;
  3. a guard that falls back to the population prior when the wear estimator's leave-one-tool-out R²
     is <= 0. That guard was not registered here, so MATWI is reported as a failure.

## 9. Registered addendum (2026-12-07, before any score): can the photos replace measured wear?

**Question.** Inspection-informed A (A-meas) was strong on Nonastreda, so the deciding question is
whether the image modality can estimate wear well enough for label-free A to approach it.

**Data.** Nonastreda only, the same 8 outer-training tools, rotations, W grid, KM control and metrics as
sections 3-5.

**Image features.** The project's own image summary, `wp02.data.roi_summary`, applied to
`raw/nonastreda/tool/<rid>.jpg`:
- a 4 x 4 grey grid of the default region of interest, the intensity standard deviation, and two
  gradient means (19 values);
- the photo of pass i is taken after pass i, before any further cutting, so it is causal on the
  cutting-seconds clock.

DINOv2, the pipeline's image encoder, is not installed in p14-lab, so it is not part of this addendum.

**Wear estimators**, each with the same tool-balanced ridge, tuning rule and de-attenuation:
- `P`: force (usage + bank), as in A-est;
- `I`: usage + image summary;
- `PI`: usage + bank + image summary.

**Arms.**
- `A-est` (P), `A-img` (I) and `A-fi` (PI);
- the reference points are KM-elapsed and A-meas.

**Rule.** The photos close the gap if `A-img` or `A-fi` beats KM-elapsed at W = 110 µm, with a paired
interval excluding 0 and C > 0.5. Wear-estimation R² is also reported per estimator.

**Label check.** The lifetime CV of the "first dulled" endpoint, of a smoothed endpoint (the first pass
from which 2 of the next 3 images are labelled dulled) and of the 110 µm wear endpoint. Descriptive.

### Result of addendum 9 (same day; results/IMAGE_WEAR_REPORT.md)

**The rule is not met. The photos do not close the gap.**

**Wear estimation:**
- force: R² 0.65, 17.5 µm;
- photo summary: R² 0.60, 18.4 µm;
- both: R² 0.63, 17.9 µm.

**Label-free first passage at 110 µm**, against KM-elapsed:
- A-est 888 s: +163 [-98, +394];
- A-img 988 s: +263 [-64, +617];
- A-fi 971 s: +247 [+66, +435].

None beats the control. A-meas reaches 379 s.

**Label check (lifetime CV):** first dulled 0.25; smoothed dulled 0.26; wear at 110 µm 0.17. Smoothing
the stage label does not help, and the wear endpoint does.

**Post-hoc diagnostics** (not in the registration; descriptive). Measured wear was perturbed at 110 µm:
- With iid noise per reading of 5-20 µm, A still beats KM by -335 to -267 s.
- With a constant bias per tool, A's advantage shrinks to -260 s at 5 µm and -176 s at 10 µm, and
  disappears at 15 µm (-94 [-267, +95]).
- The force and photo estimators have a mean |per-tool bias| of 13.6-14.6 µm (SD 15-16 µm), at the
  breaking point.
- Anchoring each tool with its first 1 or 3 measured readings does not remove that bias (14-21 µm
  remain). The error drifts over life, so it is not a fixed offset.

**What label-free A needs:** a wear estimate that tracks each tool's trajectory with less than about
10 µm of tool-level error.

## 10. Registered addendum (2026-12-07, before any score): DINOv2 wear measurement and the Nonastreda label set

### 10.1 DINOv2 as the wear sensor

**Encoder and preprocessing.** The pipeline's own, unchanged:
- the pinned `facebook/dinov2-small` revision `ed25f3a3…`, checksum-verified through
  `wp09.paths.hub_snapshot("image")`;
- `wp04.encoders.image_transform` with no ROI: the centre square crop the pipeline uses for Nonastreda,
  resized to 256 and centre-cropped to 224, with ImageNet normalisation;
- `wp04.encoders.spatial_pool`: CLS plus 8 spatial pools, giving 9 x 384 values.

**Images.** `raw/nonastreda/tool/<rid>.jpg`. Each file's SHA-256 must equal the release's native
`image_hash`.

**Wear estimators**, with the same ridge, tuning rule and de-attenuation as addendum 9, and the dual
solver because p > n:
- `D9` (primary): usage + the 3,456 DINOv2 values;
- `D1` (secondary): usage + the CLS token (384).

**Arms.** `A-dino` (D9) and `A-dino-cls` (D1), with KM-elapsed and A-meas as references, at W in
{90, 110, 130} µm.

**Rule.** DINOv2 closes the gap if `A-dino` beats KM-elapsed at 110 µm, with a paired interval excluding
0 and C > 0.5. Also reported: wear R², mean |per-tool bias|, and within-tool SD. Addendum 9 put the
bar near a tool-level bias below about 10 µm.

### 10.2 Choosing the smoothing of wear readings (labels only, no model scores)

Endpoints depend on how the noisy readings are smoothed: raw first-crossing against isotonic moves
them by 263 s on Nonastreda.

**Candidates:**
- `iso`: isotonic regression, the current choice;
- `iso-med3`: isotonic regression on a 3-point running median, which removes isolated spikes;
- `power`: a per-tool monotone fit w = a + b (tau / 1000 s)^c, with b >= 0 and c in {0.5, 0.75, 1,
  1.5, 2} chosen by least squares.

**Criterion: label reliability.** For each method:
- delete 20 % of a tool's readings at random, 200 times, with seed 0;
- recompute T_110 each time;
- take the per-tool standard deviation of T_110, and the median of that SD across the 8 outer-training
  tools.

The method with the smallest median SD is chosen. A tie within 10 % keeps `iso`. Also reported: the
mean absolute endpoint difference between methods.

### 10.3 The label set: `artifacts/tool_lab/labels/nonastreda-wear-v1/`

**Coverage.** All 10 Nonastreda tools, because a label set must cover the outer-test tools for later
scoring. Only labels and the clock are computed for T3 and T5. No model is fitted or scored on them.

**Schema.** That of the release's `targets.json`:
- `landmarks`: event_id, target_kind `time_to_wear_threshold`, endpoint_rule, clock_version, rul_s,
  rul_valid;
- `tails`: endpoint_s, endpoint_kind exact or censored, the threshold, and the wear at the endpoint;
- additions: the endpoint's subsampling SD (label uncertainty), the per-pass measured and smoothed wear,
  every grid threshold, and the post-dulling passes with their continued clock.

**Clock.** The release's non-gap clock, continued with native durations over the run/block-contiguous
continuation (section 1).

### 10.4 Verification (each must pass, and the results are written to the label set's VERIFY.json)

1. **Clock.** Every release pass-end event in the label set carries the release's tau, exactly.
   Continued steps equal native durations, and the continuation stops at the first gap.
2. **Reproduction.** For the 8 outer-training tools, endpoints from the label builder (written without
   lab imports apart from the pure functions isotonic and crossing) equal the lab study's endpoints to
   within 1e-9 s.
3. **Invariants.**
   - rul_s = endpoint - tau, greater than 0, strictly decreasing within a tool, with step = clock step;
   - no NaN;
   - the smoothed wear is monotone;
   - the endpoint lies inside the observed wear span or is marked censored;
   - event_ids are unique and match the release's format.
4. **Determinism.** Two builds give byte-identical files (same SHA-256).
5. **Independent re-derivation.** A second, separately written implementation computes the endpoints
   with a hand-written pool-adjacent-violators algorithm instead of sklearn, and must agree to within
   1e-6 s.
6. **Property tests (Hypothesis).**
   - crossing time is monotone in W;
   - adding readings after the endpoint never changes it;
   - a tool with readings below W is censored at its last time;
   - rul_s is invariant to reordering the input rows.
7. **Comparison with the current labels**, per tool: the endpoint shift from first dulled to the wear
   endpoint, and the wear at the current endpoint. Descriptive.

### Result of addendum 10 (same day)

**10.1 DINOv2. The rule is not met.**
- All 412 photo hashes match the release, and the encoder checksums pass.
- Wear estimation:
  - full pooled tokens (D9): R² 0.39, 23.4 µm, mean |tool bias| 14.0 µm;
  - CLS (D1): R² 0.56, 18.9 µm, 12.3 µm.
- At 110 µm against KM:
  - A-dino 1,171 s: +447 [+138, +785];
  - A-dino-cls 1,019 s: +295 [+31, +577].
- Frozen DINOv2 is no better a wear sensor than force or the photo summary.

**10.2 Smoothing.** The registered reliability criterion chose `power`: median subsampling SD 35.6 s,
against 93.5 s for `iso` and 95.3 s for `iso-med3`. Measured trade-offs, reported and not used to
override the rule:
- local bias at the crossing: 4.2 µm for power against 0.1 µm for isotonic;
- endpoint differences from isotonic of up to 351 s;
- sensitivity to readings after W: 82 s on average if the tool had been stopped 30 µm past W.

The isotonic endpoint is stored beside the power endpoint.

**Two corrections to the registration, made while writing the property tests:**
- "Adding readings after the endpoint never changes it" holds only for isotonic smoothing, with later
  readings at or above the fit. For the power fit it is false. A counterexample is a test, and the
  real-data dependence is in VERIFY.json.
- "Censored if no reading reaches W" is now enforced explicitly in the builder, because a smooth fit
  could extrapolate past W.

**10.3 and 10.4: the label set** `artifacts/tool_lab/labels/nonastreda-wear-v1/` is built. Every
verification passes; see VERIFY.json and LABEL_CARD.md.

**Effect on forecasting (labels_eval).** On the power endpoints:
- KM 609 s;
- direct ridge 742 s;
- A-est 844 s;
- A-meas 363 s (-246 [-454, -33] against KM, C 0.73).

On the isotonic endpoints, the arms reproduce section 7 exactly.

## 6. Known limitations, stated in advance

- With 8 and 13 tools, the intervals are wide and every claim is about the probe level, not WP09.
- Expert wear grading is noisy, and isotonic smoothing hides reading noise.
- MATWI Set17 holds two inserts, and the 5 MATWI sets censored at 200 µm reduce the uncensored base.
- RULix assumes constant load and equal steps.
- The added Nonastreda passes after dulling are verified against the release's own index, but they are
  outside the reviewed WP01 release. Adopting them in WP09 needs a release extension, not a lab file.
