# Zero-GPU error decomposition of the WP09 model (2026-12-06, after IT-019)

Data: inner OOF forecasts of IT-002-replay-5539e71-1206-104101 (A1) and IT-000-full-9f9e2a4-1206-002730 (A0),
seed 0, 5 folds x 4 inner splits, physical/natural view. Labels are those of inner validation tools only, so no outer
test exposure. Scripts were scratch analyses on the saved fit JSONs; the method is reproducible from this note.

## D1. Per-tool lifetime offset (regression to the mean training life)
- **Bias tracks lifetime.** Equal-tool MAE A1 1005 s, A0 926 s. Mean |per-tool bias| is 766 s (A1) and 723 s (A0).
  Removing each tool's constant bias leaves 594 s (A1) and 566 s (A0), so about 40% of the MAE is a per-tool offset.
  Short-lived tools are over-predicted (T5, life 1538 s: +1572; T3: +977; T6: +1315) and long-lived tools
  under-predicted (T7, life 4543 s: −877; T10, 5121 s: −713). The model predicts roughly the mean training life
  (about 3300 s) for every tool.
- **Lifetimes:** mean 3267 s, sd 1192 s, CV 0.36, range 1538–5121 s.
- **Within-tool slope of prediction on truth:** 0.38 (A1) and 0.46 (A0); ideal is 1. Predictions are too flat.

## D2. Forecasts freeze once the stage posterior saturates
- The filtered stage posterior reaches the last stage at about 45% of life on some tools (T7 at tau 2006 s of
  4543 s). From then on the neural mean stays at about 1000 s and the first-passage mean at 117 s for 2000 s of
  cutting.
- **Life-fraction bins (A1, equal-tool):**
  - neural-mean bias: −394 / +81 / +491 / +1140 s;
  - first-passage bias: −2395 / −1672 / −958 / −143 s. The passage is roughly constant at a few hundred seconds and
    is accurate only near the end because the truth is small there.
- **Same family as H-011 and H-003.**

## D3. Emission dominance (mechanism candidate for D2 and H-011)
- **Untempered 16-dimensional emission.** The Gaussian emission over the 16-dimensional observation
  (wp03/model.py:18, 207-209) enters the filter at full strength at every fresh event (wp03/core.py:187-190). Fresh-
  evidence tempering (VLT spec §21.3) is not implemented.
- **The posterior flips.** It "revives" stages whose mass had rounded to zero; T2 goes from [0,0,1,0] at tau 1979 s
  to [0.99,0,0.01,0] at tau 2751 s. The filter is mathematically forward-only (no floor or leak), so only an extreme
  likelihood ratio can do that.
- **Mixed loss scales.** The obs term is a per-event mean over the sequence, while the endpoint term is one scalar per
  tool (wp06/model.py:254-262).

## D4. Forecast stacking cannot fix it
Leave-one-tool-out linear stacking of the neural mean, first passage, elapsed life and stage posterior, within each
outer fold's OOF pool, gave 936–1072 s (A1) and 953–1163 s (A0). There is no reliable gain over the model's own mean.

## D5. Is a tool's total life predictable from its early passes? (data vs architecture)
Leave-one-tool-out over the 10 lifetimes, with feature selection inside each training set, and a permutation null
that shuffles lifetimes and reruns the whole procedure. Mean-life baseline: 1117 s.

| features of the first k force passes | k=3 | k=4 | k=5 | k=6 | k=8 |
|---|---|---|---|---|---|
| levels only, top-1 | 951 (p .20) | 1009 (p .21) | 1223 (p .39) | 1420 (p .78) | 1143 (p .40) |
| levels only, top-3 | 1049 (p .23) | 957 (p .17) | 1036 (p .22) | 1326 (p .54) | 1165 (p .38) |
| levels + early rates, top-1 | 969 (p .28) | | 538 (p .016) | | 838 (p .13) |
| levels + early rates, top-3 | 563 (p .016) | | 864 (p .10) | | 958 (p .20) |

**Reading:** early force levels carry no lifetime information. Early rates of change carry a suggestive but unstable
signal: 2 of 6 settings reach p = 0.016, which is not significant after correcting for 6 settings with n = 10. The
lifetime offset is therefore mainly a data limit (5 training lifetimes per inner fit, CV 0.36), plus a weak wear-rate
signal that the model cannot learn from 5 tools without strong structure.

## D6. Can causal force wear-rate covariates fix the offset? (offline simulation of a frailty or proportional-hazards fix)
- **Setup:** per event, the shrunken cumulative OLS slope (per 1000 s) and level change of the 6 key force descriptors
  (log RMS and log q95 per axis), using only readings so far. A tool-balanced ridge on log total life, then
  RUL = predicted life − τ, leave-one-tool-out.
- **Result:** 997–1116 s over penalties 0.1/1/10 and shrinkage n0 0/3/8, against elapsed life with the geometric-mean
  life at 1014 s. No gain, so the D5 hits were not robust. The force signals carry no learnable lifetime information.

## D7. Hand-built image wear features (C2F-style encoding instead of frozen DINOv2)
- **Image views are uninformative now.** Image-only views score 1046 s, about elapsed life (1063 s), and adding images
  to force worsens the MAE (F 941 → FI 985 → FIT 1005 s; IT-002 view_mae). Frozen DINOv2 embeddings carry no usable
  wear signal (H-005).
- **Wear is visible.** One photo per pass end (event id = file name). A new edge is a thin bright line. Wear shows as a
  brown deposit band (T7, T9) or a chipped, bluish rough edge (T1, larger camera format).
- **Prototype features:**
  - edge line from a local-texture transition;
  - roughness = mean |edge − median-smoothed edge|;
  - chip fraction;
  - band chroma shift and brightness relative to the tool interior;
  - band texture ratio.
- **Within tools:** the band chroma shift rises in long-lived tools (T7 1.9→5.9, T9 1.0→6.9, T10 1.7→4.8, T3 2.1→8.8).
  Roughness rises on T7, T9 and T10.
- **Offline RUL test** (causal EWMA of change since the tool's first photo, plus τ, tool-balanced ridge, LOTO over 10
  tools; elapsed baseline 1042 s): chroma 967–1006 s, roughness 988–1040, roughness + chroma 1012–1094, all five
  1121–1422 (overfits). The gain is modest (best −75 s) and not decisive: wear at failure differs between tools, so
  the wear-to-RUL map does not transfer across 9 training tools.
- **Conclusion so far:** the lifetime offset is mainly a data limit with the available signals. Image wear features are
  the most physical candidate input; worth integrating only if a better wear measure (calibrated wear-land width)
  beats elapsed life clearly offline.
