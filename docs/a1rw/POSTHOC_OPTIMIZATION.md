# CPU-only optimisation of A1rw: diagnosis, derivations and validation

Scope: improve the baseline A1rw forecasts (`IT-000-full-62330da-1208-074802`) without retraining and without a GPU,
using the evaluation metrics to find the defect, design the fix and check it. Code: `rca_analysis/a1rw_posthoc.py`
(corrections and selection) and `rca_analysis/a1rw_report.py` (metrics, intervals). Numbers: `posthoc.json` and
`metrics.json`. Full metric report: `A1RW_EVALUATION.md`.

## 1. What the metrics say is wrong

| symptom (outer test, raw A1rw) | metric | value |
|---|---|---|
| Late-life optimism | bias in the last 600 s; share overestimated | +658 s; 98% |
| Worse than the elapsed baseline near the end | skill in the last 600 s | −0.32 |
| Jitter between consecutive forecasts | mean \|ŷ_t − (ŷ_{t−1} − Δτ_t)\| | 431 s per pass (inner 445 s) |
| Error is mostly event-level noise, not tool-level bias | share of MSE from per-tool bias; lag-1 autocorrelation of error | 0.34; 0.40 |
| Under-covering intervals, worst late | 90% coverage overall; last 600 s | 79%; 55% |
| Relative error unbiased but imprecise early and mid life | MPE; MdAPE (first and middle third) | −1% / +6%; 24% / 31% |

The true RUL obeys an exact law between passes: y_t = y_{t−1} − Δτ_t. Raw A1rw does not respect it. Each forecast is
issued afresh from the current fused evidence and moves by about 430 s per pass more than the clock allows. That
noise is large relative to the 96 s pass spacing, and only partly correlated in time. A post-hoc correction should
therefore enforce the clock law and average out the event-level noise, without using any future or label
information.

## 2. The correction: a Kalman filter on the RUL clock (M3)

**State-space model.** For one tool, with state x_t = true RUL at pass t:

- transition: x_t = x_{t−1} − Δτ_t + w_t, with w_t ~ N(0, Q). Q absorbs label noise and changes in wear rate;
- observation: z_t = x_t + v_t, with v_t ~ N(0, R). z_t is the A1rw forecast, and v_t its forecast error.

**Recursion.** The Kalman filter gives:

- prior mean m_t = s_{t−1} − Δτ_t, prior variance P⁻_t = P_{t−1} + Q;
- gain K_t = P⁻_t / (P⁻_t + R);
- posterior s_t = m_t + K_t (z_t − m_t), P_t = (1 − K_t) P⁻_t.

The forecast is clipped at s_t ≥ 0, because RUL is non-negative.

**Steady state.** P converges to the fixed point of P = (P + Q) R / (P + Q + R). The gain becomes constant:

  α = K∞ = (−λ + √(λ² + 4λ)) / 2, with λ = Q/R, or equivalently λ = α² / (1 − α).

M3 is this steady-state filter: s_t = max(0, s_{t−1} − Δτ_t) + α (z_t − max(0, s_{t−1} − Δτ_t)), started at s_0 = z_0.
The fitted gains α = 0.05–0.2 (median 0.1) give λ ≈ 0.011, i.e. the forecast noise has about 9.5 times the standard
deviation of the per-pass process noise. That matches the jitter diagnosis: the forecasts are far noisier than the
true RUL path.

**Why it works (variance).** If v_t were white with variance R, the steady-state error variance of s_t would be
αR/(2 − α) when Q ≈ 0. For α = 0.1 that is 0.053 R: the noise standard deviation falls by a factor of about 4.4.
The observed errors are not white:
- lag-1 autocorrelation is 0.4;
- about 35% of the MSE is per-tool bias, which no filter can remove.

So the expected MAE gain is much smaller than 4.4×. The observed gain (outer −19%, inner −13%) is consistent with
removing most of the white component and none of the bias.

**Why it fixes late-life optimism (bias).** Near end of life the raw forecast saturates at a few hundred seconds,
where the training targets were sparse. The clock prior m_t = s_{t−1} − Δτ_t keeps falling linearly, and with a small
α the filter trusts it. The forecast follows the true RUL down, as the clock law demands: last-600 s bias goes from
+658 to +142 s and MAE from 661 to 228 s.

**What it costs (lag).** A constant-gain filter follows a step change in the observation with residual
(1 − α)^n after n passes. The half-life is ln 2 / −ln(1 − α), about 6.6 passes (~630 s) at α = 0.1. An early
under-forecast therefore persists: first-third bias goes from −181 to −380 s. That is the conservative direction
(early replacement, not failure), and it is the main remaining weakness. M9, which starts with a 1/(t+1) gain (a
diffuse prior), reduces the dependence on the first forecast, but inner LOTO does not prefer it (586 vs 575 s).

**Causality.** s_t uses z_1..z_t, the logged τ, and nothing else: no true lifetime, no label, no future event.
Deployment cost is one multiply-add per pass, with no retraining and no weights touched.

## 3. Alternatives tried and why they lose (inner leave-one-tool-out MAE)

| method | idea | inner LOTO s | outer s | why |
|---|---|---|---|---|
| M0 raw | – | 658 | 612 | – |
| M1 affine a·ŷ + b | global bias and scale fix | 704 | 625 | Error is not a global affine distortion. Per-fold (a, b) range from (0.55, +600) to (1.1, −150): over-fitted to the 8 inner tools. |
| M2 w·ŷ + (1−w)·elapsed | shrink to the fleet-life prior | 677 | 715 | The elapsed baseline is excellent for tools near the fleet mean (T2, T9: 66 and 85 s) and terrible otherwise (T5: 1,697 s), so w swings from 0.3 to 1.0 across folds. |
| **M3 RUL-clock filter** | **enforce y_t = y_{t−1} − Δτ and average the noise** | **575** | **497** | Targets the dominant error component (jitter) and the late optimism. |
| M7 Kalman with fleet-life prior | M3 plus prior N(L − τ_0, p0) | 607 | 617 | Imports M2's failure: the fleet prior is wrong for long- and short-lived tools. |
| M8 Kalman with model σ as R_t | heteroscedastic trust | 626 | 643 | The model's interval width barely ranks its errors (within-tool Spearman 0.16–0.26), so weighting by it adds noise. |
| M9 filter, diffuse start | M3 with gain max(α, 1/(t+1)) | 586 | 540 | Less sensitive to z_0, but averages the poor early forecasts for longer. |

**Selection protocol.**
- Parameters per outer fold k are fitted on fold k's inner OOF forecasts (8 tools, equal-tool MAE, grid search).
- The method is chosen by nested leave-one-tool-out inside the inner OOF: fit on 7 tools, score the 8th.
- The outer test is used only to confirm.
- **Grid resolution is part of the method.** A 0.01 α grid overfits the 7-tool fits (inner LOTO 590 s, outer 547 s),
  so inner LOTO itself selects the 0.05 grid. Both are reported.
- **Sensitivity.** One global α for every fold, with no fitting: every α in [0.04, 0.5] beats raw A1rw on both inner
  and outer data, with a broad optimum at α ≈ 0.1 (inner 557, outer 499 s). See `fig/alpha_sensitivity.svg`.

## 4. Generalisation evidence

| check | result |
|---|---|
| Inner LOTO (no outer data) | 658 → 575 s (−83 s; tool-level CI −149 to −19 s; 7/10 tools better) |
| Outer test (never used for fitting or selection) | 612 → 497 s (−115 s; 8/10 tools better) |
| Last 600 s, outer | 661 → 228 s; 10/10 tools better; CI −674 to −262 s |
| Parameter stability | α per fold 0.05, 0.15, 0.10, 0.20, 0.05 |
| Missing modalities | same α applied unchanged to all 88 outer outage views: mean MAE 652 → 532 s |
| vs elapsed baseline | whole life −222 s (CI −552 to +89; not established with 10 tools); last third −331 s (CI −561 to −113, 8/10 tools) |
| Where it hurts | fold 4 (tools T6, T7; whole life 469 → 562 s); first-third pessimism |

## 5. Intervals for the corrected forecast

The A1rw quantiles are moved with the point (×s_t/ŷ_t) to give a band [lo′, hi′] around s_t. It is then rescaled
about s_t: [s − c(s − lo′), s + c(hi′ − s)].

- **Global split conformal.** Per outer fold, c is the smallest value giving ≥ 90% equal-tool coverage on that fold's
  inner LOTO-corrected forecasts. The calibration data (inner) are disjoint from the assessment data (outer).
  Coverage is guaranteed only under exchangeability of tools, which ten tools cannot verify. Result (outer): 90%
  overall, but 73% in the last third and 65% in the last 600 s, because conformal guarantees marginal coverage only.
- **Mondrian conformal by predicted-RUL band** (0–600, 600–1500, > 1500 s; bands of s_t, never of the true y). One c
  per band and fold. This targets conditional coverage where decisions are made. Unfloored, it narrows the far bands
  (c < 1) and undercovers early (81% overall).
- **Floored Mondrian** (chosen): c_band = max(c_band, c_global), i.e. never narrower than the global scale. Outer:
  92% overall, 88% in the last third, 85% in the last 600 s; worst-tool coverage 67% against 60%. The interval score
  improves over raw A1rw at every stage: first third 4,472 → 4,271 s, overall 3,954 → 3,219 s, last third
  5,676 → 2,522 s, last 600 s 6,173 → 2,486 s.

## 6. Recommendations

1. **Deploy now:** A1rw → M3 filter (α = 0.1 global, or per-fold fitted) → floored Mondrian conformal intervals. CPU
   only, causal, about 5 lines of code.
2. **Next training-level fixes**, which the diagnosis motivates:
   - a clock-consistency penalty during training, ‖ŷ_t − (ŷ_{t−1} − Δτ)‖, to remove the jitter at source;
   - IT-002 joint fusion (photos are never fresh at forecast events; F1 never fires);
   - IT-003 physics-tied HMM stages, to fix the first-passage forecast (1,659 s).
3. **To validate beyond development evidence:** more tool lives (the CIs are about ±300 s with 10 tools), three or
   more seeds, and a prospective batch.
