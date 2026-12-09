# Root-cause analysis: why A1rw stays close to the elapsed-life control (2026-12-09)

Ledger hypothesis H-006 (status: supported; an intervention is still needed to confirm it). Sources: inner out-of-fold
fits of `IT-000-full-62330da-1208-074802` and the IT-003 proxy runs, published per-tool metrics
`docs/a1rw/metrics.json`, and wear labels (`configs/wp09.json` wear_auxiliary). Outer-test refit files were not opened
for this analysis.

## 1. Main cause: the model cannot tell fast-wearing tools from slow ones

The forecasts behave as if every tool had roughly the fleet-average life.

| evidence (A1rw) | value | meaning |
|---|---|---|
| spread of implied life (τ + forecast) in the first half of life, inner | sd 430 s vs true 841 s | half the real spread |
| correlation of implied life with true life, inner | +0.33 (A1rwC +0.38) | little discrimination |
| slope of forecast on true RUL, inner | 0.62 (A1rwC 0.54) | compression toward mid-life |
| per-tool bias share of MSE, inner | 49% | error is mostly a per-tool offset |
| outer per-tool bias vs true life | corr −0.97, slope −0.57 (A1rw+M3: −0.86) | bias is almost a linear function of life |

Per tool, outer: the shortest tools are forecast too long and the longest too short.

| tool | true life (s) | A1rw outer bias (s) |
|---|---|---|
| T5 | 2339 | +987 |
| T3 | 2831 | +554 |
| T1 | 2947 | +426 |
| T4 | 3600 | +11 |
| T9 | 3662 | +137 |
| T2 | 3813 | −255 |
| T8 | 4010 | −59 |
| T6 | 4421 | −375 |
| T7 | 4522 | −457 |
| T10 | 5312 | −739 |

All the reported symptoms follow from this one cause:
- **Late optimism**: short-lived tools are forecast as average.
- **Early life no better than elapsed**: the forecast starts near fleet life.
- **Large per-tool bias**: 49% of the error.
- **Wide confidence intervals**: a few extreme tools dominate.
- **Fold-4 instability**: inner MAE 882 s against 575–614 s on the other folds, because fold 4's held-out inner tools
  include the extremes T5 and T10.

## 2. The information exists: wear rate predicts life

| test (labels only) | result |
|---|---|
| correlation of measured wear rate over the first 1000 / 1500 / 2000 s with life | −0.73 / −0.77 / −0.84 |
| causal two-parameter model: life from the wear rate measured so far, fitted leave-one-tool-out | equal-tool MAE **495 s** (A1rw 612, A1rw+M3 497, elapsed 700) |
| same model, last third of life | 326 s (elapsed 610) |
| same model, bias in the last 600 s | **+31 s** (A1rw inner +616) |

## 3. Why the model misses it: wear is read too noisily

| per-reading wear noise added to the measured wear | MAE of the wear-rate model | last third | bias, last 600 s |
|---|---|---|---|
| 0 µm | 497 | 326 | +31 |
| 5 µm | 534 | 365 | +43 |
| 10 µm | 612 (= A1rw) | 431 | +80 |
| 20 µm | 712 (≈ elapsed) | 548 | +163 |
| 30 µm | 735 | 629 | +222 |

The model's own wear readout is in this noisy range:
- the A1rw wear head errs by 18–26 µm, even on its training tools;
- the LoRA wear sensor errs by 17–61 µm on held-out tools, with biases up to 58 µm.

A constant per-tool offset doesn't hurt a rate estimate; per-reading noise does. Early in life, wear grows by only
15–80 µm over the first 1500 s, so a 20 µm readout cannot separate the tools.

## 4. Secondary causes (real, but smaller)

| issue | evidence | effect |
|---|---|---|
| Forecast jitter | consecutive forecasts move 431–445 s per pass against the clock; lag-1 error autocorrelation 0.42 | removed after training by the M3 clock filter (612 → 497 s outer) |
| F1 cross-modal fusion never fires | the maintenance-log text (since IT-006) is still marked as derived from the force reading, so force + text count as one source: 0 of 521 events | unknown; carry mode turns it on (A1rwC: 520 of 521), but that variant is unstable on fold 4 |
| Photos never fresh at forecast events | photos are taken each pass end (median 97 s apart) and released after that pass's forecast | carry-forward helps mid-life (−72 s inner, 8 of 10 tools better) but makes late life more optimistic |
| HMM stages are not tied to wear | the label endpoint is each tool's own crossing of 110 µm (label set v1), so wear-defined stages with failure at 110 µm are physically consistent | the earlier proof of concept anchored stages to the wear at the end of recording (124–334 µm), which is not the label endpoint: its negative result (910 s or worse) does not apply, and the correct anchor is untested |
| HMM stuck in stage 1 | only fold 3 (T6, T7), average error | not causal |
| Raw uncertainty doesn't rank errors | within-tool Spearman 0.16 | fixed for coverage by conformal intervals (outer 92%) |
| Only 10 tools | tool-bootstrap CIs span ±300 s | limits what can be proven |

## 5. What this implies

The lever is better wear-rate estimation from the model's inputs, integrated over each tool's history, not more
post-processing. Candidates for IT-004 and later:
1. Train the wear readout on **wear increments**, the rate, not only the wear level, with temporal smoothing across
   passes.
2. Give the RUL head an explicit **rate feature**: the slope of the model's own wear estimates over its history.
3. Fix F1 firing for maintenance-log text (independent source).
4. Age-aware carry-forward of photos, which mainly matters at inspection gaps.

## 6. Assessment of the owner's proposals (2026-12-09, evening)

| proposal | evidence | verdict |
|---|---|---|
| Endpoint = each tool's last "dulled" measurement (end of recording) | Early wear rate predicts the end-of-recording life poorly (corr −0.35 at 1000–2000 s) but the 110 µm crossing well (−0.73 to −0.84). End-of-recording wear ranges 124–334 µm: it marks when cutting stopped, not a physical state. The current endpoint is already per tool: each tool's own time of crossing 110 µm, with label SD 26–57 s. Only the wear level (110 µm) is a fleet median; the experts' own "dulled" calls sit at 109–121 µm for 8 of 10 tools. | keep the current per-tool 110 µm endpoint; add an early-warning metric (warning lead time and false alarms per tool) |
| Leave one tool out instead of two | Inner fits currently train on 5 tools. Leave-one-out at both levels would train on 7 (+40%) and score all 10 tools individually, at about twice the GPU cost. The per-tool bias that dominates the error is the kind of problem that more tools reduce. | worth doing as a new registered protocol with a re-run baseline; changes the locked splits, so it needs the owner's approval |
| Semi-Markov HMM | A chain of forward-only exponential stages already gives a phase-type (Erlang-like) duration distribution, so most of the semi-Markov gain is already available. The main error is that durations don't change with each tool's wear rate. | keep the CT-HMM; make stage transition rates depend on the tool's accumulated wear-rate evidence (proportional hazards), and tie the stages to wear bins ending at 110 µm |
| Heavier weights or a threshold function near failure | IT-002 (late penalty 0.2–0.3) made the expert monitor worse on 3 of 3 fits. IT-003 (0.03) improved the last third (−37 s, 8 of 10 tools) but worsened the first third (+111 s). Reweighting moves error between early and late life; it adds no information. | do not raise late weights; produce the early warning from a lower quantile instead of biasing the point forecast |
| Wide intervals early that narrow toward failure | This is the desired calibration. Quantiles of log-RUL widen and narrow in proportion to RUL by construction; the conformal intervals already give 92% outer coverage. | add a log-RUL quantile (pinball) head; early warning when the 10% quantile drops below a set horizon |
| Use photos and text more, including stale ones in cross-attention | Carry-forward: mid-life −69 s (CI excludes zero, 8 of 10 tools) but late life +87 s and unstable on fold 4. Cross-modal fusion never fires because text is wrongly marked as derived from force. The maintenance-log text already carries the previous photo's statistics, which is why removing text costs so much (last third 591 → 889 s outer). | fix text independence, and carry photos forward with a learned age decay initialised to near full weight for a one-pass-old photo (planned IT-004 patch) |
| Wear increments, wear slope as an RUL feature, online learnable descriptors | Section 3: the rate matters and per-reading noise destroys it. An online estimate that integrates the evidence over the tool's history (a Kalman filter on wear level and rate over the wear readout, cumulative force-energy descriptors, a causal recurrent summary) removes per-reading noise in proportion to the number of passes seen. | top priority: it targets the main cause directly |

Caveat: the labels-only analyses in sections 2, 3 and 6 used the wear readings and endpoints of all 10 tools, including
outer-test tools (no model outputs). They guide design only; every change is decided on inner out-of-fold metrics.
