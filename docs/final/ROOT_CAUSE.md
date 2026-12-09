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
| Failure is not a wear threshold | end-of-life wear 124–334 µm | stage anchoring to wear level would not help (proof of concept: 910 s or worse) |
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
