# Tool lab: local CPU probes for cross-tool generalization

This lab tests the open-source tools from *HMM-model (Project 14): open-source tools for cross-tool
generalization* on the laptop before anything moves to Ruche. It reads the pipeline and never edits it.
It imports `wp01`, `wp02`, `wp03` and `wp09` functions, and writes only to `rca_analysis/tool_lab/`
and `artifacts/tool_lab/`. A tool that earns a place is ported into `wp02`/`wp09` later, by the RCA loop
on Ruche, as a registered iteration.

## Scope and metric

- **Data:** outer fold 0 source tools only: 8 Nonastreda tools and 13 MATWI sets. The four inner
  rotations come from the WP01 release (`folds.json`).
- **Metric:** equal-tool MAE in seconds on the inner validation tools. A tool validated in several
  rotations is averaged first.
- **Deltas:** paired over tools, with a 1,000-resample bootstrap. They are descriptive only, because the
  fits share source data.
- No outer-test file is read.

## What each module does

| Tool from the note | Module | Arm or output |
|---|---|---|
| wp02 baseline (E0-E4 ladder rebuilt) | `harness.py` | `constant`, `U` (usage + context), `P` (usage + 60-value bank, wp02 `usage_rel`) |
| pycatch22 (catch24) | `descriptors.catch24` | `C` = U + catch24, `CP` = P + catch24 (both prefix-relative) |
| TSFEL short list | `descriptors.spectral` | `SP` = P + centroid, roll-off and median frequency per axis (0-500 Hz) |
| Cross-axis descriptors | `descriptors.cross_axis` | `XP` = P + lagged cross-correlation, band coherence, force direction |
| aeon MiniRocket | `minirocket.py` | `R` = U + MiniRocket (2,000 kernels) on the 3 x 1024 window |
| alibi-detect MMD | `shift.py` | MMD permutation test, operations <= 4 vs fit tools, against each tool's P error |
| SKADA CORAL | `coral.py` | P vs mean-shift vs CORAL prefix adaptation, same scored events |
| PyMC / Bambi | `hierarchy.py` | sigma_b, sigma_e and ICC on log RUL; zero-shot vs partial pooling at k = 3, 5, 10 |
| crepes (Mondrian) | `conformal.py` | pooled vs operation-tertile Mondrian 90 % intervals, coverage per tool |
| Hypothesis | `tests/test_properties.py` | causality, reference window, splits, first-passage monotonicity |

Two tools are implemented directly rather than imported:

- **The TSFEL short list.** The note recommends taking only three spectral features from TSFEL, so they
  are computed with scipy using the bank's own Welch settings.
- **alibi-detect's MMD test.** MMD in alibi-detect needs a TensorFlow or PyTorch backend, so the same
  unbiased statistic is written in numpy. The tests check its size and power.

## Leakage rules, and how the lab enforces them

1. Everything fitted sees the fit tools only: the scaler, the bank and descriptor fallbacks, the
   MiniRocket biases, the principal components, the CORAL source covariance, the conformal residuals and
   the MMD reference.
   - Each rotation builds its context from `train`, or from `core` during tuning.
   - `Audit` logs every fit with its fit, context and query scopes. The run asserts that no validation
     tool appears in any fitted context.
2. Past only. Prefix references use only the tool's strictly earlier readings at operations <= 4.
   CORAL uses the target's operations <= 4 only, and adapts only later events.
3. Grouped selection. The penalty is tuned on two hash-selected tuning tools, using wp02's rule, never by
   window. aeon's RidgeCV is not used.
4. Unknown stays unknown. Descriptors return NaN, and the wp02 Scaler adds a validity flag for each NaN.
5. No identity proxies. Tool IDs are only used for grouping.

## Verification

- **`python -m rca_analysis.tool_lab.selftest`** runs every check, with no test runner needed:
  - The lab ridge reproduces `wp02.probes.fit_probe` exactly, and the dual solution equals the primal one.
  - `prefix_relative` equals `wp02.replay`, and the balanced median equals `fallback_reference`.
  - Each descriptor gives the right answer on known signals.
  - The MMD test has the right size and power.
  - CORAL matches the target covariance, and matches SKADA.
  - Conformal coverage holds, and matches crepes.
  - REML recovers known variances.
  - The pipeline property tests pass.
- **`python -m rca_analysis.tool_lab.run --verify-bank`** rebuilds wp02's own feature cache and checks
  that the lab's bank equals it for every tool.

## Run

Use the `p14-lab` conda environment. It is separate from p14, and p14 stays as pinned.

```
python -m rca_analysis.tool_lab.selftest
python -m rca_analysis.tool_lab.run                # all arms + diagnostics, both datasets
python -m rca_analysis.tool_lab.run --bambi        # also the Bambi/PyMC variance model
```

## Findings, 2026-12-07 (laptop run; full numbers in `results/REPORT.md`)

These are development probes on the inner rotations, not WP09 results. Check first: the lab's 60-value bank
equals wp02's own cache bit for bit (8 + 13 tools), and the P arm reproduces 832 s against 824 s for E0-E4.

1. **Representation.** No added descriptor set beats P on Nonastreda, and every paired interval includes
   zero. On MATWI every arm stays worse than constant (1,629 s). catch24 is the least bad of them.
   MiniRocket is the worst arm on both datasets. More hand-built or random features don't help.
2. **Shift.** MMD does not track error on either dataset (rho -0.17 and -0.18). CORAL hurts on Nonastreda
   (832 to 1,015). On MATWI it only undoes P's overfit (2,771 to 1,702) and stays above constant.
   Covariate alignment is not the main lever.
3. **Tool level.** The tool intercept carries most of the unexplained variance of log RUL: ICC 0.70
   (Nonastreda) and 0.74 (MATWI).
   - **Correction (same day).** The few-shot gains are not evidence of a usable lever. Labelled pass ends
     cut later-event MAE from 1,052 to 590 s and from 2,909 to 1,011 s at k = 3. But
     configs/wp09.json's `label_endpoint` control, mean(tau + y) over the k labels, gives 0 s error on
     both datasets, because one exact RUL label reveals the lifetime.
   - The offset correction is a noisy way of reading that leaked lifetime. Few-shot numbers must always
     be reported beside this control.
4. **Calibration.** Mondrian bins by operation tertile or predicted-RUL tertile make worst-tool coverage
   worse than one pooled quantile. The per-tool misses are tool offsets, not stage-dependent spread.
5. **Pipeline invariants.** The Hypothesis property tests pass on the current code: wp02 replay
   causality, the fallback ignoring late operations, wp01 splits, wp03 first-passage monotonicity, and
   the wp09 prefix reference.

## Registered follow-up, 2026-12-07, written before any score: label-free early offset

**Question.** Can a tool's long- or short-life offset be predicted from its first 4 operations, without
labels?

**Offset.** For the P arm, a tool's offset is b = mean over its labelled events of
log1p(true RUL) - log1p(predicted RUL).
- Training tools get out-of-fold offsets: each is predicted by a P fit on the other training tools.
- A validation tool's offset is used only to score.

**Early features.** Only the target tool's force events at operations <= 4, with no labels:
- `level`: mean log RMS per axis (bank column 1);
- `slope`: least-squares slope of log RMS against operation, per axis;
- `duration`: mean pass duration.

NaN values take the training mean.

**Arms**, per inner rotation, scored on every labelled event of each validation tool. Events at
operations <= 4 keep the P prediction, because no prefix exists yet.

| Arm | Offset applied |
|---|---|
| `P` | none |
| `P+mean` (control) | the mean training-tool offset |
| `P+early` (primary) | ridge on standardised `level` + `slope` (6 features); fixed penalty 1.0 on the mean-squared loss; trained on the training tools' out-of-fold offsets |
| `P+early+dur`, `P+level`, `P+slope` (secondary) | the same ridge on these feature sets |
| `oracle` (ceiling, uses the target's labels) | the true offset b |

**Decision rule.** A label-free lever exists on a dataset only if both conditions hold:
- `P+early` beats `P+mean` in equal-tool MAE, with a paired bootstrap interval that excludes 0;
- the Spearman correlation between predicted and true offsets, across validation tool-rotations, is
  > 0.

Secondary arms are descriptive only. With 8 (13) tools this can show whether a signal exists. It cannot
establish one.

**Tool-level calibration.** All intervals are on the log1p scale around the prediction:
- `pooled`: the split-conformal quantile of the out-of-fold training residuals;
- `tool_level`: half-width 1.645 sigma_b + 1.645 sigma_e;
- `tool_level_early`: the same interval, centred on `P+early` and using the residual sigma_b after the
  offset model.

sigma_b and sigma_e come from a one-way decomposition of the training tools' out-of-fold residuals.
`tool_level` is designed so that a tool whose offset lies inside the central 90 % still reaches about
90 % coverage. Reported: mean and worst tool coverage, and median relative width.

### Result of the registered follow-up (same day)

**Nonastreda: no label-free lever.**
- `P+early` is worse than the `P+mean` control: +465 s [+12, +1,157], better on only 2 of 8 tools.
- The predicted and true offsets don't correlate (Spearman -0.14).
- The out-of-fold sigma_b rises from 0.63 to 0.76 after the offset model, so it adds noise.
- Even the oracle, the true constant offset per tool, only takes P from 832 to 677 s. A constant
  multiplicative tool offset explains less of the error than the ICC of 0.70 suggests: part of the
  per-tool error changes over the tool's life.

**MATWI: not interpretable under the registered definition.**
- P clips to 0 s on most events of Set06 and Set16 (125 of 212 and 62 of 100), and on some events of
  Set11.
- The log1p offset then reaches +5 and explodes when it is applied (oracle 23,895 s).
- The Spearman correlation is 0.42 (p 0.16, 13 tools), and `P+early` vs `P+mean` is -1,239 s
  [-3,344, +91]. Neither meets the rule.
- Reading MATWI properly needs an offset defined on a non-clipped scale, for example additive in
  seconds. That would be a new registration, not a re-analysis of this one.

**Tool-level intervals.** On Nonastreda, worst-tool coverage rises from 60.9 % (pooled) to 78.3 %
(`tool_level`), and to 87.8 % (`tool_level_early`). The median relative width roughly triples, from 3.4
to 9.8 and 11.5. On MATWI, worst-tool coverage only rises from 27 % to 37-38 %. Widening for tool-level
uncertainty works as designed on Nonastreda. The resulting intervals are too wide to be useful.

## Registered follow-up 2, 2026-12-07, written before any score: additive offset in seconds

**Motivation.** The log1p offset is undefined in practice when P clips to 0 s, which happens on MATWI
Set06, Set11 and Set16. The definition changes to the seconds scale:
- b = mean over labelled events of (true RUL - predicted RUL);
- it is applied additively to events after operation 4, with predictions clipped at 0;
- the training tools' out-of-fold offsets, the early features, the fixed-penalty ridge, the arms, the
  oracle ceiling and the decision rule stay exactly as in follow-up 1;
- the tool-level intervals are additive in seconds: half-width 1.645 sigma_b + 1.645 sigma_e from the
  same one-way decomposition, with the pooled split-conformal quantile of the absolute residuals as
  the reference.

**Primary dataset:** MATWI. Nonastreda is rerun on this scale too, as a consistency check. Its verdict
stays the one registered in follow-up 1.

### Result of follow-up 2 (same day)

| Equal-tool MAE (s), seconds scale | P | P+mean (control) | P+early (primary) | oracle (per-tool constant) |
|---|---:|---:|---:|---:|
| MATWI (primary) | 2,771 | 2,695 | 2,767 | 963 |
| Nonastreda (consistency check) | 832 | 837 | 1,059 | 457 |

**MATWI: no label-free lever.**
- `P+early` does not beat `P+mean`.
- The predicted and true offsets barely correlate (Spearman 0.19). The 0.42 seen under follow-up 1
  came from the clipped tools.

**Nonastreda: consistent with follow-up 1.** Spearman is -0.31.

**What the oracle shows.** On the seconds scale, one constant per tool would take MATWI from 2,771 to
963 s, well below the constant predictor (1,629 s), and Nonastreda from 832 to 457 s. The per-tool
additive offset is the dominant error, and nothing available in the first 4 operations predicts it.
This supersedes follow-up 1's remark that a constant offset explains little: that held on the log scale
only.

**Context for the RUL error, from the same cache.**
- Tool lifetimes:
  - Nonastreda: 2,235-5,121 s (CV 0.25);
  - MATWI: 2,736-11,343 s (CV 0.45).
- The elapsed-life control's error is exactly |mean training life - own life| at every pass. Its
  equal-tool MAE is 942 and 1,715 s.
- P's error by life third (early / mid / late):
  - Nonastreda: 1,068 / 691 / 681 s;
  - MATWI: 2,836 / 2,696 / 2,854 s.
- Next-pass force is easy to forecast, which is a different task: persistence R² is 0.60 / 0.67 on
  Nonastreda Fx / Fy and 0.99 on MATWI. Nonastreda Fz alternates from pass to pass (lag-1 correlation
  -0.58).

## Registered follow-up 3, 2026-12-07, written before any score: pooling, RULix, label definitions

**A. Pooled training (`pooled.py`).**
- **Arm `P-pooled`.** One tool-balanced ridge is fitted on the training tools of both datasets in the
  same inner rotation index.
  - Each dataset's design is standardised on its own training tools.
  - A dataset indicator gives each dataset its own intercept.
  - Each dataset carries half the total weight, split equally over its tools.
- **Penalty.** Chosen from the same grid on the two hash-selected tuning tools of each dataset, by the
  mean of the two datasets' tuning MAEs.
- **Scoring.** Per dataset, on that dataset's validation tools only.
- **Rule.** Pooling helps a dataset if `P-pooled` beats `P` with a paired bootstrap interval that
  excludes 0. The verdict is per dataset, and metrics are never pooled.

**B. RULix (`rulix_probe.py`): zero-training baseline, descriptive.**
- **Units.** The rotation's training tools are the run-to-failure units for `fit()`. The weights are
  frozen, and fit() only calibrates.
- **Inputs.** 30 channels: the bank's 24 per-axis values plus the 6 cross-axis correlations and RMS
  ratios.
- **Missing values.** NaN takes the training mean (RULix accepts no NaN). Values are never carried
  backwards from future passes.
- **Time.** One step per pass. The RUL is given in seconds.
- **Scoring.** The median RUL on the validation tools' labelled events, with the same equal-tool MAE.
- **Caveats.** RULix assumes constant load and equal steps; MATWI has mixed conditions and variable
  pass length.

**C. Label definitions (`labels_alt.py`).** This tests whether part of the per-tool offset is created
by the endpoint definition.
- **Current endpoints:**
  - Nonastreda: the first image labelled "dulled";
  - MATWI: the end of the recording.
- **Alternative:** the time at which measured flank wear first reaches a threshold W.
  - Wear is made monotone per tool with isotonic regression against cumulative cutting time, and the
    crossing is interpolated linearly between passes.
  - Thresholds, fixed now:
    - Nonastreda: W = the largest wear value reached by every outer-training tool's isotonic curve;
    - MATWI: W = 200 µm, the threshold already registered in the project.
  - Tools whose isotonic curve never reaches W are right-censored. They are excluded from RUL scoring,
    and the number excluded is reported.
- **Reported per label definition and dataset:**
  1. lifetime coefficient of variation;
  2. the elapsed-life control MAE;
  3. P's equal-tool MAE and its skill, 1 - MAE_P / MAE_elapsed;
  4. the REML ICC of log RUL.
- **Wear as the target.** A P-feature ridge predicting the wear in µm, under the same rotations,
  reports the equal-tool MAE in µm and an R² pooled over validation events, against a constant-wear
  control.
- **Descriptive.** No winner is declared. The question is whether a wear-based endpoint makes RUL
  more learnable, measured by skill, and whether wear is learnable across tools at all.

### Result of follow-up 3 (same day; RULix pending installation)

**A. Pooling.** Pooling does not meet the rule on either dataset.
- Nonastreda: 832 to 815 s, a change of -17 [-150, +108].
- MATWI: 2,771 to 2,613 s, a change of -158 [-517, +202], better on 10 of 13 tools. MATWI is still worse
  than constant.

**C. Labels.**

| | lifetime CV, current | lifetime CV, wear threshold | P skill vs elapsed, current | P skill vs elapsed, wear threshold | ICC, current | ICC, wear threshold |
|---|---:|---:|---:|---:|---:|---:|
| Nonastreda (W = 70.6 µm, 0 censored) | 0.25 | 0.24 | +0.12 | -0.34 | 0.70 | 0.58 |
| MATWI (W = 200 µm, 5 of 13 censored) | 0.45 | 0.54 | -0.62 | -0.26 | 0.74 | 0.86 |

- **The endpoint definition does not create the lifetime spread.**
  - Nonastreda: a wear-based endpoint leaves the spread unchanged (CV 0.24 against 0.25).
  - MATWI: the spread grows (CV 0.54 against 0.45).
  - Tools wear at genuinely different rates.
- **Wear as the target.**
  - Nonastreda: wear is learnable across unseen tools from force. P reaches 16.2 µm MAE (R² 0.38),
    against 21.3 µm for constant.
  - MATWI: it is not (86.1 against 75.4 µm, R² -0.62).
- On Nonastreda the force signal tracks the current wear state on unseen tools. It does not reveal
  the future wear rate, which is what sets the remaining time.

**Correction (later the same day).** Follow-up 3C ran on release-truncated Nonastreda data. The release
stops each tool at its "dulled" image, but the tools kept cutting. With the later passes added (see
LABEL_REGISTRATION.md), a 110 µm wear endpoint *lowers* Nonastreda's lifetime CV from 0.25 to 0.17. So
the endpoint definition does add spread on Nonastreda, though not on MATWI. The framing study
(`framing.py`, LABEL_REGISTRATION.md sections 7-8) supersedes 3C.

## Results files

The results go to `results/REPORT.md` and `results/results.json`. The first run reads every raw force
file once and caches it under `artifacts/tool_lab/cache/`, keyed by a hash of the code.
