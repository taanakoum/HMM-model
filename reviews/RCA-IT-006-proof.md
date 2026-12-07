# RCA IT-006 (INSTRUMENTATION, H-015): trend discriminator penalty sweep

CPU smoke IT-006-smoke-dbcdf62-1206-133917 at commit dbcdf62, 0 GPU-h. Tests: tests/unit 118 OK (4 CUDA skips);
tests/ 41 OK. The splits are the same as in IT-005: the 20 inner splits of IT-002-replay, equal-tool MAE in seconds.
The model A1 reference scores 1005.

## Ridge on inner validation tools

| penalty | R | RT (R + trend) | T (trend) | C (cumulative) | RC (R + cumulative) |
|---|---|---|---|---|---|
| 0.1 | 921 | 1062 | 1072 | 970 | 910 |
| 1 | **875** | 999 | 1018 | 957 | **870** |
| 10 | 905 | 931 | 984 | 967 | 897 |
| 100 | 977 | 972 | 986 | 987 | 973 |

## Leave-one-tool-out residual correction of the model (uncorrected 1005)
Best per set: R 1012, RT 1035, T 1035, C 1034, RC 1017. All are worse than uncorrected.

## Reading against the prediction
- **Trend features: no help.** The best RT (931) is 56 s worse than the best R (875), and only converges toward R
  as the penalty shrinks the trend coefficients.
- **Cumulative usage: no meaningful help.** R + cumulative gains 5 s, far below any detectable effect.
- **Residuals: no set predicts the model's error** on a held-out tool.
- **Verdict:** H-015 refuted at every penalty, and S-008 (trend input slot) is dropped. No GPU was spent on it.
- **Strongest number: the plain ridge control's inputs at penalty 1 reach 875 s against the model's 1005** on
  identical inner splits. H-014 holds: the current inputs carry the information, and the model loses it on unseen
  tools.

## Decision
Inconclusive with --keep (instrumentation; the sweep stays available in diagnose).
