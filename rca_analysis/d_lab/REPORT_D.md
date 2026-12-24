# Project D: does the discrete state add value once wear and an uncertain rate are modelled?

**Scope.** Laptop lab analogue on the pinned v8 tree (af87d7f, branch `labels/nonastreda-wear-v1`, HEAD d82e40c).

The owner chose "local lab analogues only": Ruche was unreachable from the laptop, and the live RCA ledger is on `origin/rca-loop`. This has four consequences:

- No pipeline code, config, RCA iteration, `stage.py` run, commit or push was made.
- Everything here lives in `rca_analysis/d_lab/`, a free path outside the protected pipeline.
- The model inputs are frozen lab features, not the WP09 fusion vector `h`:
  - force descriptors, 36-d;
  - DINOv2 photo features, 768-d.
- Only inner out-of-fold (OOF) data were read: the stored A1rwWF inner forecasts plus fit/monitor/validation tools of the 40 inner rotations. No outer-test labels or predictions and no `refit.json` were opened. The outer keys of `posthoc_forecasts.json` were dropped unread.

The numbers are therefore **lab evidence for the mechanism question, not a pipeline result**. A pipeline replication is listed under next steps.

**Answer (5 seeds).** No detectable value. The CT-HMM improves the likelihood of held-out wear readings (−5.20 vs −5.34 nats per observation), but its effect on held-out decisions is small and inside the seed noise:

| Decision measure | CT-HMM vs state-free expert |
|---|---|
| Equal-tool RUL MAE | −10 s (95% CI −52 to +31; 5/10 tools better; Holm p = 0.86) |
| Last 600 s | 548 vs 536 s (HMM worse) |
| 90% coverage | 0.79 vs 0.77 |
| Alarms (seed 0) | better than state-free, but only tie the elapsed-life control |

The per-rotation seed spread (≈ 70 s SD) is larger than the effect. The single-seed screen had the opposite sign (+21 s).

Under the spec's tie rule (prefer the simpler model within one standard error), the kill rule applies: D07 is stopped, the negative result is recorded, and the state-free expert (D05) is kept.

No lab arm beats the stored WP09 path. A1rwWF is better than the best lab arm by 129 s (CI +33 to +217). The honest recommendation is to keep A1rwWF (+M3) as the deployed model.

## 1. D-ledger

Abbreviations: OOF = out-of-fold; EB = empirical Bayes; PE = piecewise exponential.

| Run | Question | Status | Result (equal-tool inner MAE, s; 40 rotations, 10 tools) |
|---|---|---|---|
| D00 | Reproduce the frozen path | **Done, exact** | Stored A1rwWF: 40 units, 1,428 events, MAE 526.0323, bias 15.8539, max per-tool deviation 0.0 s. Elapsed control 747.6289 (mean endpoint of the 7 fit tools, as in the pipeline). Appendix I label diagnostics reproduced (MATWI 1526.46/1352.86; inspection P10/50/90 30.98/31.33/32.27; threshold table 90/110/130 µm exact) |
| D01 | Does W lead after completing folds? | **Stopped (scope)** | Needs A1rw, A1rwW and WF fits on Ruche. Only WF stored inner forecasts exist locally. WF raw 526 / M3 525 reproduced |
| D02 | Robust wear scales | **Done, rejected** | Student-t ν=4 IRLS + Huber readout: wear MAE F 44.8 / I 34.0 µm vs ridge 41.6 / 34.2. RUL via D04-eb: 755 vs 738 s. Ridge kept |
| D03 | Phase supervision | **Done, rejected** | Lag-1 / same-phase / lag-8 difference rows: 887 / 904 / 920 s vs 738 s, with larger late bias (+553 to +730 s in the last 600 s) |
| D04 | Shrinkage of the rate | **Done, adopted (EB)** | See below |
| D05 | Is state needed? (mandatory control) | **Done, finalist (tie rule)** | State-free lognormal MLP expert on the D04 descriptors: **665 s** (5 seeds; seed 0 gave 644) |
| D06 | Fixed HMM vs CT-HMM | **Done, kill rule fires** | Seed 0: CT-HMM mixture 665, fixed-transition 664, shared-expert input 663 s, all worse than D05. 5 seeds: CT-HMM 655 vs D05 665 s, Δ −10 s, CI [−52, +31], p = 0.66 (§4). Likelihood better, decisions unchanged |
| D07 | State count | **Stopped by the kill rule** | Would also change an invariant (needs the owner) |
| D08 | Output family | **Done, rejected** | PE survival (K = 8 + 300/600 s edges): 740 s; better late coverage (0.79 in the last 600 s) but worse early life (991 s) |
| D09 | Late over-prediction | **Done, partial** | Tail weight 1 + exp(−T/600): 665 s overall, last 600 s 524 (+431) vs 582 (+519) |
| D10 | Smoothing | **Done, rejected as default** | M3 on D05: 674 s overall but last 600 s 367 (+230). Kalman endpoint filter: 699 / 425 (+144). Each trades about 30–55 s of overall MAE for late accuracy. α and q are tuned on leave-one-fit-tool-out OOF predictions |
| D11 | Fail safe with no evidence | **Done, adopted** | Population fallback routing; the M07 signature passes; full stress matrix run for the finalist (§6.1) |
| D12 | Transfer / outer replay | **Stopped (scope)** | Outer reads and MATWI need a milestone and Ruche |

D04 shrinkage variants (ridge readout):

| Variant | MAE | Last 600 s MAE (bias) |
|---|---|---|
| unshrunk | 2329 | 766 (+449) |
| pc4 | 1912 | 657 |
| pc8 | 1655 | 571 |
| pc16 | 1310 | 450 |
| pc32 | 973 | 346 (+27) |
| population | 821 | 454 |
| EB without discounting | 760 | 659 |
| **EB** | **738** | 589 (+292) |

- EB ties elapsed life: Δ −9 s, CI −280 to +260, 4/10 tools better, p = 0.95.
- 6.3% of the posterior slopes were non-positive, so the slope floor matters.

Comparators on identical events:

| Comparator | MAE (s) |
|---|---|
| A1rwWF | 526 |
| A1rwWF+M3 | 525 |
| Median clock | 723 |
| Population clock | 720 |
| Elapsed | 748 |

## 2. Per-tool table (seed 0, MAE s)

| Tool | A1rwWF | A1rwWF+M3 | Elapsed | D04-eb | D05 state-free | D06 CT-HMM | D06 fixed | D10-M3[D05] |
|---|---|---|---|---|---|---|---|---|
| T1 | 677 | 683 | 917 | 552 | 485 | 451 | 456 | 474 |
| T2 | 399 | 364 | 213 | 1084 | 644 | 758 | 776 | 631 |
| T3 | 477 | 503 | 1039 | 602 | 538 | 797 | 760 | 533 |
| T4 | 290 | 195 | 138 | 313 | 410 | 449 | 568 | 259 |
| T5 | 873 | 918 | 1545 | 785 | 1009 | 1047 | 1019 | 1458 |
| T6 | 461 | 409 | 719 | 864 | 704 | 645 | 580 | 772 |
| T7 | 438 | 444 | 801 | 1006 | 920 | 750 | 744 | 838 |
| T8 | 330 | 325 | 314 | 536 | 292 | 430 | 426 | 340 |
| T9 | 302 | 302 | 258 | 381 | 289 | 360 | 371 | 264 |
| T10 | 1014 | 1109 | 1533 | 1260 | 1148 | 967 | 943 | 1174 |
| **Equal-tool** | **526** | **525** | 748 | 738 | 644 | 665 | 664 | 674 |
| Worst tool | 1014 | 1109 | 1545 | 1260 | 1148 | 1047 | 1019 | 1458 |

T5 and T10, the extremes named by the spec (not tuned on): the HMM helps T10 (967 vs 1148 s) and hurts T5 slightly (1047 vs 1009 s). M3 smoothing badly hurts T5 (1458 s).

## 3. Chapter 9 estimators: paired per-tool deltas (seed 0 screen; see §4 for 5 seeds)

Method:

- Equal-tool means.
- 10,000 whole-tool bootstrap resamples.
- Exact 2^10 sign-flip test.
- Holm adjustment over the 4 pre-declared primary comparisons.
- Δ = new − control; negative means the new arm is better.

| Comparison | Mean Δ | Median | Worst | Wins | 95% CI | Sign-flip p | Holm p | Leave-one-tool-out range |
|---|---|---|---|---|---|---|---|---|
| D05 finalist vs A1rwWF | +118 | +127 | +482 | 3/10 | [+11, +226] | 0.066 | 0.27 | +77 to +152 |
| D05 finalist vs A1rwWF+M3 | +119 | +65 | +476 | 3/10 | [+4, +234] | 0.078 | 0.27 | +79 to +154 |
| D05 finalist vs elapsed | −104 | −18 | +432 | 6/10 | [−302, +96] | 0.34 | 0.68 | −163 to −56 |
| **Mechanism: D06 CT-HMM vs D05** | **+21** | +39 | +259 | 4/10 | [−60, +101] | 0.63 | 0.68 | −5 to +44 |

**Mechanism test: incremental state value.** The pre-declared D mechanism metric is defined on the same descriptors, events and expert family.

| Measure | CT-HMM | State-free | Verdict |
|---|---|---|---|
| Wear-reading predictive log-likelihood (validation tool, label-free, per observation) | −5.196 | −5.336 (rate-line one-step predictive) | HMM better |
| Fixed-transition HMM, same measure | −5.201 | — | — |
| RUL NLL | 8.58 | 8.76 | HMM better in mean |
| Paired per-tool RUL NLL | Δ −0.18, CI [−1.01, +0.46], 3/10 tools better, p = 0.67 | | Not significant |
| RUL MAE | +21 s (above) | | HMM not better |
| Coverage, last 600 s | 0.54 | 0.63 | HMM worse |

The NLL gain comes from two tools only: T1 (−1.91) and T10 (−2.93). The state therefore improves likelihood without improving held-out decisions, which is the kill-rule pattern.

HMM health checks:

- The 3 initialisations converge to the same optimum (monitor log-likelihood equal to 1e-4).
- Occupancy entropy is 1.05 nats of a possible 1.10, so there is no state collapse.
- Emission locations are physically ordered (≈38 / 70 / 101 µm).

The failure is not a broken HMM: the state carries little information beyond the wear level and rate posterior already in the descriptors.

## 4. Seed confirmation (5 seeds, mechanism arms)

Setup:

- Seeds 0–4 for the D05 and D06-hmm[ct] experts.
- The HMMs are deterministic per rotation (seed k·10 + r), so seeds vary only the experts.
- Seed scores are averaged within each tool before the paired tests (§9.1).
- Seed 0 reproduced the screen exactly (rotation 0: 1028.043 / 946.6586).
- Source: `results/stage_b_seeds5.json`.

Arm summaries:

| Arm (5-seed mean) | MAE | Bias | 90% coverage | NLL | Last third | Last 600 s | Last 300 s | Worst tool |
|---|---|---|---|---|---|---|---|---|
| D05 state-free | 665 | −125 | 0.77 | 8.84 | 576 (+292) | 536 (+466) / cov 0.61 | 603 (+588) | 1106 (T5) |
| D06 CT-HMM | 655 | −53 | 0.79 | 8.66 | 566 (+328) | 548 (+494) / cov 0.58 | 629 (+619) | 1005 (T10) |

Paired comparisons:

| Comparison (5 seeds) | Mean Δ | Median | Worst | Wins | 95% CI | Sign-flip p | Holm p | Leave-one-tool-out range |
|---|---|---|---|---|---|---|---|---|
| **Mechanism: CT-HMM vs state-free, MAE** | **−10** | +4 | +73 | 5/10 | [−52, +31] | 0.66 | 0.86 | −19 to +2 |
| Mechanism: RUL NLL | −0.18 | — | — | 5/10 | [−0.71, +0.26] | 0.55 | (secondary) | — |
| Best arm (CT-HMM) vs A1rwWF | +129 | +122 | +361 | 2/10 | [+33, +217] | 0.029 | 0.12 | +104 to +163 |
| Best arm vs A1rwWF+M3 | +130 | +134 | +355 | 2/10 | [+21, +230] | 0.053 | 0.16 | +105 to +165 |
| Best arm vs elapsed | −92 | −40 | +504 | 6/10 | [−305, +121] | 0.43 | 0.86 | −159 to −41 |

Per-tool mechanism deltas, CT-HMM − state-free (s):

| T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 | T10 |
|---|---|---|---|---|---|---|---|---|---|
| +10 | +73 | +68 | +38 | −114 | −28 | −107 | +46 | −1 | −85 |

The state helps the slow tool T10 and the fast tool T5, and hurts T2, T3 and T8.

Seed spread: the per-rotation seed SD has median 70 s (maximum 309 s) for D05 and 65 s (maximum 199 s) for D06. This is larger than the mechanism effect, which is why the seed-0 screen (+21 s) and the 5-seed result (−10 s) differ in sign.

**Mechanism verdict.** Incremental state value on held-out RUL decisions is bounded within about ±50 s and is not detectable with 10 tools. Likelihood improves consistently:

- wear-reading predictive log-likelihood: −5.196 vs −5.336 per observation;
- RUL NLL: −0.18 (not significant).

Late-window metrics do not improve: the last-600 s MAE, bias and coverage are all slightly worse for the HMM. Under the pre-declared tie rule the simpler state-free expert is kept.

## 5. Late bias, calibration and alarms (seed 0)

By life segment, each cell is MAE / bias / 90% coverage:

| Arm | First third | Mid third | Last third | Last 600 s | Last 300 s | 90% width |
|---|---|---|---|---|---|---|
| A1rwWF | 696 / −59 / 0.99 | 505 / −46 / 0.96 | 389 / +208 / 0.69 | 434 / +409 / 0.57 | 546 / +545 / 0.28 | 3032 |
| A1rwWF+M3 | 699 / −67 / 0.99 | 521 / −46 / 0.97 | 368 / +129 / 0.67 | 361 / +290 / 0.59 | 423 / +415 / 0.40 | 3065 |
| D05 state-free | 780 / −286 / 0.83 | 700 / −267 / 0.81 | 641 / +332 / 0.68 | 582 / +519 / 0.63 | 672 / +663 / 0.44 | 2959 |
| D06 CT-HMM | 824 / −151 / 0.77 | 673 / −83 / 0.82 | 596 / +354 / 0.63 | 580 / +519 / 0.54 | 663 / +656 / 0.36 | 3058 |
| D06 fixed | 790 / −157 / 0.78 | 668 / −75 / 0.84 | 821 / +586 / 0.66 | 806 / +749 / 0.56 | 916 / +910 / 0.36 | 3012 |
| D08 PE | 991 / −488 / 0.76 | 706 / −173 / 0.89 | 600 / +411 / 0.81 | 615 / +582 / 0.79 | 704 / +701 / 0.67 | 2723 |
| D09 tail | 790 / −245 / 0.83 | 758 / −328 / 0.78 | 625 / +240 / 0.68 | 524 / +431 / 0.66 | 593 / +575 / 0.52 | 2949 |

D10 filters and elapsed life, each cell MAE / bias:

| Arm | First third | Mid third | Last third | Last 600 s | Last 300 s |
|---|---|---|---|---|---|
| D10-M3[D05] | 786 / −205 | 749 / −256 | 460 / +59 | 367 / +230 | 390 / +337 |
| D10-Kalman[D05] | 776 / −109 | 768 / −219 | 572 / −7 | 425 / +144 | 384 / +254 |
| Elapsed | 799 / −19 | 798 / −19 | 641 / +138 | 519 / +260 | 490 / +369 |

**Late optimism is the dominant unsolved failure.** It affects every arm, including the stored A1rwWF:

- Last-600 s coverage is 0.54–0.66, against the nominal 0.90.
- Last-300 s bias is +415 to +910 s.
- The only arm meeting the spec guardrail (|bias| < 150 s in the last 600 s) is D10-Kalman[D05] at +144 s, which costs 55 s of overall MAE.

**Alarms.** Outcomes per rotation (40) for the risk600 > θ rule:

- θ is tuned on fit-tool OOF over 0.1..0.9; median θ is 0.40 (D05) and 0.35 (CT-HMM).
- Lead window [60, 600] s.

| Arm | Policy | Good | Premature | Late | Miss |
|---|---|---|---|---|---|
| D05 state-free | two successive updates | 3 | 21 | 0 | 16 |
| D05 state-free | single update | 3 | 25 | 2 | 10 |
| D06 CT-HMM | two successive updates | 7 | 14 | 1 | 18 |
| D06 CT-HMM | single update | 8 | 17 | 2 | 13 |
| Elapsed clock (risk600 at 0.5) | single = two | 7 | 17 | 4 | 12 |

The HMM's risk600 makes better alarms than the state-free expert. However, it only matches the elapsed-life clock, so it adds no decision value over the trivial control. The spec asks for "fewer misses at matched premature budget", and no arm achieves it.

## 6. Stress matrix (Chapter 8)

Finalist D05 and the mechanism arm D06 CT-HMM, at seed 0. Models are trained on clean streams; views are applied to the validation tool only. "Routed" applies the D11 population fallback to queries with no visible evidence.

Coverage of the spec matrix:

- The lab has two modalities (force descriptors, photo embeddings) and no independent text. So M03 and M06 are **unsupported**, M04 ≡ M02 (force alone) and M05 ≡ M01 (image alone, without captions).
- M14 (raw visual corruption) is **unsupported**: only embeddings exist.
- M12 and M13 are **feature-level perturbations** (applied to the descriptors), not raw-signal perturbations.
- The table below is the stage-B comparison (3 schedules per M08 rate). The full spec schedules for the finalist are in §6.1.
- M17 combines burst, drift and delay on an unseen tool (LOTO), with no unseen condition.
- M16 reset clock and zero exposure are unsupported: the lab has no clock independent of τ.

Each cell is routed MAE (s) / last 600 s MAE / 90% coverage:

| View | D05 state-free | D06 CT-HMM |
|---|---|---|
| M00 original | 644 / 582 / 0.80 | 667 / 580 / 0.77 |
| M01 no force (= M05) | 719 / 827 / 0.76 | 752 / 709 / 0.74 |
| M02 no image (= M04) | 812 / 1080 / 0.82 | 832 / 885 / 0.82 |
| M07 no observations | 720 / 661 / 0.67 (raw 1410) | 720 / 661 / 0.67 (raw 1219) |
| M08 10% (3 schedules) | 628–654 | 651–682 |
| M08 30% | 672–694 | 725–747 |
| M08 50% | 733–806 | 801–861 |
| M08 70% | 786–977 | 863–1004 |
| M08 90% | 1096–1393 (last 600 s 1896–2275) | 960–1149 (last 600 s 958–1045) |
| M09 burst 1 / 3 / 5 | 644–664 | 667–700 |
| M09 prefix 25% / 50% | 742 / 745 (raw 870 / 1197) | 748 / 772 (raw 933 / 1164) |
| M10 informative 30% | 654 | 678 |
| M11 photo delay, one operation | 651 | 681 |
| M12 force noise 10 dB (feature) | 650 | 669 |
| M13 force gain +20% (feature) | 673 | 687 |
| M15 stale image (−8 passes) | 698 | 704 |
| M16 duplicates | 644, **exactly invariant** | 667, **exactly invariant** |
| M17 burst + drift + delay | 691 | 715 |

### 6.1 Full matrix for the finalist (D05 + D11 routing, seed 0; `results/stage_c_stress.json`)

The run covers 89 views × 40 rotations. It reproduces the stage-B views exactly (rotation 0: M00, M07, M11 one-operation delay and M16 duplicates are identical to 4 decimals).

The M12 10 dB cell differs from stage B (636 vs 650 s) only because it uses a fresh noise draw.

| Family | Schedules | Routed equal-tool MAE (Δ from clean 644 s) |
|---|---|---|
| M08 random loss, 10 schedules each | 10 / 30 / 50 / 70 / 90% | 647 / 694 / 772 / 909 / 1124 (+3 / +50 / +128 / +265 / +480); range at 90%: 838–1393 |
| M08 degradation curve | area under MAE vs drop probability, 0–0.9 | 717 s |
| M11 wall delay, all modalities | 15 / 30 / 60 / 120 s | 665 / 665 / 665 / 692 |
| M11 one-operation photo delay | — | 651 |
| M12 force noise (feature level) | 30 / 20 / 10 / 5 dB | 643 / 647 / 636 / 643 |
| M12 clipping (p10–p90 of the first 10 passes) / stuck third of force columns | — | 648 / 655 |
| M13 gain ramp (feature level) | −20 / −10 / −5 / +5 / +10 / +20% | 654 / 637 / 639 / 650 / 657 / 673. Last 600 s: 891 / 700 / 633 / 541 / 508 / 459 (gain drift shifts late bias) |
| M15 stale image −8 / adjacent-stage image −1 | — | 698 / 649 |
| M16 duplicates / permuted equal arrivals / stale replay +8 | — | 644 / 644 / 644, **exactly invariant** |

Notes on the M11 wall delays:

- The 15–60 s results are identical because the gap between passes exceeds 60 s. Any delay up to one gap therefore acts as a one-pass delay of every reading.
- At 120 s some readings arrive two queries late, and the last ones are never delivered.

Worst supported subset (routed MAE):

| Subset | MAE (s) |
|---|---|
| F+I | 644 |
| Force only (M04 = M02) | **812 (worst)** |
| Image only (M05 = M01) | 719 |
| None (M07) | 720 |

The photo stream carries most of the information, and force alone is worse than the population fallback.

**Selective risk.** Abstaining on the widest 90% intervals:

| Retained fraction | 100% | 80% | 60% | 40% |
|---|---|---|---|---|
| MAE (s) | 644 | 617 | 586 | 529 |

The predicted width ranks error usefully.

**Per-tool catastrophe check (§8.1).** The graceful average hides large failures on single tools, as the spec warns.

Mean Δ over the 10 M08 schedules:

| Loss rate | T1 | T3 | T4 | T5 | T9 |
|---|---|---|---|---|---|
| 50% | +311 | +289 | +395 | +458 | — |
| 90% | +887 | +705 | +821 | **+998** | +661 |

T5 is the fastest-wearing tool.

Removing a whole modality:

- M02 (no image): T5 +627 s, T4 +502 s.
- M01 (no force): T1 +673 s.
- M07 (no observations): T1, T3 and T5 each +436 to +515 s.

Some tools improve when evidence is removed: T2, T6 and T7 under M07 by −78 to −398 s. For them the readouts are misleading, and the population clock is better.

M17 (burst + drift + delay) stays mild on every tool (+5 to +150 s).

**Stress verdict for the finalist.**

- **Passes:** the D signature (M07: exact return to the population baseline and endpoint SD ratio 0.67 with routing), exact M16 invariance, robustness to feature-level noise, gain and stuck channels, and robustness to bursts and delays.
- **Fails:** the spec's missing-modality guardrails (no image 812 s vs < 525; no force 719 s vs < 550). It also degrades catastrophically on the fast tools (T5, T1, T4) at ≥ 50% random loss.

**D signature under M07** (endpoint SD ratio = mean (q95 − q05)/3.29 divided by the fit-tool endpoint SD):

| Arm | Raw: distance from population | Raw: endpoint SD ratio | Routed: distance from population | Routed: endpoint SD ratio |
|---|---|---|---|---|
| D05 | 13.0× | 3.5 (implausible) | 0 (exact return) | 0.67 (plausible) |
| D06 | 4.7× | 28.4 (implausible) | 0 (exact return) | 0.67 (plausible) |

The fallback fires on 100% of M07 queries and on 0.3% of natural queries.

- **Verdict:** the signature passes only with D11 routing, which is therefore part of the finalist.
- **What the stress results show:**
  - The HMM degrades more gracefully under heavy random loss (≥70%, last 600 s). This is its only robust advantage, and it is outside the natural-view decision.
  - Photo removal hurts most: M02 last-600 s MAE is 1080 s for D05.
- **Spec missing-modality guardrails:** neither arm meets them (no image < 525 s, no force < 550 s).

## 7. Failure-triage ledger (§7.5 order: data path first)

| # | Symptom | Diagnosis | Action |
|---|---|---|---|
| F1 | D00 elapsed 707.9 vs pipeline 747.63 | Lab used the mean of 8 tools (fit + monitor); the pipeline uses the 7 fit tools | Fixed; reproduced exactly |
| F2 | Stage-B smoke test: every lognormal expert predicted median ≈ 0 (MAE = −bias) | Missing output offset; unclipped standardised inputs; M07 predictions exploded | Output offset (fit log-mean/sd), inputs clipped to ±5, lr 1e-2, `ndtr` CDF. Synthetic check: MAE 150 at noise SD 200, coverage 0.9 |
| F3 | D04 mean NLL ≈ 29,600 | When predicted wear is already past 110 µm, every RUL sample is 0 and the fitted lognormal collapses (s = 1e-3). Dominated by T1 (2.6e5) and T9 (3.4e4) | Reporting defect only (decisions use MAE). D04 NLL is not used; experts give proper densities |
| F4 | D02 robust readout does not help RUL | Triage rule "D02 improves wear, D04 loses RUL": wear did not improve (force MAE worse 44.8 vs 41.6) | Ridge kept |
| F5 | D03 phase/lag rows raise late bias | Difference rows down-weight level information; late level matters most | Rejected |
| F6 | HMM entropy / occupancy check | No collapse (1.05/1.10 nats); inits agree; ordered locations | HMM is not broken: no fix; kill rule |
| F7 | Late optimism in every arm | Not caused by D10 (present in raw arms and the stored A1rwWF). D10 lowers it at an overall-MAE cost | Recorded as the open root cause; candidates in §8 |
| F8 | CPU contention on the shared laptop | Other Project 14 jobs at 100% load | 2 workers, BelowNormal priority |

## 8. Conclusions and next steps

1. **Project D's question (lab):** once wear level and an uncertain, shrunk rate are modelled, a 3-state forward CT-HMM adds likelihood (+0.14 nats per reading) but no detectable decision value. With 5 seeds: RUL MAE −10 s (CI −52 to +31); late-window MAE and coverage slightly worse; alarms only reach the elapsed clock. Negative result under the tie rule; keep the state-free predictor.
2. **Best honest upgrade: none over the stored WP09 path.** The best lab arm is 129 s behind A1rwWF on the same events (5 seeds, CI +33 to +217), with the caveat that it lacks the fusion vector `h`. Keep A1rwWF (+M3).
3. **Pipeline-only items left** (need Ruche, RCA iterations, `stage.py`, and owner approval where marked):
   - D01 completed folds.
   - A pipeline D05/D06 on the real fusion stream `h`. This is the only way the lab gap to A1rwWF can be attributed to the features rather than the model.
   - D07 (an invariant change).
   - D12 outer replay (a milestone; outer read needs approval).
4. **Most valuable open problem: late optimism.** Its signature is a last-300 s bias of +400 to +900 s across all arms. The Kalman endpoint filter is the only arm inside the bias guardrail, so a late-gated filter (high-innovation gating, §7.5) is the natural next experiment.

## 9. Artefacts and reproduction

- Code: `rca_analysis/d_lab/` (`common.py`, `rate.py`, `hmm.py`, `experts.py`, `stage_a.py`, `stage_b.py`, `stage_c_stress.py`).
- Results:
  - `results/stage_a.json`
  - `results/stage_b_screen.json`
  - `results/stage_b_seeds5.json`
  - `results/stage_c_stress.json` (full stress matrix; log `stage_c_stress.log`)
  - logs `stage_a.log`, `stage_b_screen.log`, `stage_b_seeds5.log`
- **§2.3 export:** `results/predictions_screen.jsonl`, 2,856 rows (1,428 inner validation events × {D05-statefree, D06-hmm[ct]}, natural view). Fields:
  - dataset, group, tool, fold, rotation, arm, event_id, tau_s, endpoint;
  - wear_loc_um / wear_scale_um, rate_um_per_ks / rate_sd;
  - state_probs, rul_median/mean/q05/q95_s, risk300/600, alarm;
  - evidence_age_s, support, fallback_reason, valid.

  Fields not modelled are `null` (mechanism_probs, anomaly_score, modality_contributions).
- Commands (p14-lab environment, laptop, BelowNormal priority):

```
python -B -m rca_analysis.d_lab.stage_a --workers 2
python -B -m rca_analysis.d_lab.stage_b --readout ridge --seeds 0 --hmm-steps 100 --tag screen --workers 2
python -B -m rca_analysis.d_lab.stage_b --readout ridge --seeds 0,1,2,3,4 --hmm-steps 100 --tag seeds5 --workers 2 --light
python -B -m rca_analysis.d_lab.stage_c_stress --workers 2
```

**Training budget.** It mirrors §7.5 in lab units:

- HMM: 100 full-batch gradient steps × 3 initialisations, with monitor-likelihood selection.
- Experts: ≤ 400 steps with patience 40 on monitor NLL; the median best step is 14–25.
- No joint refinement.
- No stacked corrections by default.
- True wear never initialises a test state: anchors and bands come from fit tools only.
- Filtering is strictly causal; there is no backward smoothing.
