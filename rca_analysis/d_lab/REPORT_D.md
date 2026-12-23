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

**Answer (seed 0 screen; 5-seed confirmation in §4).** No. The CT-HMM improves the likelihood of held-out wear readings (−5.20 vs −5.34 nats per observation) but does not improve held-out decisions:

| Decision measure | CT-HMM vs state-free expert |
|---|---|
| Equal-tool RUL MAE | +21 s worse (95% CI −60 to +101; 4/10 tools better; Holm p = 0.68) |
| Last 600 s | 580 vs 582 s |
| 90% coverage | 0.77 vs 0.80 |
| Alarms | better than state-free, but only tie the elapsed-life control |

The kill rule fires: D07 is stopped, the negative result is recorded, and the state-free expert (D05) is kept as the simpler predictor. No lab arm beats the stored WP09 path, so the honest recommendation is to keep A1rwWF (+M3) as the deployed model.

## 1. D-ledger

Abbreviations: OOF = out-of-fold; EB = empirical Bayes; PE = piecewise exponential.

| Run | Question | Status | Result (equal-tool inner MAE, s; 40 rotations, 10 tools) |
|---|---|---|---|
| D00 | Reproduce the frozen path | **Done, exact** | Stored A1rwWF: 40 units, 1,428 events, MAE 526.0323, bias 15.8539, max per-tool deviation 0.0 s. Elapsed control 747.6289 (mean endpoint of the 7 fit tools, as in the pipeline). Appendix I label diagnostics reproduced (MATWI 1526.46/1352.86; inspection P10/50/90 30.98/31.33/32.27; threshold table 90/110/130 µm exact) |
| D01 | Does W lead after completing folds? | **Stopped (scope)** | Needs A1rw, A1rwW and WF fits on Ruche. Only WF stored inner forecasts exist locally. WF raw 526 / M3 525 reproduced |
| D02 | Robust wear scales | **Done, rejected** | Student-t ν=4 IRLS + Huber readout: wear MAE F 44.8 / I 34.0 µm vs ridge 41.6 / 34.2. RUL via D04-eb: 755 vs 738 s. Ridge kept |
| D03 | Phase supervision | **Done, rejected** | Lag-1 / same-phase / lag-8 difference rows: 887 / 904 / 920 s vs 738 s, with larger late bias (+553 to +730 s in the last 600 s) |
| D04 | Shrinkage of the rate | **Done, adopted (EB)** | See below |
| D05 | Is state needed? (mandatory control) | **Done, finalist** | State-free lognormal MLP expert on the D04 descriptors: **644 s** (seed 0) |
| D06 | Fixed HMM vs CT-HMM | **Done, kill rule fires** | CT-HMM mixture 665, fixed-transition 664, CT-HMM posterior as shared-expert input 663 s; all worse than D05 (§3) |
| D07 | State count | **Stopped by the kill rule** | Would also change an invariant (needs the owner) |
| D08 | Output family | **Done, rejected** | PE survival (K = 8 + 300/600 s edges): 740 s; better late coverage (0.79 in the last 600 s) but worse early life (991 s) |
| D09 | Late over-prediction | **Done, partial** | Tail weight 1 + exp(−T/600): 665 s overall, last 600 s 524 (+431) vs 582 (+519) |
| D10 | Smoothing | **Done, rejected as default** | M3 on D05: 674 s overall but last 600 s 367 (+230). Kalman endpoint filter: 699 / 425 (+144). Each trades about 30–55 s of overall MAE for late accuracy. α and q are tuned on leave-one-fit-tool-out OOF predictions |
| D11 | Fail safe with no evidence | **Done, adopted** | Population fallback routing; the M07 signature passes (§6) |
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

## 3. Chapter 9 estimators: paired per-tool deltas (seed 0)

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

*Pending: `results/stage_b_seeds5.json`. Seeds 0–4 for D05 and D06-hmm[ct]. HMMs are deterministic per rotation, so the seeds vary only the experts. Seed 0 reproduces the screen exactly (rotation 0: 1028.043 / 946.6586).*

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
- Deviations from the spec:
  - M08 uses 3 fixed schedules per rate, not 10;
  - M11 is the one-operation photo delay only;
  - M17 combines burst, drift and delay on an unseen tool (LOTO), with no unseen condition.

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

1. **Project D's question (lab):** once wear level and an uncertain, shrunk rate are modelled, a 3-state forward CT-HMM adds likelihood (+0.14 nats per reading) but no decision value. RUL MAE, late bias and coverage show no gain; alarms only reach the elapsed clock. Negative result; keep the state-free predictor.
2. **Best honest upgrade: none over the stored WP09 path.** The lab state-free expert is 118 s behind A1rwWF on the same events (CI +11 to +226), with the caveat that it lacks the fusion vector `h`. Keep A1rwWF (+M3).
3. **Pipeline-only items left** (need Ruche, RCA iterations, `stage.py`, and owner approval where marked):
   - D01 completed folds.
   - A pipeline D05/D06 on the real fusion stream `h`. This is the only way the lab gap to A1rwWF can be attributed to the features rather than the model.
   - D07 (an invariant change).
   - D12 outer replay (a milestone; outer read needs approval).
4. **Most valuable open problem: late optimism.** Its signature is a last-300 s bias of +400 to +900 s across all arms. The Kalman endpoint filter is the only arm inside the bias guardrail, so a late-gated filter (high-innovation gating, §7.5) is the natural next experiment.

## 9. Artefacts and reproduction

- Code: `rca_analysis/d_lab/` (`common.py`, `rate.py`, `hmm.py`, `experts.py`, `stage_a.py`, `stage_b.py`).
- Results:
  - `results/stage_a.json`
  - `results/stage_b_screen.json`
  - `results/stage_b_seeds5.json` (pending)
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
```

**Training budget.** It mirrors §7.5 in lab units:

- HMM: 100 full-batch gradient steps × 3 initialisations, with monitor-likelihood selection.
- Experts: ≤ 400 steps with patience 40 on monitor NLL; the median best step is 14–25.
- No joint refinement.
- No stacked corrections by default.
- True wear never initialises a test state: anchors and bands come from fit tools only.
- Filtering is strictly causal; there is no backward smoothing.
