# A1rwWF under protocol v8 (Nonastreda leave one tool out): full metrics report

RCA iteration IT-006, 2026-12-11. Model: **A1rwWF** = A1rw + wear-rate pathway (A1rwW) + learned life filter
(`wp09/life_filter.py`, with the IT-006 padding fix 69ad3ee). Protocol v8: 10 outer folds, each tests one held-out
tool and refits on the other 9. Each fold has 4 inner rotations: 7 fit tools, 1 validation tool and 1 monitor tool.
All MAE values are **equal-tool means in seconds**, natural view, Nonastreda only. v7 and v8 numbers are not
comparable.

Sources: run ids below, `docs/v8/A1rwWF/metrics.json` (inner + outer, all 10 folds),
`docs/v8/{A1rw,A1rwW,A1rwWF}/posthoc.json` (paired inner, folds 0-6), `rca_analysis/v8_env.sh` (f92d7df).

## 1. Scope and what was run

| fold | test tool | A1rwWF run (inner0-3 + refit) | paired inner run (A1rw, A1rwW, A1rwWF) |
|---|---|---|---|
| 0 | T9 | IT-006-proxy-656c16a-1210-100133 | IT-006-proxy-69ad3ee-1210-035719 |
| 1 | T10 | IT-006-proxy-e2a93fc-1210-100502 | IT-006-proxy-cb49292-1210-035757 |
| 2 | T3 | IT-006-proxy-e859c40-1210-100748 | IT-006-proxy-cd273a7-1210-035811 |
| 3 | T2 | IT-006-proxy-c3bc2e7-1210-100947 | IT-006-proxy-4dd1669-1210-035833 |
| 4 | T6 | IT-006-proxy-b5272fd-1210-101202 | IT-006-proxy-1c97069-1210-035842 |
| 5 | T4 | IT-006-proxy-0ae1af1-1210-101459 | IT-006-proxy-24aef00-1210-035909 |
| 6 | T1 | IT-006-proxy-d969298-1210-101709 | IT-006-proxy-9265f68-1210-035931 |
| 7 | T7 | IT-006-proxy-4de04e5-1210-102005 | - (cancelled, owner 2026-12-10) |
| 8 | T5 | IT-006-proxy-b896fc6-1210-102222 | - (cancelled) |
| 9 | T8 | IT-006-proxy-a9b4f39-1210-102645 | - (cancelled) |

On 2026-12-10 the owner kept only the A1rwWF runs. As a result:

- **A1rwWF vs A1rw and A1rwW (paired inner):** folds 0-6 only, which is 28 validation tool-fold pairs over all 10 tools.
- **A1rwWF alone (inner and outer):** all 10 folds. The outer read has **no same-protocol A1rw reference**, so it
  compares A1rwWF only with the elapsed-life control.

Determinism: the inner A1rwWF fits inside the refit-capable runs reproduce the separate inner runs exactly. For
example, fold 0 MAE is 484.9 vs 484.9 and fold 6 is 490.4 vs 490.4.

## 2. Integrity

- Split audit (`leakage_ok`) passed on all 17 runs (7 paired inner + 10 A1rwWF).
- Fits: 50/50 A1rwWF fits completed (5 per run), with 0 failures and the crosscheck ok.
- Causality probe, A1rwWF runs: status ok on all 10. The largest difference was 0.0023 s (fold 8).
- Causality probe, paired inner runs: 6 of 7 are flagged LEAK (69ad3ee, cb49292, cd273a7, 1c97069, 24aef00,
  9265f68).
  - **Every flag is on the unchanged reference arm A1rw.** None is on A1rwW or A1rwWF.
  - The differences are 6.6e-5 to 3.0e-3 s on a passage time of about 1000 s, so on the order of 1e-6 relative,
    the probe's tolerance.
  - The same pattern appeared on A1rw in IT-001 and IT-003. It is treated as float32 noise (hypothesis H-007), but
    that has not been proven: a discriminating float64 test is still pending.
  - Because of these flags, `ledger.py evaluate` returns INVALID. The other reasons it gives are the 3 known test
    failures and the owner-approved v8 `outer_folds` key (DECISIONS.md, 2026-12-09).
- Tests: the suite run on the IT-006 code had 187 tests. The only failures were the 3 known environment failures
  (hub snapshot, prefetch on a compute node, per-fit lock). Every tests job is therefore marked FAILED by design.
  New test: `tests/unit/test_wp09_life_filter.py::test_padded_batch_has_finite_gradients`, which fails before the
  padding fix and passes after it.
- Outer test: read once for A1rwWF, after the inner decision had been recorded in the ledger. This is a counted test
  peek (DECISIONS.md, 2026-12-11), and no choice was made on outer numbers.

## 3. Decision on inner out-of-fold data (folds 0-6, paired)

### 3.1 Equal-tool comparison over 10 validation tools (`rca_analysis/v8_compare.py`)

| arm | MAE | first third | mid third | last third | last 600 s | bias | MAPE | bias~life corr |
|---|---|---|---|---|---|---|---|---|
| A1rw | 615 | 793 | 600 | 516 | 591 | -46 | 112.7% | -0.83 |
| A1rwW | 524 | 683 | 488 | 458 | 538 | -21 | 107.0% | -0.93 |
| **A1rwWF** | **488** | 679 | 436 | 365 | 425 | +5 | 89.6% | -0.93 |
| elapsed life | 745 | | | | | | | |

Paired by tool (bootstrap 95% CI):

| contrast | MAE | first third | last third | last 600 s |
|---|---|---|---|---|
| A1rwWF − A1rw | **−127 [−191, −61], 9/10 tools** | −114 [−196, −23], 9/10 | −151 [−324, −20], 7/10 | −167 [−355, −19], 7/10 |
| A1rwW − A1rw | −91 [−153, −28], 9/10 | −110 [−168, −51], 9/10 | −58 [−134, +36], 8/10 | −53 [−158, +62], 6/10 |

**Decision rule** (≥ 20 s better than A1rw on inner, ≥ 6/10 tools improved): **met** by A1rwWF (−127 s, 9/10).

Per-tool inner MAE (A1rw / A1rwW / A1rwWF):

| | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 | T10 |
|---|---|---|---|---|---|---|---|---|---|---|
| A1rw | 828 | 732 | 367 | 568 | **688** | 595 | 544 | 426 | 406 | 994 |
| A1rwW | 650 | 471 | 342 | 374 | 812 | 515 | 446 | 327 | 368 | 930 |
| A1rwWF | 677 | 432 | 301 | 290 | **778** | 461 | 438 | 283 | 321 | 904 |

### 3.2 Run-level metrics (fold means over folds 0-6, `.rca/runs/<id>/metrics.json`)

| arm | MAE | first-passage MAE | skill vs elapsed | near-end MAE | NLL | cov90 | gen. ratio | gen. gap s | mean view MAE | worst view MAE | J |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A1rw | 621 | 1666 | 0.051 | 643 | 8.29 | 0.825 | 1.70 | 281 | 720 | 1069 | 1061 |
| A1rwW | 515 | 1490 | 0.213 | 588 | 8.18 | 0.940 | 1.48 | 205 | 655 | 980 | 912 |
| **A1rwWF** | **482** | **1484** | **0.266** | **451** | **8.13** | **0.947** | **1.47** | **191** | **628** | **940** | **880** |

A1rwWF is the best of the three arms on every listed metric. Its 90% coverage is closest to nominal (A1rw 0.825 is
under-covered), and the composite objective J falls by 181 (−17%) against A1rw.

### 3.3 Caveat: post-hoc filtering closes most of the gap

The M3 constant-gain RUL-clock filter was chosen per outer fold by nested inner leave-one-tool-out
(`final_compare.py inner`, folds 0-6). With it:

| | A1rw+M3 | A1rwW+M3 | A1rwWF | A1rwWF+M3 | elapsed |
|---|---|---|---|---|---|
| inner MAE | 505 | **456** | 488 | 489 | 745 |
| MAPE | 60.5% | 63.7% | 89.6% | 75.0% | 112.9% |

- The learned life filter in A1rwWF gives about what M3 gives to the other arms, and M3 adds nothing to A1rwWF.
- Against filtered references, A1rwWF beats A1rw+M3 by only 17 s, which is below the 20 s threshold.
- **A1rwW+M3 is 32 s better than A1rwWF.**

So the wear-rate pathway is the robust gain (−91 s raw, and −49 s after M3 on both). The learned filter has not yet
beaten a simple post-hoc filter. A1rwWF is presented because the owner chose it, and it is the only arm with outer
refits. A same-protocol outer check of A1rwW+M3 needs the cancelled A1rwW refits.

## 4. A1rwWF on all 10 folds: inner vs outer

### 4.1 Point accuracy by life stage (equal-tool MAE / bias, s)

| subset | inner A1rwWF | inner A1rwWF+M3 | inner elapsed | outer A1rwWF | outer A1rwWF+M3 | outer elapsed |
|---|---|---|---|---|---|---|
| overall | 526 / +16 | 525 / −11 | 748 / +32 | **503 / −56** | 520 / −38 | 701 / +44 |
| first third | 696 / −59 | 699 / −67 | 799 | 676 / −120 | 674 / −76 | 745 |
| middle third | 505 / −46 | 521 / −46 | 798 | 502 / −85 | 532 / −50 | 745 |
| last third | 389 / +208 | 368 / +129 | 641 | 355 / +121 | 369 / +82 | 610 |
| last 600 s (near end) | 434 / +409 | 361 / +290 | 519 | 330 / +294 | 298 / +219 | 493 |
| last 300 s | 563 / +563 | 438 / +428 | 538 | 405 / +405 | 340 / +317 | 516 |

On all 10 folds, inner LOTO chooses M3 by 1 s (525 vs 526). That is a tie, and on folds 0-6 it chose raw M0. The
pre-declared inner choice is therefore **A1rwWF+M3**:

- outer MAE **520 s vs elapsed 701 s**
- paired −181 [−360, +14], 6/10 tools

Raw A1rwWF scores 503 s on outer (−198 [−415, +30], 6/10). Both CIs include 0 at the 10-tool level. The last third
is significant: −255 [−479, −10], 7/10.

### 4.2 Paired against elapsed life (95% CI, tools improved)

| contrast | inner overall | inner last third | inner last 600 s | outer overall | outer last third | outer last 600 s |
|---|---|---|---|---|---|---|
| A1rwWF − elapsed | −222 [−402, −42] 6/10 | −252 [−433, −64] 8/10 | −85 [−268, +91] 6/10 | −198 [−415, +30] 6/10 | −255 [−479, −10] 7/10 | −162 [−364, +37] 7/10 |
| A1rwWF+M3 − elapsed | −222 [−383, −62] 6/10 | −273 [−458, −88] 8/10 | −158 [−347, +21] 7/10 | −181 [−360, +14] 6/10 | −241 [−446, −16] 7/10 | −195 [−374, −16] 7/10 |
| M3 − raw | −1 [−32, +30] | −21 [−63, +22] | −73 [−123, −30] 9/10 | +17 [−28, +81] | +14 [−35, +66] | −32 [−72, +6] 7/10 |

### 4.3 Per-tool MAE, all 10 folds

Inner: validation-tool OOF, averaged over every fold in which the tool validated. Outer: the fold that holds the tool out.

| tool | inner A1rwWF | inner elapsed | outer A1rwWF | outer A1rwWF+M3 | outer elapsed |
|---|---|---|---|---|---|
| T1 | 677 | 917 | 634 | 627 | 887 |
| T2 | 399 | 213 | 443 | 432 | **75** |
| T3 | 477 | 1039 | 323 | 596 | 1017 |
| T4 | 290 | 138 | 308 | 230 | **162** |
| T5 | 873 | 1545 | 1019 | 1042 | 1563 |
| T6 | 461 | 719 | 339 | 353 | 687 |
| T7 | 438 | 801 | 364 | 364 | 785 |
| T8 | 330 | 314 | 292 | 292 | 281 |
| T9 | 302 | 258 | 387 | 320 | **93** |
| T10 | 1014 | 1533 | 918 | 942 | 1455 |

- **Large gains:** A1rwWF wins big on the tools with long or irregular lives (T1, T3, T5, T6, T7, T10).
- **Losses to elapsed life:** it loses on T2, T4 and T9, whose lives sit close to the fleet average, so elapsed life
  is already almost exact for them (75-162 s on outer). It ties on T8.
- **Concentration:** 56% of the inner gain over elapsed comes from the best 2 tools.

### 4.4 Uncertainty: coverage and NLL

| interval | inner cov % (width s) overall | last third | last 600 s | outer cov % (width s) overall | last third | last 600 s |
|---|---|---|---|---|---|---|
| raw q05-q95 | 94.8 (3773) | 78.2 | 71.3 | 94.4 (2505) | 78.6 | 75.0 |
| conformal (inner-fitted) | 90.8 (3032) | 69.1 | 57.0 | 83.2 (2020) | 66.8 | 61.2 |
| M3 + Mondrian conformal, floored | 95.9 (3253) | 90.7 | 86.7 | 87.1 (2223) | 74.5 | 76.0 |

- **Overall:** the raw 90% interval is slightly conservative, 94-95% on both inner and outer.
- **Near end:** it under-covers late in life (71-79%), because the misses fall below the interval. The model is
  late-life optimistic (bias +294 s outer in the last 600 s).
- **Raw intervals by tool:** worst inner coverage is T5 (85%) overall and T4 in the last third.
- **Mondrian conformal** repairs the inner late coverage (91%), but only partly on outer (75-76%).
- **NLL (inner, run-level):** 8.13 mean over 10 folds (7.85-8.31). Outer NLL and outer first-passage MAE are not
  produced by `a1rw_report.py` for v8 and are not reported.

### 4.5 Run-level inner metrics per fold (A1rwWF, all 10 folds)

| fold | MAE | first-passage MAE | elapsed MAE | skill | near-end MAE | NLL | cov90 | width s | gen. ratio | gen. gap s | train-tool MAE | mean view | worst view | J | bias | tools beating elapsed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 485 | 1722 | 887 | 0.454 | 447 | 8.31 | 0.963 | 4260 | 1.07 | 133 | 352 | 691 | 1040 | 950 | −204 | 3/4 |
| 1 | 405 | 1554 | 541 | 0.250 | 351 | 8.19 | 0.965 | 4040 | 1.12 | 153 | 252 | 566 | 785 | 847 | −152 | 2/4 |
| 2 | 531 | 1457 | 417 | −0.272 | 514 | 8.07 | 0.955 | 4390 | 1.35 | 218 | 313 | 664 | 924 | 970 | +195 | 1/4 |
| 3 | 449 | 1698 | 569 | 0.210 | 357 | 8.03 | 0.980 | 3600 | 1.53 | 179 | 270 | 637 | 920 | 962 | −88 | 3/4 |
| 4 | 480 | 1330 | 904 | 0.469 | 541 | 8.28 | 0.903 | 4060 | 1.77 | 191 | 289 | 616 | 977 | 793 | +312 | 4/4 |
| 5 | 530 | 1259 | 950 | 0.442 | 579 | 8.19 | 0.911 | 3510 | 1.95 | 259 | 271 | 649 | 1000 | 811 | +324 | 4/4 |
| 6 | 490 | 1368 | 708 | 0.307 | 369 | 7.85 | 0.955 | 3330 | 1.52 | 199 | 291 | 573 | 938 | 823 | +70 | 3/4 |
| 7 | 663 | 1392 | 950 | 0.302 | 420 | 8.03 | 0.961 | 3760 | 1.93 | 329 | 335 | 760 | 1060 | 969 | +53 | 3/4 |
| 8 | 672 | 1415 | 784 | 0.143 | 456 | 8.29 | 0.936 | 3950 | 1.51 | 272 | 400 | 726 | 1080 | 971 | −115 | 3/4 |
| 9 | 555 | 1537 | 767 | 0.277 | 309 | 8.04 | 0.951 | 2820 | 1.26 | 268 | 287 | 657 | 961 | 914 | −236 | 3/4 |
| **mean** | **526** | **1473** | 748 | **0.258** | **434** | **8.13** | **0.948** | 3773 | **1.50** | **220** | 306 | **654** | **968** | **901** | +16 | 29/40 |

- **Generalization:** the ratio of prediction-tool to training-tool MAE is 1.50 (range 1.07-1.95) and the gap is
  220 s. The model still fits its training tools markedly better (306 s), so overfitting to tool identity remains the
  main headroom.
- **First passage:** first-passage MAE (1473 s) is far worse than the mixture forecast (526 s) and worse than
  elapsed life. The first-passage head of the HMM is not yet competitive.

### 4.6 Missing-modality robustness (outage views)

Equal-tool MAE in s. The inner column is the mean of the run-level view MAEs on the feed view.

| view | inner | outer (bias) |
|---|---|---|
| all modalities (FIT) | 526 | 503 (−56) |
| no image (FT) | 575 | 555 (−180) |
| no text (FI) | 674 | 582 (+138) |
| no force (IT) | 642 | 585 (−195) |
| force only | 705 | 626 (−40) |
| image only | 711 | 709 (−64) |
| text only | 683 | 642 (−276) |
| nothing | - | 877 (+88) |

- Mean view MAE is 654 inner, and the worst view averages 968 inner.
- Losing any one modality (FT, FI, IT) keeps outer MAE below elapsed life (701 s), at a cost of 52-82 s.
- Image only (709 s) is the weakest view and the only single-modality view above elapsed life.
- With physical-view text (stale report), inner MAE is 867.

### 4.7 Operational view (outer, replace when predicted RUL ≤ threshold)

| policy | missed | premature | median lead s | mean discarded life s | pass precision | pass recall | pass FPR |
|---|---|---|---|---|---|---|---|
| A1rwWF | 2 | 7 | 1668 | 1744 | 0.245 | 0.889 | 0.334 |
| A1rwWF+M3 | 2 | 7 | 1356 | 1698 | 0.251 | 0.889 | 0.314 |
| elapsed life | 2 | 6 | 1516 | 1749 | 0.247 | 0.889 | 0.310 |

Operationally, A1rwWF is not yet better than elapsed life as a replacement trigger. Its gains are mid-life point
accuracy, not the end-of-life decision.

## 5. Weaknesses and open items

1. **T5 (long-life tool).**
   - Inner: A1rwWF 778 vs A1rw 688 on folds 0-6, worse in 3/3 folds.
   - Outer: 1019 s, still better than elapsed (1563).
   - The wear-rate pathway shortens predicted life on the longest-lived tool (fleet prior pull).
2. **Late-life optimism.** Bias in the last 600 s is +294 s outer and +409 inner. The coverage misses are one-sided
   (forecasts are too high). The early-warning metric with a log-RUL pinball term is planned as a follow-up.
3. **Tools with near-average life.** On T2, T4 and T9, elapsed life cannot be beaten by much. A1rwWF loses
   146-368 s there on outer.
4. **Learned filter vs post-hoc M3.** See §3.3: A1rwW+M3 (456) beats A1rwWF (488) on inner.
5. **First-passage head.** 1473 s inner, 2-3× the mixture MAE.
6. **H-007.** Probe differences of 2e-4 to 2.3e-3 s are flagged as noise. A discriminating float64 test is still
   pending.
7. **No outer A1rw reference under v8.** The owner cancelled the A1rw and A1rwW refits, so the outer read
   establishes A1rwWF against elapsed life only.

## 6. Exposure

- This is outer-test peek 4 overall: ledger milestones 2, plus the owner-run IT-003 peek, plus this one.
- It was owner-authorised for the IT-005 experiment, which continues as IT-006.
- It was read after the inner decision note was recorded in the RCA ledger (2026-12-11).
- No model, filter or threshold was selected on outer numbers. M3 was chosen by nested inner LOTO.

## 7. Independent review (rca-reviewer, `reviews/RCA-IT-006.md`): NEEDS_MORE

**What the reviewer confirmed:**
- Recomputed from the raw fit files, the numbers match: A1rw 614.9, A1rwW 523.6, A1rwWF 488.3.
- Pairing is like-for-like: same run, commit, seed and GPU model.
- Leaving out any one tool keeps the gain between −107 and −151 s.
- The sign test gives p = 0.011.
- A1rwWF beats A1rw on every modality view and on J.
- No selection used outer data.

**Why it did not approve:**
1. The causality probe flags LEAK on 6 of 7 paired runs, all on the reference arm A1rw (see §2), and H-007 is
   still unproven.
2. No tests job completed. One of the 3 "environment" failures is a checksum mismatch on the Mantis-8M encoder
   against the audited checkpoint. It has been present since IT-000 and bears on the pinned-encoder invariant.
3. Nothing logged shows the new test failing before the fix.

**Its other concerns:**
- **Claim scope:** the claim should be narrowed. The robust gain is the wear-rate pathway, and the learned filter
  is not shown to beat post-hoc M3 (§3.3).
- **Mechanism:** the predicted weaker bias~life correlation did not appear. It got stronger (−0.83 → −0.93), so
  H-006 is not confirmed.
- **Unreviewed code:** accepting A1rwWF bundles the IT-004/IT-005 code (ab1bbb2, 8daf846), which was never
  reviewed. The padding fix also changes behaviour on valid events: the gain features are detached and the
  variance clamp moves from 0 to 1.
- **Evidence limits:** one seed, and A1rw is missing on folds 7-9.

**Status:** this report documents the measurements. **IT-006 is not accepted.**
