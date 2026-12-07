# Tool lab results (inner out-of-fold, outer fold 0 source rotations)

Equal-tool MAE in seconds; deltas are paired over tools with a 1000-resample bootstrap 95 % interval (descriptive: fits share source data). Lower is better.

## nonastreda

| arm | equal-tool MAE | vs P [95 %] | vs constant | tools better than P |
|---|---:|---|---|---:|
| constant | 1,034 | +202 [+20, +378] | ref | 2/8 |
| U | 887 | +55 [-22, +131] | -147 | 2/8 |
| P | 832 | ref | -202 | - |
| C | 906 | +75 [-21, +148] | -128 | 1/8 |
| CP | 862 | +30 [-25, +76] | -172 | 1/8 |
| SP | 878 | +47 [-64, +188] | -156 | 4/8 |
| XP | 874 | +43 [-70, +222] | -159 | 4/8 |
| R | 933 | +102 [-6, +213] | -101 | 2/8 |

**Shift (MMD, ops <= 4, bank features).** 3/8 tool-rotations differ at p < 0.05; Spearman(MMD, P error) = -0.17 (p = 0.69).

**CORAL prefix adaptation (P arm).** mean MAE over tool-rotations: P 832, mean-shift 944, CORAL 1,015.

| 90 % interval | mean tool coverage | worst tool | median relative width |
|---|---:|---:|---:|
| pooled | 87.0% | 60.9% | 3.37 |
| mondrian_op | 75.3% | 4.3% | 2.36 |
| mondrian_pred | 81.3% | 30.4% | 2.68 |

**Label-free early offset (log1p scale, follow-up 1; operations <= 4 only).**

| arm | equal-tool MAE |
|---|---:|
| P | 832 |
| P+mean | 844 |
| oracle | 677 |
| P+early | 1,309 |
| P+early+dur | 1,304 |
| P+level | 1,194 |
| P+slope | 996 |

P+early vs P+mean: +465 s [+12, +1,157], better on 2/8 tools; Spearman(predicted, true offset) = -0.14 (p = 0.74, n = 8). sigma_b 0.629 -> 0.762 after the offset model (out of fold). **Lever under the registered rule: no.**

| interval | mean tool coverage | worst tool | median relative width |
|---|---:|---:|---:|
| pooled | 87.0% | 60.9% | 3.37 |
| tool_level | 93.2% | 78.3% | 9.82 |
| tool_level_early | 95.4% | 87.8% | 11.54 |

**Label-free early offset (additive seconds, follow-up 2; operations <= 4 only).**

| arm | equal-tool MAE |
|---|---:|
| P | 832 |
| P+mean | 837 |
| oracle | 457 |
| P+early | 1,059 |
| P+early+dur | 1,097 |
| P+level | 999 |
| P+slope | 905 |

P+early vs P+mean: +222 s [+68, +373], better on 2/8 tools; Spearman(predicted, true offset) = -0.31 (p = 0.46, n = 8). sigma_b 775.688 -> 881.131 after the offset model (out of fold). **Lever under the registered rule: no.**

| interval | mean tool coverage | worst tool | median relative width |
|---|---:|---:|---:|
| pooled | 84.1% | 52.2% | 1.51 |
| tool_level | 99.2% | 95.7% | 2.17 |
| tool_level_early | 99.4% | 95.1% | 2.15 |

**Hierarchy (log RUL).** sigma_b = 0.593, sigma_e = 0.384, ICC = 0.70 (8 tools, 269 landmarks, REML).
- k = 3: later-event MAE zero-shot 1,052, partial pooling 655, no pooling 590 (8 tool-rotations)
- k = 5: later-event MAE zero-shot 1,029, partial pooling 611, no pooling 574 (8 tool-rotations)
- k = 10: later-event MAE zero-shot 969, partial pooling 530, no pooling 507 (8 tool-rotations)

**Pooled training (both datasets).** P-pooled 815 s; vs P -17 [-150, +108], better on 3/8 tools.

**RULix (zero training).** 987 s; vs P +155 [-76, +387]; vs constant -47 [-418, +348].

**Label definitions.** Wear threshold 70.6 um; censored: none.

| label | tools | lifetime range (s) | lifetime CV | elapsed MAE | P MAE | skill vs elapsed | ICC |
|---|---:|---|---:|---:|---:|---:|---:|
| current | 8 | 2,235-5,121 | 0.25 | 942 | 832 | +0.12 | 0.70 |
| wear_threshold | 8 | 1,407-3,115 | 0.24 | 451 | 606 | -0.34 | 0.58 |

Wear as the target (8 tools): P 16.2 um (R² 0.38) vs constant 21.3 um (R² -0.12).

Audit: 164 logged fits, no fit/query overlap, no validation tool in any fitted context.

## matwi

| arm | equal-tool MAE | vs P [95 %] | vs constant | tools better than P |
|---|---:|---|---|---:|
| constant | 1,629 | -1,142 [-2,360, -196] | ref | 8/13 |
| U | 2,236 | -535 [-1,174, -85] | +607 | 10/13 |
| P | 2,771 | ref | +1,142 | - |
| C | 1,960 | -811 [-1,997, +68] | +331 | 8/13 |
| CP | 1,952 | -819 [-2,018, +33] | +323 | 8/13 |
| SP | 2,880 | +109 [+20, +259] | +1,252 | 4/13 |
| XP | 2,715 | -56 [-334, +157] | +1,086 | 6/13 |
| R | 3,174 | +403 [-1,237, +2,242] | +1,545 | 9/13 |

**Shift (MMD, ops <= 4, bank features).** 12/13 tool-rotations differ at p < 0.05; Spearman(MMD, P error) = -0.18 (p = 0.55).

**CORAL prefix adaptation (P arm).** mean MAE over tool-rotations: P 2,771, mean-shift 1,859, CORAL 1,702.

| 90 % interval | mean tool coverage | worst tool | median relative width |
|---|---:|---:|---:|
| pooled | 81.8% | 27.0% | 7.15 |
| mondrian_op | 69.5% | 3.0% | 6.25 |
| mondrian_pred | 61.6% | 1.4% | 8.31 |

**Label-free early offset (log1p scale, follow-up 1; operations <= 4 only).**

| arm | equal-tool MAE |
|---|---:|
| P | 2,771 |
| P+mean | 3,732 |
| oracle | 23,895 |
| P+early | 2,494 |
| P+early+dur | 2,327 |
| P+level | 4,024 |
| P+slope | 2,380 |

P+early vs P+mean: -1,239 s [-3,344, +91], better on 7/13 tools; Spearman(predicted, true offset) = 0.42 (p = 0.16, n = 13). sigma_b 1.079 -> 1.251 after the offset model (out of fold). **Lever under the registered rule: no.**

| interval | mean tool coverage | worst tool | median relative width |
|---|---:|---:|---:|
| pooled | 81.8% | 27.0% | 7.15 |
| tool_level | 86.9% | 37.0% | 18.45 |
| tool_level_early | 88.3% | 38.0% | 20.40 |

**Label-free early offset (additive seconds, follow-up 2; operations <= 4 only).**

| arm | equal-tool MAE |
|---|---:|
| P | 2,771 |
| P+mean | 2,695 |
| oracle | 963 |
| P+early | 2,767 |
| P+early+dur | 2,702 |
| P+level | 2,756 |
| P+slope | 2,716 |

P+early vs P+mean: +72 s [-147, +344], better on 6/13 tools; Spearman(predicted, true offset) = 0.19 (p = 0.53, n = 13). sigma_b 1831.589 -> 2303.095 after the offset model (out of fold). **Lever under the registered rule: no.**

| interval | mean tool coverage | worst tool | median relative width |
|---|---:|---:|---:|
| pooled | 64.0% | 0.0% | 3.34 |
| tool_level | 72.4% | 0.0% | 3.51 |
| tool_level_early | 79.9% | 0.0% | 3.80 |

**Hierarchy (log RUL).** sigma_b = 0.853, sigma_e = 0.508, ICC = 0.74 (13 tools, 1212 landmarks, REML).
- k = 3: later-event MAE zero-shot 2,909, partial pooling 1,111, no pooling 1,011 (13 tool-rotations)
- k = 5: later-event MAE zero-shot 2,842, partial pooling 1,033, no pooling 991 (13 tool-rotations)
- k = 10: later-event MAE zero-shot 2,710, partial pooling 990, no pooling 968 (13 tool-rotations)

**Pooled training (both datasets).** P-pooled 2,613 s; vs P -158 [-517, +202], better on 10/13 tools.

**RULix (zero training).** 1,498 s; vs P -1,273 [-2,564, -315]; vs constant -131 [-314, +64].

**Label definitions.** Wear threshold 200.0 um; censored: Set01, Set06, Set09, Set10, Set13.

| label | tools | lifetime range (s) | lifetime CV | elapsed MAE | P MAE | skill vs elapsed | ICC |
|---|---:|---|---:|---:|---:|---:|---:|
| current | 13 | 2,736-11,343 | 0.45 | 1,715 | 2,771 | -0.62 | 0.74 |
| wear_threshold | 8 | 1,195-7,389 | 0.54 | 1,666 | 2,094 | -0.26 | 0.86 |

Wear as the target (13 tools): P 86.1 um (R² -0.62) vs constant 75.4 um (R² -0.12).

Audit: 169 logged fits, no fit/query overlap, no validation tool in any fitted context.
