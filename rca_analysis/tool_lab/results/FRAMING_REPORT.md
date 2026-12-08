# Label study: framings A, B, D (registered in LABEL_REGISTRATION.md)

Inner out-of-fold, outer fold 0 source tools. MAE in seconds over uncensored validation tools (equal-tool); skill = 1 - MAE / MAE(KM-elapsed); C = cross-tool concordance at matched operation; cov = 80 % interval coverage; hinge = censored-tool lower-bound violation (s). Paired intervals are descriptive.

## nonastreda

### W = 90 um: censored none; lifetime CV 0.23

| arm | MAE | early / mid / late | skill | vs KM [95 %] | C | cov | hinge |
|---|---:|---|---:|---|---:|---:|---:|
| KM-elapsed | 659 | 706 / 706 / 564 | +0.00 | ref | 0.31 | - | - |
| constant | 831 | 1,068 / 397 / 1,021 | -0.26 | +172 [-70, +375] | 0.38 | - | - |
| P-direct | 809 | 863 / 732 / 827 | -0.23 | +151 [-70, +407] | 0.44 | - | - |
| A-est | 806 | 681 / 973 / 752 | -0.22 | +148 [-27, +310] | 0.35 | 18% | - |
| A-meas | 403 | 623 / 389 / 206 | +0.39 | -255 [-406, -68] | 0.71 | 58% | - |
| B-weibull | 826 | 1,199 / 597 / 695 | -0.25 | +167 [-5, +335] | 0.39 | 67% | - |
| RULix | 757 | 648 / 619 / 1,001 | -0.15 | +98 [-203, +388] | 0.34 | - | - |
| D-capped | 784 | 1,261 / 585 / 520 | -0.19 | +125 [-182, +391] | 0.43 | - | - |

D-capped: capped-metric MAE 353 vs its uncapped 784; P-direct capped-metric 330; early third D 1,261 vs P-direct 863.

### W = 110 um (primary): censored none; lifetime CV 0.17

| arm | MAE | early / mid / late | skill | vs KM [95 %] | C | cov | hinge |
|---|---:|---|---:|---|---:|---:|---:|
| KM-elapsed | 724 | 766 / 766 / 638 | +0.00 | ref | 0.29 | - | - |
| constant | 1,067 | 1,324 / 483 / 1,547 | -0.47 | +342 [+115, +510] | 0.35 | - | - |
| P-direct | 763 | 808 / 777 / 774 | -0.05 | +39 [-301, +334] | 0.36 | - | - |
| A-est | 888 | 879 / 1,050 / 787 | -0.23 | +163 [-98, +394] | 0.27 | 15% | - |
| A-meas | 379 | 482 / 395 / 252 | +0.48 | -345 [-521, -146] | 0.74 | 58% | - |
| B-weibull | 802 | 1,106 / 590 / 775 | -0.11 | +78 [-231, +333] | 0.44 | 73% | - |
| RULix | 674 | 590 / 629 / 1,031 | +0.07 | -50 [-268, +136] | 0.32 | - | - |
| D-capped | 925 | 1,562 / 704 / 561 | -0.28 | +200 [-154, +457] | 0.48 | - | - |

D-capped: capped-metric MAE 338 vs its uncapped 925; P-direct capped-metric 297; early third D 1,562 vs P-direct 808.

### W = 130 um: censored none; lifetime CV 0.16

| arm | MAE | early / mid / late | skill | vs KM [95 %] | C | cov | hinge |
|---|---:|---|---:|---|---:|---:|---:|
| KM-elapsed | 646 | 685 / 685 / 572 | +0.00 | ref | 0.26 | - | - |
| constant | 1,281 | 1,567 / 572 / 1,660 | -0.98 | +635 [+352, +883] | 0.27 | - | - |
| P-direct | 850 | 917 / 857 / 788 | -0.32 | +204 [-116, +478] | 0.37 | - | - |
| A-est | 978 | 938 / 1,091 / 918 | -0.51 | +332 [+73, +623] | 0.29 | 22% | - |
| A-meas | 452 | 613 / 506 / 265 | +0.30 | -194 [-425, +35] | 0.68 | 46% | - |
| B-weibull | 903 | 1,235 / 703 / 779 | -0.40 | +257 [-34, +510] | 0.43 | 73% | - |
| RULix | 758 | 660 / 617 / 1,056 | -0.17 | +112 [-106, +333] | 0.32 | - | - |
| D-capped | 1,058 | 1,746 / 817 / 577 | -0.64 | +412 [+21, +743] | 0.41 | - | - |

D-capped: capped-metric MAE 404 vs its uncapped 1,058; P-direct capped-metric 389; early third D 1,746 vs P-direct 917.

**Wear-state estimation (validation tools).** calibrated estimate MAE 17.5 um (R² 0.65) vs constant 30.7 um (R² -0.02).

**D on current labels.** P-direct uncapped 832 (early 1,068); D-capped uncapped 942 (early 1,390), capped-metric 398 vs P-direct capped-metric 336.

**Sensitivity (primary W).** {"no_interpolation": {"mean_abs_shift_s": 262.75640383500826, "censored": []}}

**A diagnostics per rotation.** r0: c=1.5, beta=0.91, sigma_est=8.8, sigma_meas=9.9; r1: c=1.5, beta=0.79, sigma_est=6.2, sigma_meas=10.0; r2: c=1.5, beta=0.98, sigma_est=8.7, sigma_meas=9.5; r3: c=1.5, beta=0.95, sigma_est=4.9, sigma_meas=8.6

## matwi

### W = 150 um: censored Set06, Set09, Set10; lifetime CV 0.59

| arm | MAE | early / mid / late | skill | vs KM [95 %] | C | cov | hinge |
|---|---:|---|---:|---|---:|---:|---:|
| KM-elapsed | 1,537 | 1,549 / 1,549 / 1,513 | +0.00 | ref | 0.42 | - | 2,490 |
| constant | 1,025 | 1,410 / 793 / 882 | +0.33 | -512 [-1,308, +282] | 0.45 | - | 2,419 |
| P-direct | 1,152 | 1,318 / 1,177 / 953 | +0.25 | -385 [-1,177, +423] | 0.66 | - | 2,245 |
| A-est | 10,857 | 6,080 / 12,339 / 13,864 | -6.06 | +9,320 [+1,531, +17,058] | 0.39 | 11% | 3,157 |
| A-meas | 1,476 | 1,184 / 1,491 / 1,743 | +0.04 | -60 [-1,198, +1,173] | 0.83 | 47% | 502 |
| B-weibull | 1,262 | 1,589 / 1,111 / 1,082 | +0.18 | -275 [-1,086, +521] | 0.58 | 58% | 2,431 |
| RULix | 1,308 | 1,333 / 1,165 / 1,420 | +0.15 | -229 [-793, +288] | 0.40 | - | 2,271 |
| D-capped | 1,117 | 1,391 / 1,060 / 891 | +0.27 | -420 [-1,311, +432] | 0.61 | - | 2,687 |

D-capped: capped-metric MAE 782 vs its uncapped 1,117; P-direct capped-metric 815; early third D 1,391 vs P-direct 1,318.

### W = 200 um (primary): censored Set01, Set06, Set09, Set10, Set13; lifetime CV 0.55

| arm | MAE | early / mid / late | skill | vs KM [95 %] | C | cov | hinge |
|---|---:|---|---:|---|---:|---:|---:|
| KM-elapsed | 2,738 | 2,800 / 2,800 / 2,631 | +0.00 | ref | 0.36 | - | 1,032 |
| constant | 1,283 | 1,676 / 956 / 1,260 | +0.53 | -1,454 [-2,861, -130] | 0.34 | - | 1,452 |
| P-direct | 2,145 | 2,230 / 2,168 / 2,082 | +0.22 | -593 [-2,361, +1,139] | 0.41 | - | 1,487 |
| A-est | 21,386 | 13,802 / 24,606 / 25,781 | -6.81 | +18,648 [+10,743, +25,584] | 0.44 | 6% | 577 |
| A-meas | 2,855 | 1,749 / 3,649 / 3,143 | -0.04 | +117 [-2,441, +2,787] | 0.75 | 32% | 197 |
| B-weibull | 2,039 | 2,404 / 1,838 / 1,921 | +0.26 | -698 [-1,950, +468] | 0.43 | 66% | 997 |
| RULix | 1,663 | 1,854 / 1,716 / 1,457 | +0.39 | -1,075 [-2,214, -45] | 0.33 | - | 1,440 |
| D-capped | 1,602 | 1,745 / 1,594 / 1,509 | +0.41 | -1,136 [-2,684, +275] | 0.42 | - | 1,703 |

D-capped: capped-metric MAE 1,093 vs its uncapped 1,602; P-direct capped-metric 1,162; early third D 1,745 vs P-direct 2,230.

### W = 250 um: censored Set01, Set04, Set06, Set09, Set10, Set11, Set13, Set15; lifetime CV 0.71

| arm | MAE | early / mid / late | skill | vs KM [95 %] | C | cov | hinge |
|---|---:|---|---:|---|---:|---:|---:|
| KM-elapsed | 5,514 | 5,711 / 5,685 / 5,201 | +0.00 | ref | 0.59 | - | 510 |
| constant | 1,575 | 2,080 / 1,317 / 1,440 | +0.71 | -3,939 [-5,793, -1,856] | 0.47 | - | 1,056 |
| P-direct | 1,592 | 1,941 / 1,493 / 1,477 | +0.71 | -3,922 [-5,932, -1,614] | 0.34 | - | 1,474 |
| A-est | 18,931 | 13,894 / 20,899 / 21,899 | -2.43 | +13,417 [+4,168, +22,612] | 0.48 | 4% | 172 |
| A-meas | 3,142 | 2,551 / 3,421 / 3,520 | +0.43 | -2,372 [-5,133, +814] | 0.75 | 24% | 143 |
| B-weibull | 29,837 | 34,169 / 26,984 / 28,408 | -4.41 | +24,323 [-1,766, +58,499] | 0.34 | 32% | 279 |
| RULix | 2,129 | 2,367 / 2,365 / 1,752 | +0.61 | -3,385 [-5,429, -1,321] | 0.39 | - | 1,039 |
| D-capped | 1,457 | 2,083 / 1,297 / 1,135 | +0.74 | -4,057 [-6,144, -1,713] | 0.37 | - | 1,524 |

D-capped: capped-metric MAE 999 vs its uncapped 1,457; P-direct capped-metric 1,134; early third D 2,083 vs P-direct 1,941.

**Wear-state estimation (validation tools).** calibrated estimate MAE 78.9 um (R² -0.34) vs constant 73.5 um (R² -0.12).

**D on current labels.** P-direct uncapped 2,771 (early 2,836); D-capped uncapped 1,627 (early 2,315), capped-metric 782 vs P-direct capped-metric 888.

**Sensitivity (primary W).** {"no_interpolation": {"mean_abs_shift_s": 54.34942593333335, "censored": ["Set01", "Set06", "Set09", "Set10", "Set13"]}, "all_wear_types": {"mean_abs_shift_s": 29.193916666666667, "censored": ["Set01", "Set06", "Set09", "Set10", "Set13"], "arms": {"KM-elapsed": 2708.3744746857137, "constant": 1270.67779125897, "P-direct": 2093.5020119072024, "A-est": 21995.929361377493, "A-meas": 5843.868370940868, "B-weibull": 2124.2608821469516, "D-capped": 1568.7132470753365}}}

**A diagnostics per rotation.** r0: c=1.0, beta=-0.58, sigma_est=4.1, sigma_meas=20.6; r1: c=1.0, beta=0.54, sigma_est=9.1, sigma_meas=25.6; r2: c=1.0, beta=-0.43, sigma_est=1.8, sigma_meas=23.6; r3: c=1.0, beta=-0.13, sigma_est=3.3, sigma_meas=23.0
