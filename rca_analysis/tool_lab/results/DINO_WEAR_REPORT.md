# Addendum 10.1: DINOv2 photo features as the wear sensor (Nonastreda)

| estimator | wear MAE (um) | R² | mean abs per-tool bias (um) | within-tool SD (um) |
|---|---:|---:|---:|---:|
| A-dino | 23.4 | 0.39 | 14.0 | 22.9 |
| A-dino-cls | 18.9 | 0.56 | 12.3 | 19.7 |

### W = 90 um

| arm | MAE (s) | early / mid / late | vs KM [95 %] | C | cov80 |
|---|---:|---|---|---:|---:|
| KM-elapsed | 659 | 706 / 706 / 564 | ref | 0.31 | - |
| A-meas | 403 | 623 / 389 / 206 | -255 [-406, -68] | 0.71 | 58% |
| A-dino | 1,048 | 1,285 / 1,219 / 647 | +389 [+119, +612] | 0.44 | 7% |
| A-dino-cls | 929 | 1,118 / 1,041 / 638 | +271 [+74, +463] | 0.50 | 7% |

### W = 110 um (primary)

| arm | MAE (s) | early / mid / late | vs KM [95 %] | C | cov80 |
|---|---:|---|---|---:|---:|
| KM-elapsed | 724 | 766 / 766 / 638 | ref | 0.29 | - |
| A-meas | 379 | 482 / 395 / 252 | -345 [-521, -146] | 0.74 | 58% |
| A-dino | 1,171 | 1,515 / 1,245 / 759 | +447 [+138, +785] | 0.35 | 20% |
| A-dino-cls | 1,019 | 1,286 / 1,074 / 670 | +295 [+31, +577] | 0.39 | 21% |

### W = 130 um

| arm | MAE (s) | early / mid / late | vs KM [95 %] | C | cov80 |
|---|---:|---|---|---:|---:|
| KM-elapsed | 646 | 685 / 685 / 572 | ref | 0.26 | - |
| A-meas | 452 | 613 / 506 / 265 | -194 [-425, +35] | 0.68 | 46% |
| A-dino | 1,190 | 1,590 / 1,094 / 881 | +544 [+300, +799] | 0.37 | 18% |
| A-dino-cls | 1,004 | 1,360 / 1,008 / 655 | +357 [+154, +568] | 0.31 | 23% |

**Registered rule (A-dino beats KM at 110 um, interval excludes 0, C > 0.5): not met.**