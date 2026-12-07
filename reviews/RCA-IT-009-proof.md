# RCA IT-009 (FUSION, H-005; user choice Q-007): modality dropout of training views. REJECTED

**Runs** (A1, 5 folds, seed 0, inner, gpua100, commit cb60d87):
- IT-009-proxy-cb60d87-1206-155221 delivered roles inner0 and inner2 (10 fits). Its array element 1 failed on the bad
  GPU node ruche-gpu16 before any fit started. Tests COMPLETED (tests/unit 124 OK, including the 4 new tests; tests/
  41 OK).
- IT-009-proxy-cb60d87-1206-162341 restaged the lost roles inner1 and inner3 (10 fits) on the same commit and scope.
- Together they give the 20 fits of the proxy scope, compared with reference IT-002-replay-5539e71-1206-104101 (20
  fits). `ledger.py evaluate` takes one run, so the comparison was computed from the fit files with the same
  equal-tool rule.

| view (inner OOF, equal-tool) | reference | candidate | delta | tools better |
|---|---|---|---|---|
| physical/natural (primary) | 1005 | 1035 | +30.4 | 4/10 |
| physical/subset/F (force only) | 941 | 962 | +20.7 | 4/10 |
| bias, natural view | +253 | +280 | | |
| bias, force-only view | +174 | +283 | | |

## Reading
- My stated FALSE branch held: training on force-only views half the time makes the natural forecast worse, and
  even the force-only forecast.
- The gap between the force-only and natural views is not caused by the trained layers over-relying on image and
  text during the HMM, expert and joint phases.
- H-005's mechanism (image and text add variance) is not fixed by this kind of dropout. The registered outage
  curriculum already covers modality subsets.

## Decision
Rejected. The pipeline files of cb60d87 are reverted.
