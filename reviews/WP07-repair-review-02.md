# WP07 repair independent boundary review

Review date 2026-11-26.

The repaired source-development experiment is suitable for reporting with the limitations below. Operational warning approval and final scientific acceptance remain held.

I inspected the training, feature, input, inference and integrity paths and independently recomputed CTMC warning counts and equal-tool metrics directly from all 56 fit records. Each checkpoint matched the current execution lock. Within every fit, training, monitoring, calibration and query tool sets were pairwise disjoint. Canonical A0 uses Mantis/F0/one regime, A1 uses Mantis/F1/one regime, and A2 uses Mantis/F1/three regimes. The four registered training phases actually update eligible learned modules. Frozen encoders and frozen fusion during the generative phases follow the declared fixed observation model.

| Dataset and arm | MAE seconds | Equal-tool recall | Equal-tool false-positive rate | Hits / positive passes | False / negative passes |
|---|---:|---:|---:|---:|---:|
| Nonastreda A2 off | 1163.17 | 62.50% | 17.74% | 12 / 21 | 54 / 248 |
| Nonastreda A2 quality | 1156.08 | 75.00% | 26.63% | 15 / 21 | 81 / 248 |
| Nonastreda A2 context | 1174.82 | 62.50% | 17.74% | 12 / 21 | 54 / 248 |
| Nonastreda A2 both | 1168.75 | 75.00% | 25.18% | 15 / 21 | 77 / 248 |
| Nonastreda A2 both prefix | 1170.98 | 75.00% | 24.87% | 15 / 21 | 76 / 248 |
| MATWI A2 off | 1719.49 | 15.38% | 15.28% | 7 / 64 | 241 / 1148 |
| MATWI A2 quality | 1734.41 | 19.23% | 16.54% | 10 / 64 | 280 / 1148 |
| MATWI A2 context | 1693.29 | 15.38% | 9.96% | 7 / 64 | 153 / 1148 |
| MATWI A2 both | 1721.99 | 21.15% | 15.62% | 11 / 64 | 267 / 1148 |
| MATWI A2 both prefix | 1723.52 | 23.08% | 15.92% | 12 / 64 | 268 / 1148 |

No registered architecture passes the warning gate on both datasets. A0/both reaches the provisional gate on Nonastreda alone with 50.0% recall and 8.81% false positives. Its MATWI recall is 7.69% with 4.89% false positives. A1/both has Nonastreda recall 37.50% and false positives 9.32%, with MATWI recall 40.0% and false positives 16.52%. The prefix-loss addition provides insufficient correction at this budget. Selecting A0 after observing these results would be a development decision requiring fresh evaluation.

The real cache supplies measured force, ROI and report quality. Undocumented sensor rails remain unknown, as do timestamp gaps for Nonastreda's reconstructed time grid. Raw-source hashes and release identity are checked. The separate geometry records retain physical chunk intervals and coverage. Operating inputs use source-fit numeric normalization, explicit known flags and a learned material embedding. Static settings are justified for these release records. This implementation does not establish correct reconstruction of future datasets with changing within-tool schedules.

Five-minute absorption probabilities use the full transient generator with the 100-second time scale. Thresholds are fitted on calibration tools excluded from parameter updates and phase monitoring. The inference function checks fitted scope and fingerprints, avoids target loading, and explicitly marks predictions as ineligible for operational use.

The scientific limitations are material.

- One epoch per phase and one development seed are explicitly capped diagnostics. They do not demonstrate convergence or implement the final three-seed shortlist.
- Only the fold-zero source enclave is evaluated. Historically explored tools do not support a pristine prospective unseen-tool claim.
- The fixed outage suite is monitored on one reserved source tool. Held-query comparison metrics cover natural availability. Final held-tool outage claims remain pending.
- The full registered control suite, outer-fold evaluation, transfer-versus-target-prefix protocol and final delivery acceptance remain incomplete. A source-only prefix endpoint loss is distinct from target-label adaptation.
- The 50% recall and 10% false-positive thresholds are provisional diagnostic operating criteria. Deployment maintenance costs were not supplied.
- MATWI's endpoint denotes the end of recorded cutting. Physical failure or retirement remains unverified.
- Unreached outage windows retain an explicit flag in fit evidence. Such rows must be excluded from any claim about observed outage performance.
- The lock authenticates the recorded execution sources and dependencies. Metric/report scripts and new acceptance tests need their own final artifact fingerprints in the package ledger.

These restrictions are pending requirements or declared development scope. They are not evidence that the original contract was faulty. The optional prefix endpoint composite is allowed by the contract and follows the earlier WP03 hypothesis. No evidence here justifies replacing the final evaluation gates.

Verdict applies to the reviewed artifacts and independent metric recomputation. The parent must record the completed acceptance-suite outcome and comprehensive feature/geometry audit before declaring this repair package verified. No permission to unlock outer scoring or GPU work is given by this review.
