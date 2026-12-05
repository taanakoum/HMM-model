# Project 14 results ledger

`fit_scope=outer fold 0 source development only  support_scope=[]  query_scope=inner validation tools`

Status 2026-11-26. **No outer-fold score exists and the final locked evaluation (WP09) has not run.** Every real number below comes from source-development tools that earlier pilots already examined (see DECISIONS.md). These numbers are development evidence, not prospective test performance. Nonastreda (time to first observed dulling, 8 tools) and MATWI (remaining recorded operation, 13 sets) are reported separately, and all errors are equal-tool means in seconds.

## Evidence categories

| Category | Items |
|---|---|
| Implemented and verified (tests run here) | WP03 CTMC core; WP05 F0/F1 fusion and replay; WP06 streaming integration (49 default tests: 48 pass; the 1 failure is external checkpoint drift, see LIMITATIONS). E1 trend, E2 Fourier, E3 FiLM and E4 spectral modules (19 unit tests, 5/5 injected mutants detected). E1 probe-path synthetic sanity (3 tests) |
| Implemented, independent review recorded earlier | WP00–WP07 and WP07-repair (reviews/) |
| Implemented, real-data acceptance currently BLOCKED | All real-resource acceptance tests that read the sealed WP01 release (9 errors on 2026-11-26), and the registered E1–E4 real probes (0 of 1,152 fits executed) |
| Scientifically tested, positive evidence | Synthetic only: the §8 prefix composite (WP03 confirmation); causal trends on informative synthetic data (27–32% grouped MAE reduction) |
| Scientifically tested, no demonstrated benefit | Real quality/context inputs for A2; three-window force history (≤5 s); multimodal over force on MATWI; inner-MAE model selection over elapsed time |
| Not implemented or intentionally excluded | A3/Chronos-2 fits; GPU (WP08); outer folds and final evaluation (WP09); encoder LoRA; generative missing-modality reconstruction; Fourier/FiLM/trend/spectral inside the trained HMM pipeline |

## Development results already on record

| Equal-tool MAE (s) | Nonastreda | MATWI | Source |
|---|---:|---:|---|
| Elapsed-time model | 929.1 | 1,468.0 | WP07_STRICT_EVALUATION.md |
| Usage + context + absolute force (ridge) | 883.9 | 3,093.4 | WP02 |
| Force (real HMM pipeline, 2 seeds) | 1,023.7 | 1,455.8 | REAL_MULTIMODAL_HISTORY_REPORT.md |
| Force + images + reports + 3-window history | 897.6 | 1,513.6 | same |
| A0 (F0, K_O=1), quality+context, 1 epoch/phase | 1,138.6 | 1,718.9 | WP07_REPAIR_REPORT.md |
| A1 (F1, K_O=1) | 1,184.7 | 1,582.2 | same |
| A2 (F1, K_O=3) | 1,168.7 | 1,722.0 | same |

The A0/A1/A2 runs use seed 0 and one epoch per phase, so convergence is unverified. Coverage of the nominal 90% interval for the fixed multimodal model was 94.5% (Nonastreda) and 87.9% (MATWI). The worst individual MATWI tool reached 49.5%.

## Feature-ablation program E0–E4 (real probes, 2026-11-26)

Protocol: `configs/feature_ablations.yaml`, with amendments review01 and review01b registered before any score. 1,272 grouped ridge fits on the outer-fold-0 source rotations, 3 tuning seeds, 337 s CPU. Results: `artifacts/feature-ablations/result.json`. The future-leak control was gated out on both datasets. The acceptance test passes. Every fit scope is logged and disjoint from its queries.

| Equal-tool MAE (s) | Nonastreda (8 tools) | MATWI (13 sets) |
|---|---:|---:|
| constant | 1,034 | **1,629** |
| U usage+context | 902 | 1,991 |
| UF + Fourier exposure (E2) | 928 | 1,863 |
| P + 60-value bank | **824** | 3,085 |
| PT + causal trends (E1) | 849 | 3,061 |
| PS + extra spectral (E4) | 845 | 2,890 |
| PC + condition interaction (E3) | 824 (not applicable: no known settings) | 2,972 |
| M frozen Mantis | 965 | 1,969 |
| MP Mantis + bank | 856 | 2,848 |

Decisions under the registered rule:
- **E1 rejected.**
- **E3 rejected.** It is not applicable on Nonastreda.
- **E2 (Fourier) and E4 (spectral) are "eligible" on MATWI only, and are not admitted.** Every MATWI arm, including these, is worse than the constant predictor. Their gains reduce the overfitting of a parent that is already worse than constant; they are not predictive skill. WP09 keeps the contract baseline.

On Nonastreda the 60-value bank is the one clear positive: −78.5 s beyond usage [−160, −8], and −108 s beyond embeddings [−205, −27].

## Prior diagnostic findings (reports archived 2026-11-27; numbers kept here)

Source reports and artifacts are in `D:/Project14/archive/cleanup-2026-11-27.zip` with a SHA-256 manifest.

- **Labels.** The Nonastreda first-`dulled` endpoint is consistent: 6 of 8 tools at 109–119 µm flank wear, with T6 and T8 early at 76 and 65 µm. The MATWI target `remaining_recorded_operation` ends at very different wear levels: final expert wear 45–450 µm, Sets 1/6/9/13 never reach 200 µm, and Set17 holds two inserts. A registered 200 µm wear target (7 of 12 development sets uncensored) did not remove the force-induced error: force − usage +547 s [−201, +1,589].
- **MATWI sensor defects (label-free).** Set03 has no valid force signal (quantization noise only). Fz is dead or clipped in Sets 04, 05, 06, 10 and 11, and Fx is dead in most of Set12 and Set16. Valid fractions: accelerometer 0.98, acoustic 1.00, Fx 0.75, Fy 0.90, Fz 0.59. In a five-channel ridge ladder, inner CV chose the maximum penalty almost always. Validity gating, extra channels and within-set relative levels changed MAE by ≤ 13 s. No sensor channel carried transferable linear information at 12 sets.
- **Learnability (target-exposed diagnostic, never a strict result).** With half of each held-out tool exposed and longer training, in-sample error fell 66% (Nonastreda) and 25% (MATWI). Longer strict training raised unseen-tool error (820 → 1,266 s and 1,079 → 2,094 s), so early stopping is essential. The HMM first-passage forecast beat elapsed time in the second half of tool life in every arm (Nonastreda 505–686 vs 883 s; MATWI 748–1,017 vs 1,442 s).
- **Fold-0 development (WP07 / WP07-repair, 1 epoch per phase, seed 0).** Elapsed time 929 / 1,468 s. Fixed multimodal 865.7 / 1,504.9 s. A0/A1/A2 1,139–1,185 s (Nonastreda) and 1,582–1,722 s (MATWI). Nominal 90% interval coverage 94.5% / 87.9%, with the worst MATWI tool at 49.5%.

## Scientific questions

| Question | Answer from current evidence |
|---|---|
| Physical descriptors beyond frozen embeddings? | **Insufficient evidence.** The registered M vs MP comparison is blocked. |
| Causal lag features add information? | The three-window median history changed MAE by −1.4 s (−10.8, +8.1) and −4.9 s (−9.3, −0.7), which is negligible. The E1 exposure-normalized trend on real tools is blocked. |
| Fourier exposure beyond the monotone scalar? | **Not tested on real data** (blocked). No claim. |
| Condition-aware FiLM improves out-of-tool generalization? | **Not tested.** Additive context alone changed A2 MATWI MAE by −26.2 s with an interval that includes zero. |
| F1 better than F0? | **Inconclusive.** F0 was lower on Nonastreda (1,138.6 vs 1,184.7) and F1 lower on MATWI (1,582.2 vs 1,718.9), from one seed of unconverged one-epoch fits. |
| Operating factor better than degradation-only HMM? | **Inconclusive.** A2 vs A1: −16 s on Nonastreda, +140 s on MATWI, same caveats. |
| Robust under realistic source outages? | Only an inference-time sensitivity check exists. A five-operation total outage raised Nonastreda MAE from 1,037 to 1,057 s, and MATWI MAE fell from 2,348 to 2,224 s. Held-query outage evaluation is open. |
| Intervals useful and calibrated? | Pooled coverage is near nominal, but per-tool coverage is not: the worst MATWI tool reached 49.5%. Not calibrated per tool. |
| Improvements consistent across tools? | **No.** The WP07-strict fixed multimodal model (865.7 / 1,504.9 s, not the two-seed history row above) beat elapsed time on 4/8 and 6/13 tools. |
| Explained by usage, identity, acquisition or leakage? | Usage alone (elapsed time) is competitive with or better than every learned model on MATWI. Leakage controls and prefix-equivalence checks passed where they ran. Run/file identity is never a model input. |
