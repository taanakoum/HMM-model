<!-- VLT-HMM master spec, §32–36. Verbatim from the user's master prompt; read docs/vlt-hmm/INDEX.md and REPO_RECONCILIATION.md first. -->

# 32. EXPERIMENTAL DESIGN

Preserve original A0, A1 and A2 experiment definitions.

Create new identifiers without overwriting existing experiments.

Use staged component screening before expensive final grouped evaluation.

## 32.1 Temporal experiments

E01: Existing Mantis temporal baseline.

E02: PatchTST unimodal baseline.

E03: PatchTST + cross-channel attention.

E04: E03 + temporal statistical features.

E05: E04 + FFT features.

E06: E05 + causal history features.

E07: Best temporal model + Time-MoE.

Questions:

- Does PatchTST outperform existing Mantis?
- Does cross-channel interaction help?
- Do statistical and spectral features improve generalization?
- Does expert specialization justify its additional complexity?

## 32.2 Fusion experiments

E08: Existing F0 fusion.

E09: Existing F1 fusion.

E10: F2 VLT-inspired fusion.

E11: F2 + explicit reliability and freshness.

E12: F2 + modality dropout.

E13: F2 + reliability + modality dropout.

E14: Optional F3 bottleneck extension.

Keep temporal, vision, text, training data and HMM configuration constant when comparing fusion mechanisms.

## 32.3 Optimization experiments

Use the strongest validated core architecture.

E15: No AGE, no CCL.

E16: AGE only.

E17: CCL only.

E18: AGE + CCL.

E19: AGE + CCL + full-to-partial distillation.

E20: Optional structured posterior consistency.

This factorial comparison is necessary to distinguish the contributions of AGE and CCL.

## 32.4 HMM experiments

E21: Direct multimodal RUL head without HMM.

E22: Existing HMM configuration.

E23: Robust fused observation + CT-HMM.

E24: E23 + reliability-tempered observation evidence.

E25: E24 + neural probabilistic RUL mixture.

E26: E24 + first-passage RUL.

E27: Compare single-regime and three-regime HMMs.

E28: Optional physical RUL consistency.

The no-HMM comparison should use the same encoders, fusion, data and comparable training budget where feasible.

Evaluate whether the HMM improves:

- Unseen-tool RUL accuracy.
- Temporal consistency.
- Robustness to missing observations.
- Probability calibration.
- Interpretability.

## 32.5 Fine-tuning experiments

E29: Fully frozen pretrained backbones during fusion.

E30: Selective temporal unfreezing.

E31: Selective DINOv2 unfreezing.

E32: Qwen LoRA.

E33: Best validated combination.

Do not run every expensive configuration across every outer fold indiscriminately.

Use a predefined development screening protocol and reserve nested outer evaluation for selected research comparisons.

Do not select final configurations by inspecting outer-test performance.

---

# 33. MISSING-MODALITY EVALUATION

Evaluate the same trained robust model under every availability combination.

| Scenario | T | V | K |
|---|---:|---:|---:|
| Complete | 1 | 1 | 1 |
| Time + vision | 1 | 1 | 0 |
| Time + text | 1 | 0 | 1 |
| Vision + text | 0 | 1 | 1 |
| Time only | 1 | 0 | 0 |
| Vision only | 0 | 1 | 0 |
| Text only | 0 | 0 | 1 |
| Prediction only | 0 | 0 | 0 |

Compare two fundamentally different experiments:

1. Models trained separately on fixed modality subsets.
2. One shared robust model trained with modality dropout and evaluated under arbitrary subsets.

Do not confuse these experimental protocols.

For fair subset comparisons, use the same matched evaluation observations where the necessary modalities were naturally available.

Also report performance under the original natural missingness distribution.

When evaluating strict modality removal, remove all corresponding derived features and historical context according to the predefined experiment.

For subset S:

Relative degradation:

ΔRMSE_S = 100(RMSE_S−RMSE_full)/RMSE_full.

Define an average missing-modality error across all seven nonempty subsets.

Report worst-subset performance.

Do not optimize exclusively for average robustness while sacrificing all complete-modality accuracy.

---

# 34. CORRUPTION AND OUTAGE BENCHMARK

Evaluate robustness at multiple controlled severity levels.

## Temporal corruption

- Gaussian noise at SNR values 20, 10 and 5 dB.
- Missing sample proportions 5%, 10% and 20%.
- Entire missing sensor channel.
- Multiple missing channels.
- Contiguous sensor outages.
- Calibration or amplitude drift where physically plausible.

## Visual corruption

- Mild/moderate/severe blur.
- Occlusion proportions 10%, 20% and 40%.
- Brightness and contrast shifts.
- Partial tool-region obstruction.
- Historical or stale image reuse.

## Text corruption

- Token deletion proportions 10%, 25% and 50%.
- Controlled irrelevant text insertion.
- Incomplete descriptions.
- Stale dynamic descriptions.
- Entire missing text.

## Joint corruption

- Correlated modality outages.
- Increasing outage duration.
- Reduced quality in multiple branches.
- Complete measurement absence.

Use reproducible corruption seeds.

Evaluate on held-out tools.

Do not alter target labels.

For each severity level, record:

- RMSE.
- MAE.
- NLL.
- CRPS.
- Prediction interval coverage.
- Prediction interval width.
- Modality reliability.
- HMM posterior entropy.
- Failure probability.
- Attention weights.

Assess graceful degradation rather than assuming corrupted inputs must yield the same performance as clean observations.

---

# 35. EVALUATION METRICS

## 35.1 Point-prediction metrics

RMSE = sqrt((1/N)Σ_n(ŷ_n−y_n)²).

MAE = (1/N)Σ_n|ŷ_n−y_n|.

R² = 1−Σ_n(y_n−ŷ_n)²/Σ_n(y_n−ȳ)².

Report:

- Observation-weighted RMSE.
- Macro-averaged per-tool RMSE.
- Macro-averaged per-tool MAE.
- Per-tool results.
- Worst-performing tool.
- Fold-level results.
- Mean and standard deviation across selected random seeds.

Distinguish the average of individual tool RMSE values from the square root of the average tool MSE.

Avoid undefined R² calculations for constant-target subsets.

## 35.2 Probabilistic metrics

Compute:

- Negative log-likelihood.
- Continuous Ranked Probability Score.
- Predictive interval coverage.
- Predictive interval width.
- Quantile calibration.
- Failure-event calibration where labels permit.

CRPS:

CRPS(F,y) = integral over x of (F(x)−1[x≥y])².

For a 90% interval:

Coverage_90 = mean(1[q_0.05 ≤ y ≤ q_0.95]).

Width_90 = mean(q_0.95−q_0.05).

Report coverage and sharpness together.

A model with excessively wide intervals is not automatically well calibrated.

## 35.3 HMM metrics

Report:

- State posterior trajectories.
- Expected degradation state.
- Posterior entropy.
- State occupancy.
- Regime occupancy.
- Transition rates.
- First-passage survival curves.
- First-passage RUL error.
- Failure probability.
- Behavior during outages.

If degradation-state labels do not exist, treat state interpretability as qualitative or indirectly validated rather than reporting fabricated classification accuracy.

## 35.4 Modality and optimization diagnostics

Report:

- Unimodal performance.
- Fusion attention weights.
- Reliability distributions.
- Effective modality availability frequencies.
- AGE scaling factors.
- Gradient norms before and after AGE.
- Expert probabilities.
- Expert utilization.
- Modality-specific training losses.
- Cross-modal agreement.
- Performance with and without each modality.

## 35.5 Statistical uncertainty

The independent evaluation units are physical tools.

Use paired comparisons across held-out tools.

For uncertainty estimates, resample tools or use another appropriate clustered procedure.

Do not treat overlapping windows as independent observations when calculating confidence intervals or significance tests.

With ten tools, acknowledge the limited precision and statistical power of the estimates.

Do not present small performance differences as definitive improvements without supporting evidence.

---

# 36. REQUIRED VISUALIZATIONS

Generate publication-quality visualizations for:

1. Complete model architecture.
2. Encoder token dimensions.
3. Clean RUL predictions for each held-out tool.
4. Predicted RUL intervals for each tool.
5. True versus predicted RUL.
6. Error against degradation progression.
7. HMM degradation-state probabilities.
8. Operating-regime probabilities.
9. HMM transition matrices.
10. First-passage survival curves.
11. Modality availability over tool lifecycle.
12. Modality reliability over tool lifecycle.
13. Fusion attention weights.
14. Expert routing utilization.
15. Modality-subset robustness comparison.
16. Corruption severity versus error.
17. Outage duration versus error.
18. Gradient norms before and after AGE.
19. Calibration curves.
20. Ablation-study results.

Optional:

- UMAP or t-SNE visualization of learned embeddings.
- Embeddings colored by RUL.
- Embeddings colored by operating condition.
- Embeddings colored by physical tool.

Use consistent visualization procedures across comparisons.

Do not interpret visually separated embeddings as conclusive evidence of physical degradation understanding.

Label illustrative plots separately from experimental results.
