<!-- VLT-HMM master spec, §40–45. Verbatim from the user's master prompt; read docs/vlt-hmm/INDEX.md and REPO_RECONCILIATION.md first. -->

# 40. IMPLEMENTATION ORDER AND ACCEPTANCE GATES

Implement in the following sequence.

## Milestone 1 — Audit and baseline

Deliver:

- Repository audit.
- Dataset manifest.
- Verified existing HMM architecture.
- Grouped split implementation.
- Reproduced baseline.
- Leakage tests.

Acceptance: no unresolved critical data-integrity issues.

## Milestone 2 — Multivariate PatchTST

Deliver:

- Patching.
- Temporal Transformer.
- Sensor masks.
- Cross-channel attention.
- Temporal pooling.
- Stage 1 training.
- Mantis comparison.

Acceptance: all temporal tensor-shape and masking tests pass.

## Milestone 3 — VLT-style fusion

Deliver:

- Adapters.
- F2 modality attention.
- Time-centric attention.
- Temporal fallback.
- Reliability gating.
- F0/F1 comparison.

Acceptance: all seven nonempty modality subsets produce finite valid predictions.

## Milestone 4 — Robustness

Deliver:

- Missing tokens.
- Modality masks.
- Categorical subset dropout.
- Token dropout.
- Structured outages.
- Corruption benchmark.

Acceptance: strict masked-input invariance and missing-modality tests pass.

## Milestone 5 — HMM integration

Deliver:

- Valid CT-HMM transition generator.
- Observation potentials or verified emissions.
- Causal filtering.
- Survival conditioning.
- Prediction-only operation.
- Probabilistic RUL.
- First-passage forecasting.

Acceptance: HMM numerical and causality tests pass.

## Milestone 6 — VLT optimization

Deliver:

- Auxiliary branch heads.
- AGE.
- CCL.
- Stage-specific freezing.
- Optimization diagnostics.

Acceptance: valid gradients and masked consistency under all availability conditions.

## Milestone 7 — Optional temporal enhancements

Deliver:

- Statistical features.
- FFT.
- Cross-channel statistics.
- Causal histories.
- Timestamp embeddings.
- Temporal MoE.

Acceptance: validated leakage-free implementation and controlled development ablations.

## Milestone 8 — Advanced robustness and fine-tuning

Deliver:

- Full-to-partial modality distillation.
- Optional posterior consistency.
- Selective backbone unfreezing.
- LoRA experiments.

Acceptance: no degradation of critical masking, causality or checkpoint invariants.

## Milestone 9 — Final research evaluation

Deliver:

- Nested grouped evaluation.
- Per-tool predictions.
- Modality robustness matrix.
- Corruption benchmark.
- HMM diagnostics.
- Probabilistic calibration.
- Component ablations.
- Publication-quality figures.
- Reproducible experimental report.

Do not proceed from an unstable milestone merely to complete the roadmap.

Resolve critical implementation defects before interpreting model performance.

---

# 41. REQUIRED FINAL DELIVERABLES

At completion provide:

1. Updated repository with modular implementations.
2. Original baseline architectures preserved.
3. Dataset and leakage audit.
4. Explicit architecture documentation.
5. Mathematical specification with tensor dimensions.
6. Configuration files for all implemented model variants.
7. Reproducible training scripts for every stage.
8. Reproducible evaluation scripts.
9. Grouped data-split manifests.
10. Model checkpoints with provenance.
11. Out-of-fold predictions.
12. Per-tool and aggregate evaluation metrics.
13. Missing-modality robustness results.
14. Corruption and outage benchmark results.
15. HMM transition and state diagnostics.
16. Calibration results.
17. Ablation-study results.
18. Parameter counts and computational costs.
19. Unit and integration test reports.
20. Exact commands required to reproduce the experiments.
21. List of assumptions, unresolved limitations and experimental decisions.
22. A final recommendation identifying the strongest validated architecture.

Distinguish:

- Implemented.
- Tested.
- Successfully trained.
- Evaluated.
- Statistically supported improvement.
- Proposed but not yet verified.

Do not invent completed experiments or performance improvements.

If dataset files, GPU resources, checkpoints or dependencies are missing, document the blocker, complete all feasible implementation and verification steps, and state exactly what remains untested.

---

# 42. RESEARCH QUESTIONS

The final implementation and evaluation must address:

RQ1: Does multivariate PatchTST improve RUL prediction relative to Mantis-8M?

RQ2: Does explicit cross-channel attention improve multivariate force representations?

RQ3: Do temporal statistics, FFT features and causal histories improve cross-tool generalization?

RQ4: Does Time-MoE learn useful specialization across operating conditions and degradation patterns?

RQ5: Do independently acquired images and text improve predictions relative to temporal-only learning?

RQ6: Does VLT-inspired time-centric fusion outperform existing F0/F1 fusion?

RQ7: Does reliability-aware modality attention outperform ordinary fusion?

RQ8: Does explicit modality dropout improve performance under incomplete modalities?

RQ9: Does structured outage training improve lifecycle predictions during persistent information loss?

RQ10: Does AGE reduce harmful modality imbalance?

RQ11: Does CCL improve representation learning without suppressing complementary information?

RQ12: Does full-to-partial modality distillation improve robustness?

RQ13: Does CT-HMM integration improve prediction consistency, accuracy and calibration?

RQ14: Does a three-regime factorial HMM justify its additional complexity compared with simpler state-space models?

RQ15: Does first-passage forecasting provide useful RUL estimates when measurement modalities disappear?

RQ16: Can the final model generalize to a completely unseen physical tool without tool-identity memorization?

Every research conclusion must be linked to an appropriate controlled experiment.

---

# 43. RECOMMENDED FIRST COMPLETE MODEL

The first stable VLT-HMM implementation should use:

- Multivariate PatchTST.
- Explicit cross-channel attention.
- Hidden dimension 128.
- Three temporal Transformer blocks.
- Four temporal attention heads.
- Frozen DINOv2.
- Frozen Qwen3.
- Modality adapters with output dimension 64.
- F2 reliability-aware time-centric fusion.
- Four fusion attention heads.
- Learnable missing tokens.
- Hard content-availability masks.
- Temporal fallback query.
- Seven-subset modality dropout.
- Structured lifecycle outages.
- Freshness-aware HMM observation evidence.
- Four degradation states.
- Three operating regimes.
- One absorbing failure state.
- Continuous-time transition modelling.
- Probabilistic RUL prediction.
- HMM first-passage forecasting.
- Grouped unseen-tool evaluation.

Keep the following implemented but initially optional:

- Time-MoE.
- Additional FFT features.
- Extensive handcrafted statistical features.
- AGE.
- CCL.
- Distillation.
- Posterior consistency.
- F3 bottleneck fusion.
- Self-supervised temporal pretraining.
- Backbone fine-tuning.
- Physical RUL consistency.

Introduce these components incrementally.

Once the core architecture works, reproduce the complete VLT-inspired optimization strategy through the planned ablations.

The final selected model should be determined by empirical grouped validation, not by the number of enabled modules.

---

# 44. NON-NEGOTIABLE ENGINEERING AND SCIENTIFIC RULES

- Preserve working repository components.
- Keep existing experiment definitions unchanged.
- Do not overwrite baseline checkpoints.
- Do not silently change the target definition.
- Do not invent missing metadata.
- Do not derive the main visual or textual modality from time series.
- Do not hardcode physical tool IDs.
- Do not expose held-out tools during pretraining.
- Do not normalize using test observations.
- Do not use future inspections.
- Do not use future operating conditions unless genuinely known.
- Do not reuse historical evidence as repeated independent measurements.
- Do not allow dropped modalities to leak through auxiliary pathways.
- Do not use smoothed HMM posteriors for online evaluation.
- Do not assume final observations represent physical failure.
- Do not treat latent states as verified wear labels without evidence.
- Do not declare reliability heuristics calibrated without testing.
- Do not claim attention weights establish causality.
- Do not treat correlated sensor windows as independent physical tools.
- Do not introduce model complexity without appropriate ablations.
- Do not claim a performance improvement based solely on training loss.
- Do not fabricate results, tests or implementation status.

Use the actual repository, actual NONASTREDA data and provided VLT paper as the authoritative sources.

Where the paper does not specify sufficient implementation details, explicitly document the selected interpretation or adaptation.

Every modification must be justified by mathematical correctness, physical relevance, computational practicality or controlled empirical improvement.

---

# 45. FINAL SUCCESS CRITERION

The project is successful when a single trained multimodal model per evaluation fold can:

1. Process multivariate time-series observations.
2. Encode actual tool images and independently supplied text.
3. Learn transferable modality-specific representations.
4. Fuse any valid combination of modalities.
5. Avoid modality dominance during optimization.
6. Remain numerically stable when modalities are missing or corrupted.
7. Continue degradation forecasting during complete observation outages.
8. Maintain physically constrained continuous-time latent degradation dynamics.
9. Produce meaningful state distributions and probabilistic RUL predictions.
10. Quantify predictive uncertainty appropriately.
11. Generalize to completely unseen physical tools.
12. Demonstrate its architectural contributions through controlled experiments.

The intended research contribution is:

**VLT-HMM: Reliability-Aware Vision-Language-Time Series Fusion with Continuous-Time Hidden Markov Models for Robust Tool Remaining Useful Life Prediction.**

The final scientific objective is not merely to reproduce VLT or construct a more complicated neural network.

It is to establish whether VLT-inspired multimodal representation learning, explicitly missing-aware training and physically constrained probabilistic degradation modelling can jointly improve reliable RUL prediction under realistic industrial conditions.

Begin by auditing the existing repository and dataset. Implement the milestones in the specified order. Verify all mathematical and software invariants. Preserve reproducibility throughout. Base the final architectural recommendation exclusively on valid experimental evidence.
