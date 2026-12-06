<!-- VLT-HMM master spec, §29–31. Verbatim from the user's master prompt; read docs/vlt-hmm/INDEX.md and REPO_RECONCILIATION.md first. -->

# 29. MULTI-STAGE TRAINING STRATEGY

Implement reproducible stage-specific training entry points and checkpoint transitions.

## STAGE 0 — Baseline reproduction and dataset verification

Objectives:

- Verify data loading.
- Verify grouped splits.
- Verify causal alignment.
- Verify target construction.
- Reproduce existing A0/A1/A2 configurations.
- Preserve existing checkpoints and experiment definitions.
- Establish original performance on identical development partitions.
- Create automated leakage and tensor-shape tests.

No new architectural component should be considered successful until its comparison baseline is reproducible.

## STAGE 1 — Unimodal temporal representation learning

Train PatchTST independently on training tools.

Trainable:

- Patch embeddings.
- Temporal Transformer.
- Cross-channel attention.
- Temporal pooling.
- Temporal adapter.
- Temporal auxiliary RUL head.
- MoE and router, if enabled.

Inactive:

- Vision branch.
- Language branch.
- Multimodal fusion.
- HMM.

Objective:

L_stage1 = L_T + λ_bal L_bal.

For non-MoE models:

λ_bal = 0.

Initial optimization:

- AdamW.
- Learning rate 3e-4.
- Weight decay 1e-3.
- Maximum epochs 60.
- Early stopping patience 10.
- Gradient clipping 1.0.
- Observation batch size 16–32.
- Transformer dropout 0.10.
- Adapter dropout 0.15.

Select the checkpoint using grouped inner validation.

Save:

- Temporal backbone.
- Adapter.
- Auxiliary head.
- Preprocessing state.
- Training manifest.
- Data-split identifiers.
- Configuration.
- Validation metrics.

For Mantis-8M, initially keep the pretrained backbone frozen and train its adapter and head.

Evaluate selective Mantis fine-tuning separately.

## OPTIONAL STAGE 1A — Self-supervised temporal pretraining

Implement masked patch reconstruction.

For patch p:

M_(n,c,p) ∼ Bernoulli(0.25).

Replace selected patch representations with learnable mask tokens.

Decode original patch values:

x̂_(n,c,p) ∈ R^P.

Loss:

L_SSL = Σ M||x̂−x||²/(PΣM+ε).

Only valid training patches contribute.

Avoid trivial reconstruction leakage through heavily overlapping visible neighboring patches.

Use contiguous patch masking or nonoverlapping masking blocks where necessary.

Self-supervised pretraining must use training tools only.

Compare supervised initialization against SSL initialization.

Do not assume SSL improves generalization.

## STAGE 2 — Multimodal representation learning

Load the best Stage 1 checkpoint.

Freeze:

- Temporal backbone.
- Visual backbone.
- Text backbone.

Keep trainable:

- Temporal adapter.
- Visual adapter.
- Text adapter.
- Token pooling.
- Fusion layers.
- Reliability network.
- Missing tokens.
- Fallback query.
- Modality status encoders.
- Auxiliary prediction heads.

Objective:

L_stage2 = L_F + 0.3L_uni + 0.05L_CCL + 0.05L_distill.

Activate AGE after warm-up.

Suggested curriculum:

Epochs 1–5:

- Respect natural missingness.
- Prefer complete naturally available observations.
- Train adapters and basic fusion.
- Disable aggressive artificial corruption.

Epochs 6–15:

- Introduce partial-modality examples.
- Approximately 25–40% artificially incomplete views.
- Introduce moderate token dropout.
- Enable AGE and CCL individually or jointly according to experiment configuration.

Epoch 16 onward:

- Use the seven-subset modality sampling distribution.
- Introduce structured outages.
- Introduce controlled corruption.
- Continue monitoring clean complete-modality performance.

Initial maximum epochs = 40.

Use early stopping.

The objective is to learn stable multimodal representations before adding latent HMM complexity.

Do not unfreeze all pretrained backbones during this stage.

## STAGE 3A — HMM initialization

Load Stage 2 representations.

Initially freeze all encoder backbones and representation modules.

Train:

- HMM transition rates.
- HMM observation model.
- Initial state distribution, if trainable.
- Probabilistic RUL head.
- Prediction-only head, if enabled.

Objective:

L_stage3A = L_NLL + 0.5L_point + 0.2L_event.

Begin with approximately ten epochs or a validation-driven stabilization period.

Initialize rate parameters using plausible training exposure scales.

Do not initialize transitions to unrealistically rapid failure or near-irreversible state stagnation.

Check:

- State occupancy.
- Transition rates.
- Posterior normalization.
- Failure probabilities.
- First-passage RUL.
- Numerical stability.
- Latent-state collapse.

## STAGE 3B — Joint fusion and HMM training

Keep encoder backbones frozen.

Unfreeze:

- Modality adapters.
- Fusion.
- Reliability modules.
- Auxiliary heads.

Train jointly with the HMM.

Objective:

L_stage3B =

L_NLL

+ 0.5L_point

+ 0.2L_event

+ 0.2L_uni

+ 0.2L_F

+ λ_CCL L_CCL

+ λ_distill L_distill.

Introduce complete structured outages and prediction-only intervals.

Use full chronological trajectories whenever feasible.

Frozen encoder features may be cached, but cache keys must include the exact checkpoint, preprocessing configuration, source observation and relevant fold information.

Do not reuse stale cached embeddings after unfreezing the corresponding encoder.

If image or sensor augmentations require recomputation, do not inadvertently use unaugmented cached embeddings.

For HMM training:

- Shuffle tool trajectories, not chronological observations.
- Preserve exposure intervals.
- Preserve sequence masks.
- Maintain hidden-state continuity.
- Do not reset every truncated sequence chunk to a healthy state.

If truncated backpropagation is required, initialize chunks from their valid preceding filtered posterior.

Initial maximum epochs = 40.

## STAGE 4 — Controlled joint fine-tuning

Only introduce after the frozen-backbone model is stable.

Suggested learning rates:

| Module | Learning rate |
|---|---:|
| Earlier PatchTST blocks | Frozen |
| Last PatchTST block | 1e-5 |
| Last DINOv2 block | 5e-6 |
| Qwen LoRA parameters | 1e-5 |
| Temporal adapter | 1e-4 |
| Visual adapter | 1e-4 |
| Text adapter | 1e-4 |
| Fusion | 1e-4 |
| Reliability modules | 1e-4 |
| HMM observation model | 1e-4 |
| HMM transition parameters | 5e-5 |
| RUL head | 3e-4 |

Initial maximum epochs = 20.

Unfreeze one encoder at a time.

Use parameter-group learning rates.

Do not perform unrestricted full-model fine-tuning by default.

Retain fine-tuning changes only if grouped validation improves relative to the frozen-backbone checkpoint.

## Frozen-model behavior

Freezing parameters requires:

- requires_grad = False.
- Exclusion from the optimizer.
- Appropriate evaluation mode for frozen backbone dropout and normalization.
- Verification that parameters do not change.

Calling model.train() on the parent model must not accidentally reactivate unwanted stochastic behavior in frozen backbones.

---

# 30. TRAINING LOOP PSEUDOCODE

Implement the equivalent of the following conceptual procedure:

FOR each outer fold:

    Establish disjoint development and test tool IDs.

    FOR each inner validation configuration:

        Fit preprocessing on inner training tools.

        Initialize temporal model.

        Train Stage 1 temporal encoder.

        Load best Stage 1 checkpoint.

        Initialize frozen visual and textual backbones.

        Train Stage 2 adapters and multimodal fusion.

        Initialize HMM.

        Train Stage 3A HMM and RUL heads.

        Train Stage 3B robust fusion and HMM.

        IF selective fine-tuning enabled:

            Train Stage 4.

        Evaluate on inner validation tools only.

    Select configuration using inner validation.

    Reinitialize models from clean checkpoints.

    Fit preprocessing on outer development tools.

    Retrain selected configuration.

    Evaluate once on outer test tools.

    Save out-of-fold predictions and diagnostics.

Aggregate all outer-fold predictions.

Report clean performance, robustness, calibration and per-tool results.

For each multimodal training batch:

    Read chronological trajectories.

    Identify valid observations.

    Construct natural availability masks.

    Sample artificial modality subsets and outages.

    Compute effective availability masks.

    Encode only valid available inputs.

    Apply adapters and token masks.

    Compute reliability and freshness.

    Execute masked fusion for valid observations.

    Reconstruct chronological fused trajectories.

    Execute HMM prediction and measurement updates.

    Produce RUL distributions and auxiliary predictions.

    Compute masked task and consistency losses.

    Backpropagate.

    Apply AGE when reference and branch gradients exist.

    Clip gradients.

    Update trainable parameters.

    Log diagnostics.

Validate every required tensor shape, numerical condition and modality-mask invariant.

---

# 31. OVERFITTING PREVENTION

The dataset contains only ten independent tools.

Even if thousands of sensor windows are extracted, they do not constitute thousands of independent tool lifecycles.

Use:

- Small adapters.
- Compact fusion.
- Weight decay.
- Dropout.
- Grouped early stopping.
- Frozen pretrained backbones.
- Shared temporal experts.
- Shared HMM rate parameterizations.
- Modality dropout.
- Causal feature construction.
- Limited hyperparameter search.
- Tool-balanced sampling.
- Multiple random seeds for selected experiments.

## 31.1 Tool-balanced objectives

For per-observation losses:

L_macro = (1/M_train)Σ_i[(1/N_i)Σ_jℓ_(i,j)].

Use valid-target counts instead of N_i when necessary.

This prevents tools with more recorded observations from dominating the objective.

For event-likelihood terms, preserve the correct lifecycle and censoring semantics rather than mechanically averaging every interval in the same manner.

## 31.2 Parameter budgeting

Record:

- Total parameters.
- Trainable parameters.
- Frozen parameters.
- Parameters per modality.
- Parameters in fusion.
- Parameters in HMM.
- Training memory.
- Inference latency.

Prefer the simplest architecture with reliable validation improvements.

Do not increase model size merely because training loss decreases.
