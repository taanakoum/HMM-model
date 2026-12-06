<!-- VLT-HMM master spec, §7–8. Verbatim from the user's master prompt; read docs/vlt-hmm/INDEX.md and REPO_RECONCILIATION.md first. -->

# 7. DATA PREPROCESSING AND MODALITY ALIGNMENT

## 7.1 Multivariate signal normalization

Fit channel-specific normalization statistics using valid training samples only:

μ_c = mean_train(X_c)

σ_c = std_train(X_c)

X_normalized[l,c] = (X[l,c] − μ_c)/(σ_c + ε).

Support robust scaling:

X_robust[l,c] = (X[l,c] − median_train(X_c))/(IQR_train(X_c) + ε).

Initial choice: training-wide channel normalization.

Do not automatically normalize every window independently. Absolute force amplitude and energy may be important degradation indicators.

If RevIN or instance normalization is introduced, preserve original amplitude and scale statistics in a separate causal feature path.

## 7.2 Sensor quality masks

Define:

M_X ∈ {0,1}^(L×C),

where M_X[l,c] indicates whether an individual sensor measurement is valid.

Define:

M_C ∈ {0,1}^C,

where M_C[c] indicates whether channel c contains usable data.

Imputed numerical values must always be accompanied by validity masks.

Do not allow missing channels to masquerade as genuinely zero-valued force measurements.

## 7.3 Causal alignment

At prediction time t_(i,j), only use images and text acquired and available at or before that time.

For modality m:

s^m_(i,j) = max{s : s ≤ t_(i,j), valid modality m available at s}.

Define age:

Δ^m_(i,j) = t_(i,j) − s^m_(i,j).

Maintain:

- Acquisition timestamp.
- Actual availability timestamp.
- Observation age.
- Fresh/historical status.
- Modality quality.
- Source acquisition ID.
- Natural availability.

If an image captured at observation 20 is associated with observation 19, this is leakage unless the original acquisition metadata proves it was available earlier.

Use causal as-of joins.

## 7.4 Historical evidence versus fresh evidence

A reused image must not be interpreted by the HMM as multiple independent newly acquired observations.

Separate:

1. Fresh measurement evidence.
2. Previously acquired historical context.
3. Static tool information.

Use historical images and text as contextual conditioning if useful, but exclude them from repeated standalone HMM measurement updates by default.

When no new dynamic modality is acquired, do not manufacture a fresh state observation from historical content.

If historical context conditions the interpretation of a genuinely new time-series observation, train and evaluate this explicitly.

Maintain source IDs so repeated observations can be identified.

## 7.5 Text leakage

Audit all provided text for:

- Ground-truth RUL values.
- Future wear outcomes.
- Failure dates unavailable at prediction time.
- Final lifecycle length.
- Future inspection results.
- Tool identifiers.
- Target values or textual paraphrases of target values.

Current wear measurements are legitimate only when genuinely available at prediction time and consistent with the task definition.

Do not remove meaningful contemporaneous text merely because it correlates with RUL.

## 7.6 Static metadata

Encode physical operating characteristics when available:

- Cutting speed.
- Feed rate.
- Depth of cut.
- Spindle speed.
- Material.
- Tool geometry.
- Tool material.
- Other physically meaningful operating parameters.

Do not introduce a trainable embedding of the ten arbitrary physical tool IDs in the principal unseen-tool model.

Tool IDs are for grouping, auditing and diagnostics.

---

# 8. BATCH AND DATASET INTERFACES

Implement a trajectory-aware dataset and collator.

Required batch fields:

| Field | Shape |
|---|---|
| time_series | B × J × L × C |
| time_sample_mask | B × J × L × C |
| channel_mask | B × J × C |
| images | B × J × 3 × H × W |
| text_input_ids | B × J × L_K |
| text_attention_mask | B × J × L_K |
| operating_conditions | B × J × d_c |
| cutting_exposure | B × J |
| exposure_delta | B × J |
| natural_modality_mask | B × J × 3 |
| modality_age | B × J × 3 |
| modality_quality | B × J × 3 |
| fresh_modality_mask | B × J × 3 |
| sequence_padding_mask | B × J |
| rul_target | B × J |
| rul_target_mask | B × J |
| failure_event | B × J |
| censoring_indicator | B × J |

Source IDs and tool IDs should remain available as metadata.

If images are variable-sized or sparse, implement lazy loading or packed valid observations rather than allocating unnecessary dense padded image tensors.

Flatten valid observations before encoder computation:

N_B = Σ_b Σ_j padding_mask[b,j].

The encoder interface should operate on N_B valid observations.

Restore embeddings to their original chronological trajectory positions before HMM filtering.

Do not run encoders on padded observations or unavailable modalities unnecessarily.

Do not allow padding to influence any pooling operation, loss, reliability estimate or HMM transition.
