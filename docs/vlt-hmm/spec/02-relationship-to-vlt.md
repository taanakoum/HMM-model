<!-- VLT-HMM master spec, §3. Verbatim from the user's master prompt; read docs/vlt-hmm/INDEX.md and REPO_RECONCILIATION.md first. -->

# 3. RELATIONSHIP TO THE VLT PAPER

Reproduce the following principal VLT mechanisms:

## 3.1 Temporal representation learning

Reproduce the concept of Time-aware Mixture-of-Experts:

- Temporal patch representations.
- Multiple specialized temporal experts.
- Input-dependent expert routing.
- Sparse top-k selection.
- Normalized expert weights.
- Expert load-balancing regularization.

Reference: VLT Section III-B, Equations 1–4.

## 3.2 Modality-specific representation learning

Retain three independent encoder branches:

- Temporal branch T.
- Visual branch V.
- Textual knowledge branch K.

Project their representations into a common fusion space using trainable adapters.

Reference: VLT Sections III-A, III-C and III-D.

## 3.3 Time-centric multimodal fusion

Reproduce the two complementary fusion paths:

- Modality-level attention.
- Time-centered cross-modal attention.

Concatenate and project their outputs into a shared fused embedding.

Reference: VLT Equations 9–11.

## 3.4 Adaptive Gradient Enhancement

Reproduce and adapt VLT's AGE mechanism:

- Independent modality prediction losses.
- Modality confidence estimates.
- Reliability-aware gradient enhancement.
- Gradient norm normalization.

Reference: VLT Equations 12–15.

## 3.5 Cross-Branch Consistency Learning

Reproduce and adapt VLT's CCL mechanism:

- Pairwise prediction consistency.
- Reliability-weighted consistency.
- Availability-masked consistency.

Reference: VLT Equations 16–18.

## 3.6 Multi-stage training

Reproduce the principle of:

1. Establishing strong temporal representations.
2. Freezing the temporal backbone.
3. Learning multimodal representations and fusion.
4. Selectively adapting auxiliary modalities.

Reference: VLT Figure 3 and Section IV-F-2.

## 3.7 Mandatory deviations from original VLT

Do NOT reproduce the original time-series-to-image conversion as the main visual modality.

Do NOT generate textual descriptions from time-series statistics, FFT images or wavelet representations.

My dataset already contains actual images and independently provided text.

The three modality branches must preserve their independence:

- T = actual multivariate sensor measurements.
- V = actual provided images.
- K = actual provided text.

Spectral and statistical features extracted from the time series may enhance the temporal branch, but must be considered temporal information. They must disappear whenever the temporal modality is dropped.

The original VLT architecture must be extended with:

- Explicit cross-channel modelling.
- Modality-specific adapters.
- Missing-modality tokens.
- Availability masks.
- Modality dropout.
- Structured modality outages.
- Reliability and freshness estimation.
- Missing-aware time-centric attention.
- A fallback attention query when the temporal modality is absent.
- HMM prediction-only filtering when no new observations exist.
- Continuous-time degradation transitions.
- Probabilistic RUL forecasting.
- Grouped unseen-tool evaluation.

Clearly distinguish reproduced paper mechanisms from newly proposed contributions in all documentation.
