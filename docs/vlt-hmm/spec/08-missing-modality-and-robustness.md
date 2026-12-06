<!-- VLT-HMM master spec, §17–18. Verbatim from the user's master prompt; read docs/vlt-hmm/INDEX.md and REPO_RECONCILIATION.md first. -->

# 17. EXPLICIT MISSING-MODALITY REPRESENTATION

Missing modalities must not be represented solely by zero embeddings.

## 17.1 Natural availability

Define:

a_n = [a_T,a_V,a_K] ∈ {0,1}³.

Examples:

- [1,1,1]: all modalities available.
- [1,0,1]: image missing.
- [0,1,0]: image only.
- [0,0,0]: no measurement modalities available.

## 17.2 Learnable missing tokens

Introduce:

u_missing^T,u_missing^V,u_missing^K ∈ R^64.

For the modality status pathway:

z_status^m = z^m if available,

otherwise z_status^m = u_missing^m.

However, missing tokens are not measurement evidence.

Implement two separate pathways:

1. Content pathway containing only valid measured tokens.
2. Status pathway containing missingness, reliability, freshness and availability information.

Missing-content attention weights must be exactly zero.

Missing tokens may inform the uncertainty head or routing network.

They must not create artificial evidence for specific HMM degradation states.

## 17.3 Quality and freshness

Define:

q_n^m ∈ [0,1].

Quality indicators may include:

Temporal:

- Fraction of valid samples.
- Fraction of valid channels.
- Clipping.
- Saturation.
- Signal discontinuities.
- Estimated noise.

Vision:

- Blur.
- Exposure.
- Occlusion.
- Tool visibility.
- Acquisition validity.

Text:

- Valid token proportion.
- Completeness.
- Freshness.
- Known source validity.

Do not compute quality using ground-truth RUL.

Distinguish static text from dynamic wear descriptions. Static metadata does not necessarily require an age penalty.

Normalize age:

age_norm^m = log(1 + Δ^m/τ_ref).

Modality metadata:

v_meta^m = [a_m,fresh_m,historical_m,q_m,age_norm_m] ∈ R^5.

Encode:

r_meta^m = MLP_meta(v_meta^m) ∈ R^64.

Compress the three status representations into:

r_status ∈ R^16.

## 17.4 Reliability

Initial reliability formula:

ρ_n^m = a_n^m q_n^m exp(−κ_m age_norm_n^m).

κ_m ≥ 0.

Support modality-specific age coefficients.

For static metadata, allow κ_m = 0.

This is a reliability heuristic, not automatically a calibrated correctness probability.

Compare fixed reliability functions with a small learned reliability network.

When training learned reliability, use corruption severity, modality masks and task supervision without allowing the network to exploit future or test information.

---

# 18. MODALITY DROPOUT AND ROBUSTNESS

Implement robustness at four levels.

## 18.1 Feature dropout

Apply ordinary embedding dropout:

- Temporal backbone: 0.10.
- Adapters: 0.15.
- Fusion FFN: 0.15.

## 18.2 Token dropout

Artificially mask valid content tokens.

Initial rates:

- Temporal tokens: 0.10.
- Vision tokens: 0.10.
- Text tokens: 0.05.

Retain at least one valid content token within an otherwise available modality.

Alternatively, if every token is dropped, mark the entire modality unavailable.

## 18.3 Entire modality dropout

Let:

d_n^m ∼ Bernoulli(1−p_m).

Effective mask:

a_effective,n^m = a_n^m d_n^m.

Artificial dropout can remove natural information but cannot create unavailable observations.

Apply the same effective mask to every modality-dependent pathway:

- Encoder outputs.
- Statistical features.
- Spectral features.
- Temporal histories when required.
- Auxiliary predictions.
- Fusion tokens.
- Reliability scores.
- HMM observation evidence.
- Distillation and consistency masks.

Do not leak dropped modality information through cached features, fallback queries, metadata or auxiliary branches.

Do not use ordinary inverted-dropout scaling on complete surviving modality embeddings.

Normalize fusion attention over the available modalities.

## 18.4 Categorical modality-subset sampling

There are seven nonempty subsets of three modalities.

Use the initial distribution:

| Subset | Probability |
|---|---:|
| T + V + K | 0.40 |
| T + V | 0.12 |
| T + K | 0.12 |
| V + K | 0.08 |
| T only | 0.12 |
| V only | 0.08 |
| K only | 0.08 |

The probabilities sum to one.

Sample a desired subset and intersect it with natural availability.

For ordinary fusion training, resample if the resulting subset is empty but some natural modality is available.

Log the actual effective subset distribution, because natural missingness may change the realized probabilities.

Do not assume the nominal sampling distribution equals the effective training distribution.

## 18.5 Structured outages

Simulate persistent failures across chronological observations.

Sample:

- Modality m.
- Outage start j_0.
- Outage duration D.

Set:

a_effective^m_(i,j) = 0,

for every j ∈ [j_0,j_0+D−1].

Initial durations:

D ∈ {2,3,4,5} observations.

Also implement:

- Entire-trajectory image outage.
- Entire-trajectory text outage.
- Entire-trajectory temporal outage.
- Correlated multimodal outages.
- Intermittent sensor channels.
- Long periods without new inspections.

Whenever realistic, express outage length in physical exposure units rather than only observation counts.

## 18.6 All modalities absent

If Σ_m a_effective^m = 0:

- Do not execute ordinary masked softmax over empty keys.
- Do not produce NaNs.
- Do not substitute arbitrary learned missing embeddings as sensor evidence.
- Do not run a standard measurement update.
- Propagate the HMM using its transition matrix.
- Produce RUL from the state posterior and approved operating-condition assumptions.
- Explicitly mark the prediction as prediction-only.

If the tool is independently known to remain operational, condition on survival even when no sensor modality is available.

If no survival information is available, retain the unconditional failure probability.
