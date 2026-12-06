<!-- VLT-HMM master spec, §9–12. Verbatim from the user's master prompt; read docs/vlt-hmm/INDEX.md and REPO_RECONCILIATION.md first. -->

# 9. TEMPORAL ENCODER ARCHITECTURE

Implement interchangeable temporal encoders.

## T0 — Existing Mantis-8M

Preserve the existing implementation as a baseline.

Verify its actual handling of multivariate signals.

If its native interface is univariate, encode channels using the documented checkpoint interface and introduce an explicit cross-channel aggregation mechanism.

Do not incorrectly assume a pretrained univariate encoder natively models cross-channel relationships.

## T1 — Multivariate PatchTST

Implement PatchTST-style channel-independent temporal encoding followed by explicit cross-channel interaction.

## T2 — Multivariate PatchTST-MoE

Extend T1 with lightweight temporal experts and sparse routing.

All three encoders must expose a compatible output contract:

- Temporal tokens Z^T ∈ R^(N_B×N_T×64).
- Pooled embedding z^T ∈ R^(N_B×64).
- Token validity mask.
- Optional router probabilities.
- Optional expert-balance loss.
- Diagnostic metadata.

The temporal backbone's hidden output dimension may differ from 64. Use adapters to enforce the final shared interface.

---

# 10. MULTIVARIATE PATCHTST IMPLEMENTATION

## 10.1 Initial hyperparameters

Use the following provisional configuration:

- Window length L = 256.
- Patch length P = 32.
- Patch stride S = 16.
- Hidden dimension d_T = 128.
- Transformer layers = 3.
- Attention heads = 4.
- Attention head dimension = 32.
- Feed-forward dimension = 256.
- Transformer dropout = 0.10.
- Shared output dimension d = 64.

These values are starting points, not experimentally established NONASTREDA parameters.

Inspect actual sampling frequency and signal length before selecting L.

Do not arbitrarily truncate long machining recordings.

If necessary, segment a recording into multiple valid subwindows, encode each subwindow and pool them into one operation-level representation.

## 10.2 Patching

Without end padding:

N_P = floor((L − P)/S) + 1.

With L = 256, P = 32 and S = 16:

N_P = 15.

For channel c and patch p:

x_(n,c,p) = X_n[pS : pS+P,c].

x_(n,c,p) ∈ R^P.

The complete patch tensor is:

X_patch ∈ R^(N_B×C×N_P×P).

For C = 3:

X_patch ∈ R^(N_B×3×15×32).

Track the validity mask of each patch.

## 10.3 Patch embedding

Define:

h^(0)_(n,c,p) = W_P x_(n,c,p) + b_P + e_p + e_c.

Dimensions:

- W_P ∈ R^(128×32).
- b_P ∈ R^128.
- e_p ∈ R^128: temporal positional embedding.
- e_c ∈ R^128: sensor-channel embedding.

Output:

H^(0) ∈ R^(N_B×C×N_P×128).

Sensor-channel embeddings identify measurement axes or sensor types, not physical tool IDs.

## 10.4 Temporal attention

For each channel, process patches using shared Transformer parameters.

For one attention head:

Q = HW_Q

K = HW_K

V = HW_V.

Q,K,V ∈ R^(N_P×32).

Attention:

Attn(Q,K,V) = softmax(QKᵀ/√32 + M_patch)V.

M_patch excludes invalid patch positions.

Use pre-normalization Transformer blocks:

U = H + Dropout(MHA(LN(H)))

H_next = U + Dropout(FFN(LN(U))).

FFN dimensions:

128 → 256 → 128.

Activation: GELU.

The Transformer parameters should be shared across channels initially.

## 10.5 Cross-channel attention

After temporal encoding:

H ∈ R^(N_B×C×N_P×128).

Transpose:

H_channel ∈ R^(N_B×N_P×C×128).

At every valid patch position p:

H_cross[n,p] = H_channel[n,p] + MHA_C(LN(H_channel[n,p])).

The attention operation is performed across C sensors.

Use channel validity masks in the attention logits.

This captures interactions between force components.

Ignoring hidden-dimension factors, factorized temporal and channel attention has complexity:

O(CN_P² + N_PC²),

rather than fully flattening channel-patch tokens:

O(C²N_P²).

## 10.6 Temporal token pooling

Generate three complementary token groups:

1. Chronological tokens.
2. Sensor-specific tokens.
3. Global statistical/context token.

For chronological tokens, pool across channels at each patch position using masked attention or masked mean pooling.

Then adaptively pool the patch sequence to 12 temporal tokens:

H_chrono ∈ R^(N_B×12×128).

For sensor-specific tokens, pool each channel across valid patches:

H_sensor ∈ R^(N_B×C×128).

For the global statistical token, combine pooled temporal features with causal statistics.

H_global ∈ R^(N_B×1×128).

Concatenate:

H^T = [H_chrono; H_sensor; H_global].

Shape:

N_B × (12+C+1) × 128.

For C = 3:

N_T = 16.

Apply the temporal adapter:

Z^T = A_T(H^T) ∈ R^(N_B×16×64).

Use masked pooling:

z^T = Pool(Z^T) ∈ R^(N_B×64).

If the actual channel count differs, update token dimensions dynamically.

---

# 11. TIME-AWARE MIXTURE-OF-EXPERTS

Reproduce VLT's temporal specialization mechanism without introducing unnecessary model size.

Use a shared PatchTST backbone followed by lightweight residual experts.

Implement MoE as an optional module that can be enabled or disabled.

## 11.1 Expert input

Let:

u_n = Pool(H_cross[n]) ∈ R^128.

Each expert:

f_e : R^128 → R^128.

Architecture:

f_e(u) = W_e2 GELU(W_e1u + b_e1) + b_e2.

Dimensions:

128 → 64 → 128.

Initial configuration:

- Number of experts E = 4.
- Selected experts k = 2.
- Expert dropout = 0.10.
- Balance-loss coefficient = 0.01.

Also support E = 6, k = 3 as a paper-inspired ablation.

## 11.2 Router

Define:

v_stats ∈ R^16.

v_cond ∈ R^16.

Router input:

r_n = [u_n;v_stats;n_cond] ∈ R^160,

where n_cond denotes the 16-dimensional operating-condition embedding.

Use:

router: 160 → 32 → E.

Expert logits:

ℓ_n = W_r2 GELU(W_r1r_n + b_r1) + b_r2.

Expert probabilities:

p_(n,e) = exp(ℓ_(n,e))/Σ_q exp(ℓ_(n,q)).

Selected experts:

S_n = TopK(p_n,k).

Sparse routing weights:

α_(n,e) = p_(n,e)/Σ_(q∈S_n)p_(n,q), if e ∈ S_n,

and α_(n,e) = 0 otherwise.

The weights must satisfy:

α_(n,e) ≥ 0,

Σ_e α_(n,e) = 1.

## 11.3 Expert aggregation

Compute:

h_MoE,n = u_n + Σ_e α_(n,e)f_e(u_n).

Use the MoE representation to construct the global temporal token.

Keep the chronological and sensor-specific tokens from the shared temporal backbone.

This preserves detailed temporal information rather than reducing the entire sensor recording to a single routed vector.

## 11.4 Expert load balancing

Paper-inspired importance:

U_e = Σ_n α_(n,e).

Hard utilization:

V_e = Σ_n 1[e ∈ S_n].

Define:

CV²(v) = Var(v)/(Mean(v)² + ε).

The original paper uses:

L_bal = CV²(U) + CV²(V).

Hard utilization counts are not differentiable.

Implement a differentiable expected-load proxy:

V_soft,e = Σ_n p_(n,e).

Use:

L_bal = CV²(U) + CV²(V_soft).

Retain V_e for diagnostics.

Compare this approximation with other differentiable load-balancing formulations only as controlled experiments.

Do not assume experts specialize in predefined physical patterns.

Investigate learned specialization by comparing routing probabilities against operating conditions, force statistics and degradation stages.

---

# 12. ADDITIONAL LEAKAGE-FREE TEMPORAL FEATURES

VLT converts time series into spectral images. In my project, retain real images in the visual branch.

Implement temporal statistics and spectral information as an additional temporal feature pathway.

All features must be causal and computed from the current or historical available measurements.

## 12.1 Time-domain features

Extract per sensor channel:

1. Mean.
2. Standard deviation.
3. RMS.
4. Absolute peak.
5. Interquartile range.
6. Skewness.
7. Kurtosis.
8. Linear trend slope.

RMS:

RMS(x) = sqrt((1/L)Σ_l x_l²).

Linear slope:

Slope(x) = Σ_l(l−l_mean)(x_l−x_mean)/Σ_l(l−l_mean)².

Feature dimensions:

f_stat ∈ R^(8C).

Use numerical safeguards for constant signals and invalid samples.

## 12.2 Frequency-domain features

Compute the real FFT using the appropriate sampling frequency.

F_(c,k) = Σ_(l=0)^(L−1) x_(l,c) exp(−i2πkl/L).

Define power:

P_(c,k) = |F_(c,k)|²/L,

or use a consistently normalized PSD estimator when physically appropriate.

Extract eight features per channel:

1. Spectral energy.
2. Dominant non-DC frequency.
3. Spectral centroid.
4. Spectral entropy.
5. Low-band energy.
6. Mid-band energy.
7. High-band energy.
8. High-to-low energy ratio.

Spectral centroid:

SC = Σ_k f_kP_k/(Σ_kP_k + ε).

Normalized spectral probabilities:

q_k = P_k/(Σ_lP_l + ε).

Spectral entropy:

SE = −Σ_k q_k log(q_k + ε).

Use actual frequency values in Hz.

Select frequency bands using documented sampling characteristics and physical machining knowledge, or training-only statistics.

Do not hardcode physically meaningless frequency bands.

Apply suitable detrending and windowing for spectral extraction while retaining absolute amplitude information through time-domain statistics.

Feature dimensions:

f_FFT ∈ R^(8C).

## 12.3 Cross-channel features

For each unordered channel pair (c1,c2):

- Pearson correlation.
- RMS amplitude ratio.

Correlation:

ρ_(c1,c2) = Cov(x_c1,x_c2)/(σ_c1σ_c2 + ε).

Amplitude ratio:

r_(c1,c2) = RMS(x_c1)/(RMS(x_c2)+ε).

Dimensions:

d_cross = 2 × binomial(C,2).

Total statistical dimension:

d_stats = 16C + 2 × binomial(C,2).

For C = 3:

d_stats = 54.

Statistical adapter:

d_stats → 32 → 16.

Output:

v_stats ∈ R^16.

If a required channel is unavailable, mask the affected features and provide missing-feature indicators.

## 12.4 Causal history features

For an observation-level feature v_(i,j):

First difference:

Δv_(i,j) = v_(i,j) − v_(i,j−1).

Rolling mean:

mean_w(v_(i,j)) = (1/w)Σ_(k=0)^(w−1)v_(i,j−k).

EWMA:

m_(i,j) = βv_(i,j) + (1−β)m_(i,j−1).

Initially test windows w ∈ {3,5}.

Use valid-history masks for incomplete histories.

Do not use centered rolling windows, future measurements or full-lifecycle normalization.

When dropping the temporal modality, ensure historical temporal features are also masked according to the simulated outage semantics.

A separate experiment may permit genuinely available past sensor history, but distinguish that from a strict temporal-modality removal experiment.

## 12.5 Timestamp and exposure encoding

If timestamps or cutting exposure have meaningful continuous structure, introduce Fourier features:

φ(t) = [sin(2πf_1t), cos(2πf_1t),...,sin(2πf_Rt),cos(2πf_Rt)].

Initial R = 4, producing eight dimensions.

Time scales must be physically meaningful or estimated using training tools only.

Never normalize time using the actual final lifetime of the evaluated tool.

Compare:

- No timestamp embedding.
- Raw/log accumulated exposure.
- Fourier encoding.
- Learnable Time2Vec encoding.

Retain only features that improve unseen-tool generalization.
