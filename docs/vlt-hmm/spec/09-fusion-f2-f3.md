<!-- VLT-HMM master spec, §19. Verbatim from the user's master prompt; read docs/vlt-hmm/INDEX.md and REPO_RECONCILIATION.md first. -->

# 19. VLT-INSPIRED RELIABILITY-AWARE FUSION

Preserve the existing F0 and F1 implementations.

Implement:

- F2: reliability-gated modality attention plus time-centric cross-attention.
- F3: optional F2 plus bottleneck-token fusion.

F2 is the primary proposed VLT-inspired fusion mechanism.

## 19.1 F2 Path A — Modality-level attention

For each valid modality:

z_n^m = Pool(Z_n^m) ∈ R^64.

Construct learned score:

e_n^m = w_gᵀ tanh(W_g z_n^m + U_g r_meta,n^m + b_g).

Dimensions:

W_g,U_g ∈ R^(32×64).

w_g,b_g ∈ R^32.

Incorporate reliability:

e_tilde_n^m = e_n^m + log(ρ_effective,n^m + ε).

Use masked softmax:

α_n^m = a_effective,n^m exp(e_tilde_n^m) / Σ_k[a_effective,n^k exp(e_tilde_n^k)].

For at least one available modality.

The output:

z_alpha = Σ_m α_n^m z_n^m ∈ R^64.

Mandatory properties:

- α_m ≥ 0.
- Σ_m α_m = 1 when valid modalities exist.
- α_m = 0 for absent modalities.

Use stable masked-softmax implementations rather than directly exponentiating uncontrolled logits.

## 19.2 F2 Path B — Time-centric cross-modal attention

Concatenate valid content tokens:

Z = [Z^T;Z^V;Z^K].

For the illustrative configuration:

Z ∈ R^(37×64).

If the temporal modality is available:

q_anchor = z^T ∈ R^64.

If temporal modality is absent:

q_anchor = q_fallback + W_f z_alpha.

Where:

q_fallback ∈ R^64,

W_f ∈ R^(64×64).

The fallback must depend only on available modalities.

Compute:

Q = q_anchor W_Q ∈ R^(1×64).

K = ZW_K ∈ R^(N_content×64).

V = ZW_V ∈ R^(N_content×64).

Use four heads:

d_head = 16.

For head h:

A_h = softmax(Q_h K_hᵀ/√16 + B_mask + B_reliability + B_count).

Availability bias:

B_mask[p] = −∞ for invalid tokens,

otherwise B_mask[p] = 0.

Reliability bias:

B_reliability[p] = log(ρ_m + ε),

for token p belonging to modality m.

Token-count correction:

B_count[p] = −log(N_valid,m),

when enabled.

This reduces artificial preference for modalities with more tokens.

Alternatively implement hierarchical modality-then-token attention.

Output:

z_TC = Concat_h(A_hV_h)W_O ∈ R^64.

Use a residual connection and normalization if justified:

z_TC = LN(q_anchor + Dropout(z_TC)).

## 19.3 F2 final projection

Concatenate:

h_F = [z_alpha;z_TC] ∈ R^128.

Fusion projection:

128 → 128 → 64.

z^F = LN(MLP_F(h_F)).

The downstream HMM interface must remain:

z^F ∈ R^64.

## 19.4 Optional F3 bottleneck attention

Introduce four learnable bottleneck tokens:

U_0 ∈ R^(4×64).

Update:

U_1 = U_0 + CrossAttention(U_0,Z,Z).

U_2 = U_1 + FFN(LN(U_1)).

Pool:

z_B = (1/4)Σ_p U_2[p] ∈ R^64.

Concatenate:

h_F = [z_alpha;z_TC;z_B] ∈ R^192.

Project:

192 → 128 → 64.

F3 is an experimental extension, not a mandatory default.

## 19.5 Fusion diagnostics

Return:

- Fused embedding.
- Modality attention weights.
- Cross-attention weights.
- Available token counts.
- Effective modality masks.
- Reliability scores.
- Whether temporal or fallback query was used.
- Whether the observation is prediction-only.

Attention weights are diagnostic quantities, not automatically causal feature-importance measurements.
