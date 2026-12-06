<!-- VLT-HMM master spec, §13–16. Verbatim from the user's master prompt; read docs/vlt-hmm/INDEX.md and REPO_RECONCILIATION.md first. -->

# 13. VISUAL ENCODER

Use the actual supplied images.

Preserve the existing DINOv2 implementation initially.

For a proposed DINOv2 ViT-S/14 checkpoint:

Input:

I_n ∈ R^(3×224×224).

Patch size = 14.

Number of spatial patches:

N_patch,V = (224/14)² = 256.

Assuming no register tokens:

H_V,raw ∈ R^(257×384).

Extract:

- One global CLS token.
- A spatial grid of 16×16 patch tokens.

Adaptively pool the spatial grid to 4×4:

H_V,local ∈ R^(16×384).

Concatenate:

H_V ∈ R^(17×384).

Apply visual adapter:

Z^V = A_V(H_V) ∈ R^(17×64).

Pooled visual representation:

z^V = Pool(Z^V) ∈ R^64.

Read actual hidden size, patch size, special tokens and image normalization requirements from the checkpoint configuration.

Do not hardcode assumptions that conflict with the existing encoder variant.

## 13.1 Visual augmentations

Support:

- Moderate brightness variation.
- Moderate contrast variation.
- Mild blur.
- Low-intensity noise.
- Small occlusions.
- Small random erasing.
- Physically justified geometric transformations.

Do not aggressively crop away the tool-wear region.

Use a verified region of interest when available.

Ensure augmentations preserve the meaning of the RUL label.

## 13.2 Visual training

Initially freeze the entire visual backbone.

Train:

- Visual projection.
- Visual pooling.
- Visual reliability module.
- Visual auxiliary head.

Later compare:

- Fully frozen DINOv2.
- Last-block fine-tuning.
- Parameter-efficient fine-tuning.

Retain a more complex visual training strategy only if grouped validation improves.

---

# 14. TEXT ENCODER

Use the independently provided text.

Do not generate prompts from time-series statistics or spectral images.

Retain the existing Qwen3 checkpoint or another verified existing text encoder.

For an illustrative Qwen3-0.6B configuration:

Hidden dimension d_K = 1024.

Initial maximum sequence length L_K = 128.

Increase the maximum length when the text audit indicates meaningful information is truncated.

Tokenize:

W_n = Tokenizer(T_n).

Output:

H_K,raw ∈ R^(L_K×d_K).

Apply a valid-token attention mask.

## 14.1 Global text representation

Use masked mean pooling or a checkpoint-appropriate pooling strategy:

h^K = Σ_l m_lH_l/(Σ_l m_l+ε).

For Qwen3-0.6B:

h^K ∈ R^1024.

## 14.2 Multiple semantic tokens

Project text token embeddings:

H_K,projected ∈ R^(L_K×64).

Introduce four learnable semantic queries:

Q_K ∈ R^(4×64).

Compute:

Z^K = CrossAttention(Q_K,H_K,projected,H_K,projected).

Output:

Z^K ∈ R^(4×64).

Pool:

z^K ∈ R^64.

The four semantic tokens can capture distinct information about the tool, inspection, physical condition and operating context.

Do not claim these interpretations are guaranteed without analysis.

## 14.3 Text training

Initially freeze the language backbone.

Train the text adapter and semantic pooling.

Later evaluate LoRA:

W_updated = W + (α_LoRA/r)BA.

Where:

A ∈ R^(r×d_in),

B ∈ R^(d_out×r).

Initial rank r = 4.

Compare LoRA only after the frozen text baseline is established.

Do not fully fine-tune the language model by default given the dataset size.

---

# 15. MODALITY ADAPTERS

All encoders must map to a common dimension:

d = 64.

Define:

A_m : R^(d_m) → R^64.

Architecture:

A_m(h) = LN(W_m2 Dropout(GELU(W_m1 LN(h) + b_m1)) + b_m2).

Initial adapter dimensions:

| Adapter | Input | Hidden | Output |
|---|---:|---:|---:|
| Temporal | 128 | 128 | 64 |
| Vision | 384, checkpoint-dependent | 128 | 64 |
| Text | 1024, checkpoint-dependent | 128 | 64 |
| Statistics | d_stats | 32 | 16 |
| Conditions | d_c | 32 | 16 |
| Modality metadata | 5 initially | 16 | 64 |

Adapter dropout = 0.15.

Add learnable modality type embeddings:

e_T,e_V,e_K ∈ R^64.

For every valid modality token:

Z_hat^m[p] = Z^m[p] + e_m.

The initial token budget for C = 3 is:

- Temporal: 16 tokens.
- Vision: 17 tokens.
- Text: 4 tokens.

Total content tokens = 37.

Do not enforce a fixed token count when actual modality masks reduce the number of valid tokens.

---

# 16. OPERATING-CONDITION CONDITIONING

Let:

c_n ∈ R^(d_c).

Encode:

h_cond = MLP_cond(c_n) ∈ R^16.

Architecture:

d_c → 32 → 16.

Introduce FiLM conditioning:

γ_m = W_γ,m h_cond + b_γ,m.

β_m = W_β,m h_cond + b_β,m.

Conditioned embedding:

Z_cond^m = (1+γ_m) ⊙ Z^m + β_m.

Where:

γ_m,β_m ∈ R^64.

Broadcast across modality tokens.

Initialize FiLM output layers close to zero to approximate identity at initialization.

Use FiLM on temporal representations first.

Only extend to vision and text if validation supports the modification.

If operating conditions are unavailable, introduce explicit condition-validity masks and an unknown-condition representation.

Do not fabricate operating parameters.

The interpretation is that the same measured force may correspond to different degradation states under different machining conditions.
