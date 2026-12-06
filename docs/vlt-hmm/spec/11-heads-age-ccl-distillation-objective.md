<!-- VLT-HMM master spec, §24–28. Verbatim from the user's master prompt; read docs/vlt-hmm/INDEX.md and REPO_RECONCILIATION.md first. -->

# 24. AUXILIARY MODALITY HEADS

Reproduce VLT's independent modality supervision.

For modality m:

ŷ_n^m = g_m(z_n^m).

Head architecture:

64 → 32 → 1.

The heads predict the same normalized RUL target.

Use a positive output activation if appropriate for the target definition.

For fusion:

ŷ_n^F = g_F(z_n^F).

Head architecture:

64 → 32 → 1.

The purpose of auxiliary heads is to:

- Prevent inactive or undertrained branches.
- Estimate modality-specific predictive usefulness.
- Support AGE.
- Support CCL.
- Diagnose modality dominance.
- Provide unimodal comparisons.

The final reported HMM prediction should be distinguished from the auxiliary fused point prediction.

---

# 25. ADAPTIVE GRADIENT ENHANCEMENT

Reproduce VLT's AGE mechanism with explicit corrections for missing modalities and frozen backbones.

## 25.1 Masked modality losses

For modality m, define a valid supervision mask:

v_n^m = a_effective,n^m × target_valid_n.

Branch loss:

L_m = Σ_n v_n^m ℓ(ŷ_n^m,y_n)/(Σ_n v_n^m+ε).

Initially use MSE or Huber on normalized RUL.

For censored or unavailable point targets, exclude them from ordinary point-regression supervision unless an appropriate censor-aware loss is implemented.

Skip branch loss if no valid observations exist.

Fused auxiliary loss:

L_F = mean_valid ℓ(ŷ^F,y).

## 25.2 Modality confidence

Paper-inspired confidence:

s_m = 1/(1+L_m).

s_F = 1/(1+L_F).

Use exponential moving averages for stability:

L̄_m,t = βL̄_m,t−1 + (1−β)L_m,t.

Initial β = 0.95.

Then:

s_m = 1/(1+L̄_m).

Update EMA only when valid branch observations exist.

Estimate fused confidence on observations comparable to those used for the corresponding branch confidence where possible.

These are loss-derived optimization confidence scores, not calibrated predictive probabilities.

## 25.3 Adaptive enhancement

Define:

c_m = 1 + γ q̄_m max(s_F−s_m,0)/(s_F+ε).

Initial γ = 0.5.

q̄_m is the mean quality of valid observations for modality m.

This limits unnecessary enhancement of branches receiving severely corrupted information.

Detach confidence and scaling coefficients from the computational graph.

## 25.4 Reference gradient

Original VLT uses temporal gradient norms as an anchor.

However, the paper also describes freezing the temporal branch in stage two.

Resolve this explicitly:

Freeze the temporal backbone but keep the temporal adapter trainable.

Define disjoint parameter groups:

θ_T,A, θ_V,A, θ_K,A.

Compute:

g_m = ∇_(θ_m,A)L_total.

The temporal adapter provides the reference:

G_T = ||g_T||_2.

Auxiliary gradient norm:

G_m = ||g_m||_2.

Scaling:

r_m = c_m G_T/(G_m+ε).

Clip:

r_m = clip(r_m,0.5,2.0).

Then:

g̃_m = r_m g_m for m ∈ {V,K}.

g̃_T = g_T.

Initially restrict AGE to comparable trainable adapter parameter groups.

Do not include large frozen backbones or shared fusion parameters in the reference calculation.

## 25.5 Edge cases

Skip AGE for a modality when:

- The modality has no valid observations.
- Its gradient is missing.
- Its gradient norm is non-finite.
- The temporal reference gradient is missing.
- The reference norm is below a numerical threshold.

Do not silently replace a missing reference with zero and suppress all auxiliary updates.

An EMA gradient reference is an optional later experiment.

## 25.6 Implementation order

For mixed-precision training:

1. Compute total loss.
2. Backpropagate.
3. Unscale optimizer gradients.
4. Compute valid adapter gradient norms.
5. Apply AGE.
6. Apply global gradient clipping.
7. Optimizer step.
8. Update scheduler.

If gradient accumulation is used, apply AGE consistently at optimizer-step boundaries after the accumulated gradients are available.

Log gradient norms before and after modulation.

AGE balances gradient magnitude. It does not directly guarantee resolution of conflicting gradient directions.

PCGrad or another directional method may be evaluated separately, not silently included in the VLT reproduction.

---

# 26. CROSS-BRANCH CONSISTENCY LEARNING

Define modality pairs:

P_pairs = {(T,V),(T,K),(V,K)}.

For observation n and pair (m,k):

w_(n,mk) = a_effective,n^m a_effective,n^k ρ_n^m ρ_n^k s_m s_k.

Consistency:

L_CCL = Σ_n Σ_(m,k) w_(n,mk)(ŷ_n^m−ŷ_n^k)² / (Σ_n Σ_(m,k)w_(n,mk)+ε).

Apply only when:

- Both modalities are valid.
- Both correspond to compatible information at the prediction time.
- Their confidence and quality justify consistency.

Detach reliability weights where necessary to prevent the model from artificially reducing the loss by declaring all modalities unreliable.

If no valid modality pairs exist, return zero loss.

Initial coefficient:

λ_CCL = 0.05.

Compare:

λ_CCL ∈ {0,0.01,0.05,0.1}.

Do not force raw image, text and temporal embeddings to be equal.

Different modalities contain complementary information.

A current visual observation may reveal wear not visible in a short force window.

Excessive consistency may suppress useful modality-specific information.

Monitor unimodal and fused validation accuracy to identify negative transfer.

---

# 27. FULL-TO-PARTIAL MODALITY DISTILLATION

Implement as an optional robustness extension.

For naturally complete observations:

Teacher representation:

z_full = F(Z^T,Z^V,Z^K).

Student representation:

z_drop = F(Z^T,Z^V,Z^K,a_effective).

The student receives only information permitted by the effective mask.

Point-prediction distillation:

L_distill = mean_valid w_n(ŷ_drop−stopgrad(ŷ_full))².

Use a detached teacher.

Initially use the same model with a full-modality view.

Optionally evaluate an EMA teacher later.

The teacher must only access modalities genuinely available at the prediction time.

Do not generate or retrieve missing modalities using future information.

Initial coefficient:

λ_distill = 0.05.

Distillation must not force incomplete-modality predictions to have the same uncertainty as complete-modality predictions.

The student may legitimately be less certain.

Optionally compare expected HMM degradation states:

L_state_cons = (E[D]_drop−stopgrad(E[D]_full))².

Only apply this optional regularizer to reliable teacher observations.

Do not force equality between complete and incomplete HMM posteriors.

---

# 28. COMPLETE TRAINING OBJECTIVE

Implement all loss components separately and expose their coefficients in configuration.

## 28.1 Probabilistic RUL likelihood

For positive uncensored RUL:

L_NLL,n = −log Σ_s π_alive,n,s p(y_n|s).

Use logsumexp.

For right-censored RUL with known lower bound y_c:

L_censored,n = −log P(Y>y_c).

Use a stable survival-function computation.

Normalize using valid target observations.

Do not use fabricated exact point targets for censored observations.

## 28.2 Point-prediction loss

L_point = mean_valid Huber(E[Y]−y).

Huber:

Huber_δ(e) = 0.5e² when |e|≤δ,

otherwise δ(|e|−0.5δ).

Normalize targets using training-fold information.

Use a positive target scaling factor if required by the lognormal distribution.

Do not z-score positive RUL into negative values and then apply a lognormal likelihood.

## 28.3 HMM event loss

Before survival conditioning:

p_F,j = [π_(j−1)P_HMM,j]_F.

For an observed failure interval:

L_event,j = −log(p_F,j+ε).

For an observed survival interval:

L_event,j = −log(1−p_F,j+ε).

Sum interval contributions within each lifecycle.

Apply correct censoring semantics.

The number of independent failures is limited by the number of tool lifecycles, not the number of individual windows.

Do not count overlapping RUL targets and repeated observations as independent terminal failure events.

## 28.4 Unimodal supervision

L_uni = Σ_m 1[N_m>0]L_m / (Σ_m 1[N_m>0]+ε).

## 28.5 Physical RUL consistency

Optional:

L_physical = Huber(E[Y]_neural−E[Y]_HMM).

Use only when the first-passage future-condition assumptions are compatible with the target definition.

Initially disable:

λ_physical = 0.

## 28.6 Overall objective

L_total =

L_NLL

+ λ_p L_point

+ λ_e L_event

+ λ_u L_uni

+ λ_f L_F

+ λ_c L_CCL

+ λ_d L_distill

+ λ_b L_bal

+ λ_h L_physical.

Initial proposed weights:

| Loss | Weight |
|---|---:|
| L_NLL | 1.00 |
| L_point | 0.50 |
| L_event | 0.20 |
| L_uni | 0.20 |
| L_F | 0.20 |
| L_CCL | 0.05 |
| L_distill | 0.05 |
| L_bal | 0.01 |
| L_physical | 0.00 |

These are initial research hyperparameters, not established optimal values.

Log raw and weighted losses separately.

Check for double counting of highly correlated objectives.

Do not enable every auxiliary mechanism before establishing a stable baseline.

AGE is gradient modulation performed after differentiation, not an additional scalar loss.
