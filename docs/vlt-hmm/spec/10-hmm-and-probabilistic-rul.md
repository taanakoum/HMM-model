<!-- VLT-HMM master spec, §20–23. Verbatim from the user's master prompt; read docs/vlt-hmm/INDEX.md and REPO_RECONCILIATION.md first. -->

# 20. HMM INTEGRATION

Preserve the existing HMM as the primary lifecycle degradation model.

Do not remove the HMM simply because VLT uses a direct regression head.

The fused embedding represents observation evidence.

The HMM represents latent physical degradation progression.

## 20.1 Hidden states

Assuming the verified existing configuration:

Degradation state:

D ∈ {0,1,2,3}.

Operating regime:

R ∈ {0,1,2}.

Combined transient state:

S = (D,R).

Add absorbing failure state F.

Number of states:

K_S = 4×3+1 = 13.

Index:

s = 3d+r for transient states.

s_F = 12.

Interpret degradation stages provisionally as:

- D0: healthy/initial.
- D1: early degradation.
- D2: advanced degradation.
- D3: critical degradation.

Do not claim these latent states correspond to experimentally validated physical wear thresholds unless supporting measurements exist.

Do not label operating regimes as low/medium/high load unless empirical analysis verifies the interpretation.

## 20.2 Continuous-time transition generator

Define:

Q(c) ∈ R^(13×13).

Allowed degradation transitions:

(d,r) → (d+1,r).

No instantaneous backward degradation transitions.

Define positive degradation rates:

λ_(d,r)(c) = softplus(b_d + u_r + w_dᵀh_cond).

Where h_cond ∈ R^16.

Operating-regime transitions:

(d,r) → (d,r') for r' ≠ r.

Rates:

ν_(r,r')(c) = softplus(b_(r,r') + w_(r,r')ᵀh_cond).

Initially permit failure transitions:

(3,r) → F.

Failure rates:

λ_F,r(c) = softplus(b_F + u_r + w_Fᵀh_cond).

All prohibited off-diagonal entries equal zero.

Diagonal entries:

Q_(s,s) = −Σ_(s'≠s)Q_(s,s').

Absorbing state:

Q_(F,s) = 0 for every s.

Mandatory generator properties:

- Off-diagonal entries nonnegative.
- Every row sums to zero.
- Failure state absorbing.
- All entries finite.

Parameter sharing across degradation states and regimes is preferred over an unrestricted transition matrix.

Monotonic latent degradation is an architectural constraint. It does not imply the posterior expected degradation must never decrease after receiving new evidence.

A filtering posterior may revise its belief about the current state.

## 20.3 Transition matrix

Define:

Δτ_(i,j) = τ_(i,j) − τ_(i,j−1).

Require Δτ ≥ 0.

Assuming piecewise-constant operating conditions:

P_HMM,(i,j) = matrix_exp(Q(c_interval)Δτ_(i,j)).

Dimensions:

13 × 13.

For multiple condition segments, multiply the corresponding transition matrices in chronological order.

Rates must use the inverse units of the exposure clock.

For example, inverse cutting minutes.

Do not substitute observation count for cutting duration without explicitly defining the resulting model.

Verify:

P_HMM ≥ 0 within numerical tolerance.

P_HMM 1 = 1.

P_HMM[F,F] = 1.

If Δτ = 0:

P_HMM = I.

Although instantaneous transitions only permit adjacent degradation states, the matrix exponential can correctly represent multiple forward transitions over a finite interval.

## 20.4 Initial state distribution

Define:

π_0 ∈ Δ^(K_S−1).

If the tool is verified to begin in a healthy state, initialize probability on degradation state D0 across the possible regimes.

Otherwise use a documented initial-state prior.

Do not force tools starting at unknown wear levels to be healthy.

The initial distribution must not depend on future observations.

---

# 21. HMM OBSERVATION MODEL

Implement two interchangeable observation models where compatible with the repository.

## 21.1 Neural evidence potentials

Define observation input:

v_obs = [z^F;h_cond] ∈ R^80.

Observation network:

80 → 64 → 13.

Output:

ℓ_s = MLP_obs(v_obs)_s.

Positive state potentials:

ψ_s = exp(ℓ_s).

These are discriminative evidence potentials, not necessarily normalized generative likelihoods p(z|s).

Document this distinction.

Do not claim a standard generative HMM observation likelihood unless the model actually implements one.

## 21.2 Optional Gaussian emission model

Retain or implement a generative comparison:

p(z^F|S=s) = N(z^F;μ_s,Σ_s).

Where:

μ_s ∈ R^64.

Initially use shared or diagonal covariance.

Do not estimate unrestricted separate 64×64 covariance matrices for all states given the small dataset.

If trainable embeddings and Gaussian emissions are optimized jointly, check for representation collapse and degenerate covariance estimates.

## 21.3 Fresh-evidence reliability

Let:

ρ_fresh^m = ρ_effective^m × fresh_mask^m.

Static context must not contribute repeatedly as a fresh dynamic observation.

Define an initial observation-update strength:

ω = 1 − Π_m(1−ρ_fresh^m).

This is a heuristic combining reliability contributions.

It does not establish statistical independence between modalities.

Tempered evidence:

log ψ_tilde_s = ωℓ_s.

If no new dynamic evidence exists:

ω = 0,

and ψ_tilde_s = 1 for every state.

When at least one fresh modality exists, historical content may condition its interpretation, but reused historical information must not be repeatedly treated as independently acquired evidence.

Implement a separate fresh-only evidence ablation to verify this behavior.

---

# 22. CAUSAL HMM FILTERING

Define:

π_(i,j,s) = p(S_(i,j)=s | observations available through j).

## 22.1 Prediction step

π^-_(i,j) = π_(i,j−1) P_HMM,(i,j).

## 22.2 Measurement update

π_(i,j,s) = π^-_(i,j,s)ψ_tilde_(i,j,s) / Σ_k[π^-_(i,j,k)ψ_tilde_(i,j,k)].

Use log-space computations:

log π_s = log π^-_s + log ψ_tilde_s − logsumexp_k(log π^-_k + log ψ_tilde_k).

Use stable numerical safeguards.

## 22.3 Survival conditioning

If the current observation establishes that the tool is still operational:

π_F = 0,

and renormalize transient probabilities.

Calculate the predicted failure-event probability before applying survival conditioning so that event supervision remains meaningful.

For verified terminal failure, use the appropriate failure observation.

For planned tool replacement or incomplete recording, use the verified censoring semantics.

Do not equate every final recorded observation with physical failure.

## 22.4 No measurement update

When all measurement modalities are absent or no new dynamic observations exist:

π_(i,j) = π^-_(i,j),

subject only to independently available survival information.

## 22.5 Marginal state distributions

Degradation marginal:

p(D=d|o_1:j) = Σ_r π_(d,r).

Regime marginal:

p(R=r|o_1:j) = Σ_d π_(d,r).

Conditional expected degradation:

E[D|alive] = Σ_d d Σ_r π_(d,r)/(1−π_F).

Conditional posterior entropy:

H(π_alive) = −Σ_s π_alive,s log(π_alive,s+ε).

Return and visualize these quantities.

## 22.6 Causal evaluation

Use filtered posteriors for online RUL prediction.

Do not use forward-backward smoothed posteriors for reported online performance.

Smoothing may be used separately for offline scientific analysis if explicitly labeled.

Never feed test RUL labels into HMM filtering.

---

# 23. PROBABILISTIC RUL PREDICTION

Retain both a neural probabilistic RUL mechanism and a CT-HMM first-passage mechanism.

## 23.1 Neural state-conditioned RUL

For each transient state s:

Y|S=s ∼ LogNormal(μ_s,σ_s²).

Prediction head input:

h_RUL = [z^F;π;h_cond;r_status].

Dimensions:

64+13+16+16 = 109.

Architecture:

109 → 64 → 24.

Outputs:

- μ ∈ R^12.
- Raw scale parameters ∈ R^12.

Positive scales:

σ_s = softplus(raw_σ_s)+σ_min.

Use σ_min > 0.

Define normalized transient posterior:

π_alive,s = π_s/(1−π_F).

Conditional RUL mixture:

p(y|alive,o_1:j) = Σ_(s=0)^11 π_alive,s LogNormal(y;μ_s,σ_s²).

Expected RUL:

E[Y] = Σ_s π_alive,s exp(μ_s+σ_s²/2).

Second moment:

E[Y²] = Σ_s π_alive,s exp(2μ_s+2σ_s²).

Variance:

Var(Y) = E[Y²]−E[Y]².

Use numerically stable mixture log-likelihood calculations with logsumexp.

Bound or regularize distribution parameters to avoid overflow and degenerate scales.

For verified failure:

RUL = 0.

Do not evaluate a lognormal density at zero.

## 23.2 Simpler probabilistic baseline

Implement a single-distribution head:

109 → 64 → 2.

Outputs one location and one positive scale parameter.

Compare this with the 12-component state-conditioned mixture.

Retain the more complex mixture only if it improves held-out accuracy and probabilistic calibration.

The mixture's state-specific parameters may otherwise be poorly identifiable with ten independent lifecycles.

## 23.3 Prediction-only RUL

When no measurement evidence is available, use either:

- HMM first-passage prediction, as the primary physically interpretable fallback.
- A separately trained posterior-only probabilistic head.

A posterior-only head may use:

[π;h_cond;r_status] ∈ R^45.

Do not pass an arbitrary missing fused embedding to a head that was never trained under that condition.

Explicitly test prediction-only RUL during structured outages.

## 23.4 First-passage RUL

Let Q_tr be the 12×12 transient generator submatrix.

Conditional on current survival and a specified future operating-condition scenario:

S_Y(t) = π_alive exp(Q_tr t)1.

Failure CDF:

F_Y(t) = 1−S_Y(t).

Expected first-passage RUL:

E[Y]_HMM = π_alive(−Q_tr)^(-1)1.

Use linear solves instead of explicit inversion.

Require that the selected transient process eventually reaches the absorbing state.

If the generator is ill-conditioned or absorption is not assured, report the issue rather than producing an invalid expected lifetime.

The p-th failure-time quantile satisfies:

F_Y(t_p) = p.

Use numerical root finding or bounded grid interpolation.

For time-varying future conditions, propagate through the specified piecewise generators.

Do not use the realized future operating-condition trajectory of a test tool unless that trajectory would genuinely be known at prediction time.

Separate:

- Constant current-condition forecast.
- Planned-condition forecast.
- Explicit scenario-based forecast.

Document the future-condition assumption for every first-passage prediction.
