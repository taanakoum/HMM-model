<!-- VLT-HMM master spec, §4–5. Verbatim from the user's master prompt; read docs/vlt-hmm/INDEX.md and REPO_RECONCILIATION.md first. -->

# 4. GLOBAL MATHEMATICAL NOTATION

Let the dataset be:

D = {D_i : i = 1,...,M}

where M = 10 physical tools.

Tool i has N_i chronological observations:

D_i = {o_(i,j) : j = 1,...,N_i}.

Define an observation as:

o_(i,j) = (X_(i,j), I_(i,j), T_(i,j), c_(i,j), τ_(i,j), a_(i,j), y_(i,j)).

Notation:

| Symbol | Definition | Dimensions |
|---|---|---|
| i | Physical tool index | Scalar |
| j | Chronological observation index | Scalar |
| M | Number of physical tools | Scalar |
| N_i | Observations for tool i | Scalar |
| X | Multivariate sensor window | L × C |
| I | Actual tool image | 3 × H × W |
| T | Provided textual description | Variable |
| c | Operating conditions | d_c |
| τ | Accumulated cutting exposure | Scalar |
| Δτ | Exposure since previous observation | Scalar |
| a | Natural modality availability | 3 |
| y | RUL target | Scalar |
| L | Time-series window length | Scalar |
| C | Number of sensor channels | Scalar |
| B | Tool trajectory batch size | Scalar |
| J | Maximum padded trajectory length | Scalar |
| N_B | Number of valid observations in a batch | Scalar |
| d | Common embedding dimension | 64 initially |
| d_T | Temporal encoder hidden dimension | 128 initially |
| d_V | Visual encoder hidden dimension | Checkpoint-dependent |
| d_K | Text encoder hidden dimension | Checkpoint-dependent |
| P | Temporal patch length | Scalar |
| S | Temporal patch stride | Scalar |
| N_P | Number of temporal patches | Scalar |
| N_T | Temporal token count | Scalar |
| N_V | Visual token count | Scalar |
| N_K | Text token count | Scalar |
| E | Number of temporal experts | Scalar |
| k | Number of selected experts | Scalar |
| ρ^m | Reliability of modality m | [0,1] |
| z^m | Pooled modality embedding | d |
| Z^m | Modality token representation | N_m × d |
| z^F | Fused embedding | d |
| π | Filtered HMM state posterior | K_S |
| Q | Continuous-time transition generator | K_S × K_S |
| P_HMM | HMM transition matrix | K_S × K_S |
| K_S | Number of HMM states | 13 initially |

Use modality index:

m ∈ M_modalities = {T,V,K}.

Use superscript T for temporal modality only when it cannot be confused with matrix transpose.

Use a separate variable for patch stride and HMM state.

All tensor dimensions must be explicitly verified using assertions and documented module interfaces.

---

# 5. TWO DISTINCT TEMPORAL SCALES

The architecture must distinguish two time scales.

## 5.1 High-frequency temporal scale

Within an individual cutting observation:

X_(i,j) ∈ R^(L×C).

The temporal encoder learns:

- Local force dynamics.
- Oscillatory patterns.
- Periodicity.
- Transient fluctuations.
- Force amplitude.
- Cross-sensor relationships.
- Frequency-domain characteristics.

## 5.2 Lifecycle degradation scale

Across successive cutting observations:

(z^F_(i,1),...,z^F_(i,N_i)).

The HMM learns:

- Gradual degradation progression.
- Changes in operating regime.
- Long-term state evolution.
- Failure probability.
- Remaining cutting exposure.
- State uncertainty.

Do not confuse temporal sensor samples with chronological lifecycle observations.

Do not run the HMM independently over every high-frequency sensor sample unless the existing problem formulation explicitly requires it.

An observation-level encoder should produce one representation, or a controlled set of pooled representations, for each chronological HMM step.
