<!-- VLT-HMM spec addendum §47 (2026-12-06): harmonizes the master spec with the existing WP09 implementation. Where this addendum and an earlier section disagree, this addendum wins. Each item says what it overrides. -->

# 47. ADDENDUM — HARMONIZATION WITH THE EXISTING IMPLEMENTATION

Principle: VLT-HMM is built as the next work package (`wp10/`) on top of WP09. It reuses WP09's verified machinery:
- the locked release and splits;
- causal replay and outage views;
- the factorial CT-HMM;
- heads, phases with monitor early stopping, refit, calibration, freeze, fit records, scoring and diagnostics.

It replaces or extends only what the VLT mechanisms require. The WP09 v6 configurations (A0, A1, A1r, A2, A1c) and
their results remain the baseline, unchanged (§44).

## 47.1 Package, configuration and records (overrides §37 layout, §38 format)
- **Package:** code lives in `wp10/` with the responsibilities of §37 (data, features, encoders, adapters,
  robustness, fusion, hmm, heads, losses, training, evaluation). It imports `wp02`–`wp09` modules instead of copying
  them.
- **Configuration:** `configs/wp10.json` in the style of `configs/wp09.json`, carrying every value of §38.
  `architectures` maps new ids to component choices. Values from §38 that conflict with this addendum are replaced
  as stated below.
- **Fit records:** every fit writes the WP09 record contract: `artifacts/wp10/fits/<ds>/fold<k>/<arch>/seed<s>/<role>.json`
  with scopes, history per phase, predictions per view (mean, passage, lo, median, hi, gamma/mu/sd, y attached after
  training, tau_s), diagnostics, warnings and ceilings, plus a `.pt` file. VLT diagnostics go under
  `diagnostics.vlt`: router probabilities, expert utilization, AGE scales and gradient norms, CCL weights, modality
  attention, cross-attention, reliability, prediction-only flags.
  This keeps `wp09.score`, `wp09.diagnose`, `wp09.reforecast` and the RCA tools (metrics, compare, leakage probe,
  monitor) working unchanged.
- **Freeze:** `wp09/freeze.py` is extended through an RCA iteration to hash `wp10/`, `configs/wp10.json`, the new
  caches and the synthetic logs.

## 47.2 Splits, early stopping, refit (refines §6, §29, §30)
- **Splits:** the locked WP01 release (5 outer folds × 2 test tools, 4 inner rotations) is the only split for
  reported numbers. The §6.1 7/1/2 split is a debugging convenience inside one outer-training set, never a reported
  result. Leave-one-tool-out (§6.3) stays optional, at M9.
- **Early stopping and checkpoint selection:** done inside each fit on the WP09 monitor tool (the first remaining
  training tool in sha256 order) with the WP09 outage-suite criterion and patience 10. Inner validation tools stay
  untouched for out-of-fold scoring and selection. This is stricter than §29's "select the checkpoint using grouped
  inner validation" and is kept for that reason.
- **Refit:** all 8 outer-training tools, for the median of the inner best epochs per phase. Calibration comes from
  inner out-of-fold forecasts (WP09 rule). Selection between configurations uses inner out-of-fold metrics only
  (§6.2).
- **Preprocessing** (scalers, PCA, Stage 1/1A temporal training, SSL) is fitted inside each fit on its fit tools
  only (WP09 `CoordinateScale` rule). This removes the "fit preprocessing on development tools" ambiguity of §6.2:
  each fit, inner or refit, fits its own.

## 47.3 Stages mapped onto WP09 phases (overrides §29 stage names; keeps their content)

| §29 stage | WP10 phase | Trains | Notes |
|---|---|---|---|
| Stage 0 | — | — | WP09 baseline (RCA loop IT-000) is Stage 0 |
| Stage 1 (+1A) | `temporal` (new; ceiling 60) | PatchTST/MoE (T1/T2) or the Mantis adapter (T0), temporal head | per fit, fit tools only; SSL (1A) optional before it |
| Stage 2 | `fusion` (WP09 phase, ceiling 50) | adapters, fusion F0/F1/F2/F3, reliability, missing tokens, fallback query, status encoders, auxiliary heads | backbones frozen; AGE/CCL/distillation when enabled; robustness curriculum §47.6 |
| Stage 3A | `hmm` (WP09, ceiling 100, lr 1e-3) | HMM rates, observation model, initial distribution, RUL heads | representations frozen |
| Stage 3B | `expert` + `joint` (WP09, ceilings 50 + 30) | adapters, fusion, reliability, auxiliary heads jointly with the HMM | backbones frozen |
| Stage 4 | `finetune` (new, ceiling 20) | selective unfreezing and LoRA | only after the invariant amendment (§47.9), M8 only |

Each phase keeps WP09's optimizer (AdamW, warmup 5%, cosine over the ceiling, clip 1, 2 tools per update) unless an
experiment changes it. Tool trajectories, not observations, are shuffled (§29 Stage 3B).

## 47.4 State space and dimensions (overrides §4 K_S = 13, §20.1, §23.1 dimensions)
- K_O ∈ {1, 3} regimes, so K_S = 4·K_O + 1: 5 states for A0/A1/A1r-style configurations and 13 for A2-style ones.
  E27 compares them.
- Mixture components = 4·K_O.
- `h_RUL = [z^F; π; h_cond; r_status]` has dimension 64 + K_S + 16 + 16.
- The posterior-only head takes [π; h_cond; r_status] (K_S + 32).
- All dimensions are read from the configuration and asserted; none are hardcoded.

## 47.5 Encoders and tokens (overrides §13–§15 token budgets as defaults)
- **T0 (Mantis-8M, frozen):** the existing per-axis tokens (3 axes × 4 × 256) → 16 adapter tokens, plus the 60
  causal descriptors (as WP09). Verify Mantis's channel handling. If it encodes axes independently, add the explicit
  cross-channel attention of §10.5 on its tokens (T0x).
- **T1/T2 (PatchTST, PatchTST-MoE):** new, trained per fit on raw force windows. L, P and S come from the audited
  sampling frequency and recording lengths (§10.1). Long recordings are split into subwindows and pooled. The token
  layout follows §10.6 (12 + C + 1 tokens).
- **V (DINOv2-small, frozen):**
  - baseline: the existing 9 tokens;
  - VLT variant: CLS + 16×16 grid pooled to 4×4 = 17 tokens, re-extracted from the same pinned checkpoint;
  - either way, read normalization and the register-token count from the checkpoint configuration.
- **K (Qwen3-Embedding-0.6B, frozen):** pooled 1024 vector (baseline, 1 token) and 4 semantic-query tokens over
  masked last-layer token states (VLT variant), from the synthetic maintenance logs (§46).
- **Token-count correction** `B_count = −log N_valid,m` is on by default in F2, because token budgets differ by
  modality.

## 47.6 Robustness curriculum (refines §18; evaluation suites unchanged)
- Training views extend `wp05.replay.training_view`. They keep its permanent, block and packet outages and its
  5-epoch ramp, and add, configurably:
  - the §18.4 seven-subset categorical sampling intersected with natural availability, with the realized
    distribution logged;
  - token dropout (§18.2);
  - the §18.5 outage durations, expressed in cutting-time units where possible.
- The §29 Stage 2 epoch curriculum (1–5 natural, 6–15 partial, 16+ full) replaces the ramp for WP10 configurations.
- **Evaluation:** the existing suites are evaluation-defining and stay as they are (16 inner views, 88 refit views).
  The §33 matrix maps onto them:
  - physical policy, subsets F, I, T, FI, FT, IT = strict removal of those modalities;
  - FIT hidden = prediction-only (all-absent);
  - natural = complete availability under natural missingness.
  Additional §33/§34 scenarios (corruption severities, token deletion, outage-duration sweeps) are new evaluation
  views in a new module (`wp10/evaluation`), registered in DECISIONS.md, never in `wp09/score.py`.

## 47.7 Observation model and conditions (refines §16, §20.2, §21)
- **E22 (existing HMM):** the WP09 whitened 16-d PCA observation map (fitted on fit tools) with Gaussian emissions
  and causal-history conditioning.
- **E23+:** add the §21.1 neural evidence potentials on [z^F; h_cond] and the fresh-evidence tempering ω of §21.3.
  Both observation models stay selectable.
- **Operating conditions:** on Nonastreda all conditions are unknown. Use the existing explicit unknown-condition
  representation (flags + unknown-material embedding → 16-d context).
  - FiLM layers are identity-initialized and stay near identity there.
  - The MoE router input is [u_n; v_stats; h_cond] with h_cond = the unknown embedding.
  - Condition-dependent rates reduce to constants plus regime terms.
  Expect null condition effects on Nonastreda and say so. Condition mechanisms are evaluated on MATWI later, with
  A1c-style condition dropout against tool identification.

## 47.8 Metrics (extends §35; scoring code untouched)
- **Primary:** equal-tool MAE (natural view) against the elapsed-life control, as WP09.
- **Also reported:**
  - observation-weighted RMSE;
  - the macro mean of per-tool RMSE and sqrt(mean tool MSE), clearly distinguished (§35.1);
  - R² where defined;
  - CRPS, NLL, coverage and width at 90%, quantile calibration;
  - near-end MAE, first-passage MAE, generalization ratio;
  - outage-view metrics, worst subset and the composite objective J of the RCA loop.
- New metrics (CRPS, R², observation-weighted RMSE, corruption benchmark) live in `wp10/evaluation` and are
  cross-checked against `wp09.score` where definitions overlap.

## 47.9 Invariant amendment (resolves the fine-tuning conflict; the user applies it in rca.config.json)
Replace the frozen-encoder invariant with:
> "Pinned frozen encoders (Mantis-8M, DINOv2-small, Qwen3-Embedding-0.6B) are the default and the baseline. New
> temporal encoders (PatchTST, PatchTST-MoE) may be trained per fit on fit tools only. Selective last-block
> fine-tuning and LoRA (r = 4) are allowed only as Milestone 8 ablations, one encoder at a time, never in a
> configuration selected before M8."

Add: "The text modality of VLT-HMM configurations is the synthetic maintenance log of §46, labelled simulated in
every report."

## 47.10 Improvements over both the spec and WP09 (adopt by default; each is ablated)
1. **Segment-level text replay** (§46.4): force-derived text vanishes exactly with force. This replaces WP09's
   whole-report withdrawal and makes strict temporal removal exact.
2. **Negative-control text** (K-shuffled) and endpoint-indistinguishability checks as standing integrity tests.
3. **Causal early-life references for new tokens:** A1r's reference rule is applied to PatchTST tokens (relative
   tokens against the median of the first 4 operations). This tests whether between-tool offsets, the main WP09 risk,
   shrink.
4. **Tool-balanced losses** (§31.1) everywhere. WP09 already batches tools; make the macro-averaging explicit and
   logged.
5. **Prediction-only head trained on all-hidden views** (§23.3), so all-absent forecasts never pass through an
   untrained path. Compared against first passage.
6. **Parameter budget gate:** report trainable parameters per module (§31.2). A configuration whose trainable
   parameters exceed 2× A1's needs an explicit justification in its iteration.
7. **Proxy screening:** every E-experiment is screened on the calibrated RCA proxy first (inner folds, A1-style
   scope). Only winners of a block (E01–E07, E08–E14, E15–E20, E21–E28) go to the full nested protocol (§32.5).
