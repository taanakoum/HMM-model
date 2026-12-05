# Project 14 — Revised implementation contract v2

Version: 2026-11-18, architecture and generalization audit revision v2.

Read this entire standalone contract, including the operational mathematics in Sections 16–22, before implementation.

Deliverable: a reproducible, CPU-first research implementation of missing-modality-robust multimodal RUL with a factorial neural continuous-time HMM.

This document is the active implementation specification. Repository READMEs, historical plans and uploaded proposals are context and evidence, not automatically current instructions. Follow actual higher-priority instructions and applicable AGENTS.md files. Record conflicts; do not silently combine incompatible protocols.

## 0. Mission, boundaries and required behaviour

Implement the entire pipeline for Nonastreda and MATWI using three force channels, tool-inspection images and causal synthetic text. The central experiment concerns RUL robustness to unavailable, stale and corrupted modalities on unseen physical tools. The temporal core is a coupled degradation/operating-regime HMM after fusion, with a neural RUL mixture and a separate first-passage forecast.

Do the work, run experiments and deliver evidence. Do not stop at a plan or leave an orchestration shell full of unimplemented methods. Never invent successful runs, cached artifacts, model weights, data access, generalization improvements or reviewer approval. Do not promise that overfitting can be eliminated; implement controls and report failure honestly.

Scope exclusions: extra datasets, chip/workpiece images, thermal inputs, LLM-generated maintenance actions, fault classifiers without labels, causal root-cause claims, automatic deployment, large encoder screens, and exhaustive architecture/hyperparameter grids. Preserve the existing projects and their results. New code should live in an isolated checkout/worktree or an explicitly namespaced extension selected after audit. Never reset, delete or overwrite unrelated user work.

Mandatory workflow for every numbered work package:

1. Read the current contract, task ledger, applicable repository instructions, data/feature manifests and relevant prior reviews.
2. State the package's concrete hypothesis, affected modules, inputs/outputs, CPU command and acceptance criteria before editing.
3. Implement the smallest complete change; run the relevant independent tests and a bounded experiment.
4. Spawn a NEW independent reviewer agent. The reviewer must not have authored this package. Give it the contract, diff/commit, artifact identities, exact commands and evidence locations. It must inspect implementation and tests itself; a summary-only review is insufficient. Before test unlock it must not inspect outer-test scores. After irrevocable protocol freeze and result unlock, the final reviewer must inspect score computation and reports, without triggering retuning under the same evaluation claim.
5. Fix findings. Material fixes require a new independent review. A fresh reviewer is required for each package, not one reviewer reused indefinitely.
6. Update the decision ledger, experiment registry, requirement-to-test matrix, runtime ledger and next-step state. Preserve negative results. Advance autonomously when criteria pass.

Record reviews as `reviews/WPxx-review-<id>.md` with findings, severity, commands actually run, artifact/config hashes, unresolved issues and pass/fail recommendation. Reviews are quality checks, not a reason to repeatedly request user approval for authorized reversible work.

If agent tools are unavailable, explicitly record `INDEPENDENT_REVIEW_UNAVAILABLE`, perform independent numerical checks, and do not claim the package or GPU gate received independent approval.

Avoid drift: do not replace the HMM with a different temporal architecture, add data sources, change the endpoint, shrink the independent test unit, increase the search budget, or silently change missingness semantics to improve a score.

Record proposed deviations in `DECISIONS.md`; implement only changes consistent with this contract or explicit subsequent user instructions. Fix clear mathematical/implementation defects rather than reproducing them literally; document the correction and have it independently reviewed.

## 1. First audit: reuse before rebuilding

Read-only starting points:

- https://github.com/taanakoum/Multimodal-AI-for-Predictive-Maintenance — `pdmfm`, default branch currently observed as `master`; verify current remote state.
- https://github.com/taanakoum/RUL-Model — `rulfuse`, branch currently observed as `main`; verify.
- https://github.com/taanakoum/OmniFuser — baseline/reproduction, branch currently observed as `main`; verify.

Inspect these documents at pinned commits, then the source implementing their claims:

- `pdmfm`: `docs/PLAN.md`, `docs/AUDIT.md`, `docs/DATASET_AUDIT.md`, `docs/TESTING.md`, `docs/RUCHE_AUDIT.md`, readers, lifecycle conversion, features, provenance and split code.
- `rulfuse`: README, `PROJECT_PLAN.md`, `docs/EDA_RUL.md`, timeline/deduplication, causal references, feature extraction, calibration and baseline/evaluation code.
- `OmniFuser`: README, `FIXES_AND_VALIDATION.md`, EDA, data readers, cached feature contracts and baseline source.

Repository evidence to verify, not blindly assume: Nonastreda copied force recordings, real lifecycle events lost by naive deduplication, estimated interior cutting gaps, Fz drift, same-pass photo leakage, image acquisition shortcuts, run-number shortcuts, mixed-batch photo indexing leaks, MATWI asynchronous/missing streams and uncertain physical terminal events. Historical audits/test counts are not current verification.

Create `REUSE_MANIFEST.json` listing each module/artifact with:

- Origin URL.
- Commit.
- Local path.
- Checksum.
- License.
- Purpose.
- Schema.
- Preprocessing version.
- Encoder checkpoint/revision.
- Feature dimension.
- Training-unit provenance.
- Decision: `reuse / adapt / reject`.
- Reasons.

Discover existing datasets, Hugging Face/Torch caches, feature stores and weight artifacts in declared workspace/project/cache roots. Do not assume that large files are in Git: the repositories exclude many datasets, checkpoints and outputs, and some historical artifacts were stored on Ruche.

Do not scan unrelated private folders or read secrets. Do not fetch the same large artifact twice. Record missing resources precisely and continue independent synthetic/CPU work.

Reuse hierarchy:

1. Verified immutable pretrained weights and label-independent frozen features with matching acquisition/preprocessing identities.
2. Audited readers, timeline helpers, generic stores, tests and CPU runners, adapted behind current interfaces.
3. Existing supervised/fine-tuned weights only when their training-unit provenance excludes the relevant outer AND inner validation/test units.
4. Reject unknown or incompatible provenance; never treat a feature file's existence as evidence of valid held-out reuse.

Global caching of immutable externally pretrained embeddings is permitted. Data-fitted PCA, normalization, SSL, supervised adapters, wear readouts and fusion are fold-local.

A feature cache generated from a model trained on a validation/test tool is invalid for inductive evaluation even if that pretraining used no labels. Historical predictions under other targets must not be relabelled as current results.

Specific historical incompatibilities:

- RUL-Model documents confirmed-first-dulled targets and an H=1500 s cap; the current primary target below is first-observed-dulled and uncapped.
- `pdmfm` documents a MATWI remaining-recorded-operation proxy.
- Older documents call Mantis an image encoder; this project uses the time-series Mantis-8M, not a similarly named visual model.

## 2. Scientific questions and fixed target definitions

Q1: Does missing-aware fusion improve RUL error/calibration over a validated single source and simple masked fusion when modalities disappear?

Q2: Does an HMM improve over a usage prior and a small GRU with the same observations?

Q3: Does the operating factor help beyond observed settings and a degradation-only chain?

Q4: Do native multivariate force embeddings help over independent encodings plus a small channel mixer?

### 2.1 Nonastreda

For tool u, operational endpoint F_u is cumulative cutting time at the end of the first recorded pass labelled `dulled`.

RUL at a strictly earlier landmark tau_ut is:

    r_ut = F_u - tau_ut

This is time to observed dulling, not exact mechanical-failure onset.

Preserve every genuine logical cutting pass, including passes with unusable/copied force. Do not turn 512 logical events into a shorter lifetime by retaining only distinct signals.

Use the audited gap-aware cutting clock when its required chronology and causal duration-estimation evidence are available. Estimate an interior unrecorded pass duration only from information preceding its gap.

Store duration uncertainty/provenance and also produce a recorded-only sensitivity. If physical exposure cannot be established, explicitly report recorded-operation seconds. Do not invent wall-clock operating time or leading unobserved age.

For copied force, verify the existing availability rule. Conservatively attach a reused recording only at the latest logical member of its copied group when original acquisition timing is unresolved; earlier members keep their duration/photos but have missing force.

Do not treat this as independent measured force at multiple times.

Audit cross-tool duplicate hashes; if duplicate content crosses units, group connected units or quarantine shared content without destroying lifecycle clocks. The rule and affected records must appear in the audit.

Confirmed-dulled endpoints may be a separately versioned sensitivity. Future confirmation labels can define retrospective targets but must not enter inputs, online alarms, availability or target-derived text.

Never select an endpoint definition by held-out performance.

### 2.2 MATWI

Use only Fx,Fy,Fz and tool/cutting-edge images. Preserve real image-only/sensor-only records, timestamps, wear type and physical set/insert identities.

Do not infer insert identity from alternating photo filenames alone.

Audit whether physical retirement/failure events are actually verified in the available data. If not, use the already audited recorded-life proxy:

    F_u = total duration of eligible chronological recorded cutting
    r_ut = F_u - tau_ut

Label it `remaining_recorded_operation`, not measured physical-failure RUL.

Durations are measured per recording, not a constant number of seconds per image ID. Do not impose one universal wear threshold or treat adhesive/combined annotations as pure flank wear.

Train/evaluate datasets separately first. Pool only as a later declared experiment with endpoint compatibility/domain assumptions recorded. Do not pool raw seconds from incompatible target meanings into one headline score.

### 2.3 Prediction protocol

Start with pass/recording-end predictions before the new inspection is available.

Add 10-second force landmarks only after pass-level correctness is verified.

Force inputs contain no samples after a landmark. An image/report enters only at its real availability event.

Keep capture time, availability time, wall clock and cumulative cutting exposure distinct; equal cutting timestamps can contain several chronologically ordered non-cutting events. No image pause adds cutting time.

Use positive pre-endpoint RUL for forecast losses:

    tau < F_u

At endpoint declaration output zero and close the lifecycle; do not fit a positive lognormal to zero.

Exclude all post-endpoint evidence.

Retain uncapped targets; H=1500 or other horizons are clearly labelled evaluation strata/sensitivity, not artificial exact failure labels.

## 3. Canonical schema and notation

Definitions:

- u: physical tool.
- t: event index.
- B: tools per minibatch.
- N: right-padded event count.
- C=3: force axes.
- d=64: adapter/fusion width.
- d_z=16: working emission-feature width.
- G=4: pooled temporal bins.
- K_D=5: total degradation states including terminal F.
- K_O=3: operating regimes.
- K=4: transient degradation stages.
- S=K*K_O=12: transient joint states.
- Q has S+1=13 states.

Fixed time unit:

    s_tau = 100 cutting seconds
    Delta t = Delta tau / s_tau
    y = r / s_tau

Q contains rates per normalized unit. All public predictions/metrics are seconds.

All literal [12], [13,13] and [4,3] shapes below illustrate the main K_D=5, K_O=3 configuration.

Production code MUST derive K=K_D-1, S=K*K_O, terminal index S, generator sizes, state embeddings, head enumeration and every reshape from the resolved configuration.

A0/A1 have K_O=1, S=4, Q [B,N,5,5] and transient grid [4,1].

Never hardcode 12/13 in production. Integration tests must exercise both registered operating-state counts.

Create typed immutable input/target records. Physical tool IDs, source IDs and file paths are grouping/state-routing metadata, never learned health inputs.

Include:

- `target_kind`.
- Endpoint rule/version.
- Clock version.
- Acquisition/copy provenance.
- Preprocessing hash.
- Source dependency IDs.
- Availability times.

Never pass target endpoints or future metadata into `forward`/`step`.

Required batched tensors:

| Name | Shape | Contract |
|---|---|---|
| valid | [B,N] bool | Real event; right-padded |
| available | [B,N,3] bool | Model-facing modality availability |
| fresh | [B,N,3] bool | Newly arriving usable evidence |
| content_mask_m | [B,N,J_m] bool | Actual content tokens, independent of padding |
| age_s | [B,N,3] float | Observed age; separate flag for unknown |
| quality, quality_known | [B,N,3,q] | Observed defects/validity; unknown values explicitly marked |
| dt_s | [B,N] float64 | Elapsed cutting exposure, nonnegative |
| c_interval | [B,N,d_c] | Settings applying before this event |
| c_event | [B,N,d_c] | Available current settings |
| rul_s, rul_valid | [B,N] | Targets stored separately |
| endpoint_gap_s | [B] | Gap from final prefix event to endpoint; training target only |
| endpoint_kind | [B] enum | Exact/bin/interval/censoring; no silent conversion |
| endpoint_lower_gap_s, endpoint_upper_gap_s | [B] each | Bounds from the final allowed prefix for a bin/interval; required when applicable |
| censor_gap_s | [B] | Final-prefix-to-censoring exposure; required only for censored cases |
| h | [B,N,64] | Fusion output |
| z | [B,N,16] | Frozen HMM observation map output |
| Q | [B,N,13,13] | Full row-source generator |
| Tmat | [B,N,12,12] | Transient block of Q, not sequence length |
| log_b | [B,N,12] | Conditional observation log density; zero if no fresh evidence |
| log_gamma | [B,N,12] | Normalized filtered log posterior |
| gamma_D, gamma_O | [B,N,4], [B,N,3] | Transient marginals |
| rul_mu_log, rul_sigma_log | [B,N,12] each | Positive-RUL lognormal components |

Reject malformed lengths, units, duplicate event IDs, ambiguous tool identity and mixed target meanings.

Do not silently reshape semantic axes or infer a target kind from numeric range.

Toy fixtures may use smaller dimensions via an explicit toy configuration and distinct cache identity.

Raw acquisition tensors are separate from event padding:

    force windows:                 [n_F,L,3]
    per-sample validity:           [n_F,L,3]
    observed RGB images:           [n_I,3,H,W]
    report token IDs/masks:        [n_T,L_text]

n_F/n_I/n_T count only actual observed objects, with explicit event-index maps back to [B,N].

Preserve a separate window-to-recording/pass map for aggregation.

No image/report is replicated into every force row just to fill this rectangular layout.

Record `fit_scope`, `support_scope`, and `query_scope` in every artifact.

The intentionally target-exposed diagnostic in Section 19 is isolated from the main held-out evaluation.

## 4. Preprocessing and encoders

### 4.1 Force

Use calibrated Fx,Fy,Fz in physical units.

Verify sample rates from publisher metadata AND actual timestamps where available. Nonastreda publisher documentation reports 1 kHz.

Treat 1 kHz/8192 samples as the initial Nonastreda candidate, not an automatic MATWI transformation.

Before reducing a higher native rate, inspect training-only native spectra and retained/discarded power, and anti-alias before rational resampling.

Keep an explicit 8.192-second observation duration where physically available; L follows the resolved rate.

A smaller explicit smoke configuration is allowed; encoder comparisons use the same physical time interval.

Do not claim to recover frequencies absent from native acquisition.

Cutting trimming/references are prefix-causal.

Do not apply a 1–5 kHz band to 1 kHz data. Do not automatically remove DC, drift or amplitude that might contain wear signal.

Compute the fixed physical feature bank BEFORE encoder-owned scaling, as defined mathematically in Section 17:

- Eight absolute descriptors per axis.
- Eight prefix-relative descriptors per axis.
- Twelve cross-axis/spectral descriptors.
- Separate known/reference-mode flags.

Validate zero/constant signals with explicit guards. This replaces the previous eight-input descriptor-only plan.

Track calibration, clipping, flatline, missing-sample/channel ratios separately from health descriptors.

Use only the available prefix to build a reference; never use a full test-tool median or its eventual lifetime.

Before enough reference observations exist, use a declared training-derived/default reference.

An unsupervised prefix reference is allowed but must be reported as test-time warm-up, not pristine cold-start information.

Prefer verified existing Mantis and DINO caches for initial CPU baselines.

After that, evaluate Chronos-2 as the primary native multivariate candidate, versus Mantis-8M + a channel mixer.

PatchTST continued masked pretraining is optional and limited to current fold training units, including inner-fold exclusions.

Chronos-2 contract:

    input: [n_windows,3,L]
    public embed output per window: [3,P+2,768]

P is the number of context patches; the remaining tokens are special regression/output-query tokens.

Inspect pinned code/config and assert these properties.

Select context tokens with correct padding/token-type masks; do not blindly average all +2 special tokens.

Keep model-owned scaling, optional nonlinear transform and temporal encoding. Obtain local scale information and descriptors separately.

Never group different windows/tools into one cross-variate attention group.

Pool valid context tokens into G=4 chronological bins per axis BEFORE caching:

    [n_windows,3,4,d_F]

Retain descriptor tokens separately.

Mantis alternative:

    flatten axes and NONOVERLAPPING 512-point chunks
    [n_chunks,1,512] -> [n_chunks,256]
    pool the same observed interval -> [3,4,256]

At 1 kHz an 8192-point window contains sixteen 0.512-second chunks per axis; average four chunk embeddings per pooled bin.

Do not silently resize the whole 8.192-second interval to 512 samples.

Architecture source and short-segment handling are specified in Section 16.

Aggregate windows to completed recordings/pass landmarks without future samples. Record pooling semantics and masks.

Mantis-8M normalizes waveform branches but also encodes raw patch means/std; do not call it amplitude-invariant without measuring.

PatchTST settings are checkpoint-specific; inspect its scaling, patch lengths, head, BatchNorm, context and stochastic masking.

Do not use forecast/reconstruction outputs as embeddings or invent a pretrained CLS token.

Keep frozen BatchNorm in eval; disable pretraining masking for deterministic extraction.

Check state-dict compatibility rather than ignoring arbitrary missing weights.

Native multivariate channel-dropout must happen BEFORE encoding: remaining-axis embeddings otherwise leak the removed axis.

For three axes, cache all seven nonempty axis subsets if needed, or re-encode changed inputs.

Full-modality dropout may drop all force tokens directly.

Preserve axis names when channels are omitted/permuted.

### 4.2 Images

Use tool/cutting-edge photos only.

Apply pinned DINOv2 preprocessing to a deterministic label-independent tool ROI, preserving aspect ratio during resize and documenting any crop.

Do not assume downstream masking removes the upstream influence of letterbox pixels: DINO patch masking replaces tokens and is not a generic padding-attention mask.

See Section 16 for the exact image transform and boundary tests.

No filename, annotation overlay, current/future photo or target-derived crop.

Initially use a verified cached DINOv2-B/14 feature artifact if compatible, otherwise S/14.

    B width: 768
    S width: 384

Resolve one backend/dimension before training and hash it; never assume they are interchangeable.

Use final LayerNorm CLS + a 2x4 pooled patch grid, not automatic L2 normalization:

    [n_images,9,d_I]

Do not include register tokens as spatial patches.

Keep image IDs and capture/availability times.

Do not send missing images through the visual encoder.

### 4.3 Synthetic text

Use Qwen3-Embedding-0.6B, frozen initially; inspect pinned config.

Default last-valid-token pooling + L2 normalization:

    [n_reports,1,1024]

Use a fixed short instruction/report schema; never average arbitrary padded tokens.

No text Transformer/CNN is needed over one pooled token.

Start with deterministic templates describing available observations and legitimate operating metadata.

Never use RUL, lifetime percentage, future failure, full-life smoothed wear, unseen images, or current hidden class/wear labels to create predictive reports.

If prior measured inspection values are deliberately included, disclose and benchmark the same values directly.

Preserve source IDs and generation time.

Two mandatory protocols:

1. Feed outage: a separately delivered report may exist even if raw data are unavailable.
2. Physical source outage: no new report can use that source.

Rebuild report fields when channel/source dropout changes availability.

Static context is a prior/covariate, not a repeated fresh diagnostic observation.

Text/source observations are correlated views: one joint evidence packet, not independent multiplied likelihoods.

### 4.4 Adapter contract

Fit coordinate scaling on training units only, with a variance floor.

Encoder LayerNorm/L2 normalization does not imply dataset whitening or a Gaussian distribution.

Project tokens to d=64.

Add modality type, force-axis, pooled-time or image-grid embeddings where meaningful; do not add arbitrary global modality order or duplicate internal word positions.

Use pre-LN residual FFNs and at most one shallow attention block initially.

Retain raw-scale descriptors through a dedicated MLP.

Use tool-balanced weights for fitted feature means/scales and pooled training statistics so the longest tool does not dominate.

Validate any weighted PCA implementation independently.

Never adapt these statistics from the full held-out trajectory.

Native multivariate backbones do not automatically need another channel Transformer.

The independent Mantis/PatchTST control receives a small channel mixer.

No CNN across unordered embedding coordinates.

Optional two-expert residual FFN only after evidence of underfitting; no all-modality MoE screen by default.

Produce adapter tokens when present:

    U_F: [B,N,16,64]
         12 temporal + 3 axis-feature + 1 cross-feature token

    U_I: [B,N,9,64]

    U_T: [B,N,1,64]

Use exact masks. Feature widths before projection come from the manifest.

Audit amplitude/offset sensitivity, output norms/covariance, grouped linear wear/RUL probes, nuisance identity and text paraphrase sensitivity.

Use probes to choose adaptation, not visual preference.

## 5. Fusion specification

Implement two candidates only at first:

- F0: masked gated pooling.
- F1: F0 plus a small reliability-aware bottleneck residual.

Shared/private projections are a later registered ablation, not an unreviewed mandatory expansion.

Absent modalities contribute NO content keys/values; internal padding is masked and cannot affect output.

Each modality has a status token:

    e_modality + e_status + g_age(age) + g_quality(q)

Status states are fresh/historical/missing with explicit unknown fields.

Synthetic dropout uses the same missing state as genuine absence, not a training-only hint.

Maintain observable history chi^- using latest legally available source summaries/ages/IDs, not a second GRU.

Historical photos/reports may condition interpretation of NEW observations but are not repeatedly assimilated as independent likelihoods.

In a first simple reference, fuse only fresh tokens.

The full candidate may use historical context to condition queries/emission parameters.

Packet construction and ledger ordering must be identical in batch and streaming modes.

Exact chronology:

1. Advance time and age metadata.
2. Snapshot chi^- BEFORE inserting the current packet.
3. Compute its representation/emission against that snapshot.
4. Filter once.
5. Only then update observable history to chi^+.

Current packet fields can be explicit current-observation covariates but may never be mislabeled as prior context.

Assimilate a source packet once.

Conditional emissions assume remaining observations are adequately explained by state and supplied context; freshness alone does not eliminate autocorrelation.

Start with non-overlapping force windows/one summary per completed pass and test sensitivity to observation density.

Define an active evidence branch as:

    fresh & usable

This is distinct from historical availability.

The default fusion attends only active fresh content; historical summaries condition queries through chi^- and never become repeated evidence keys.

Resample each active modality to k=2 tokens using small learned attention-pooling queries:

    V_m = CrossAttention(Q_m,U_m,U_m)
    V_m shape = [2,64]
    z_m = mean(V_m)

This equalizes token budgets.

Reliability:

    r_m = sigmoid(g(z_m,q_m,age_m,status_m))

Inactive evidence branches receive hard masks; a branch with historical availability but no fresh packet is inactive for this emission.

Relative weights:

    w_m = softmax_present(g_m)

Treat r_m as learned reliability, not calibrated truth.

F0:

    h0 = sum_present w_m*z_m

F1:

- Four learned bottleneck queries.
- Queries conditioned on status/history.
- Attend available V_m.
- Add log(r_m+epsilon) to attention scores.
- One pre-LN attention/FFN block.
- Four query outputs [4,64].
- Arithmetic mean over those outputs gives h_int [64].

    h = LN(h0 + alpha*h_int)

Initialize alpha small and disable cross-modal interaction for fewer than two real available evidence modalities.

No fresh content means no observation update, even if historical context/status exists.

Do not softmax all-masked values.

Optional F2: separate shared/private projections and a private residual.

Never force force/image/text embeddings to be identical, multiply their derived predictions as independent evidence, or count synthetic reports as an independent sensor.

Pool/project h into fixed observation z [16].

Initially train fusion with a direct RUL/auxiliary-head objective, then freeze fusion, history summarizer and the observation map.

A train-only PCA/basis is permitted here if explicitly versioned and dimension/rank checked; it is not a global transform.

Fit inside EACH inner/outer training split.

Do not silently import historical PCA prohibitions as user requirements.

Synthetic tests can use a fixed known low-dimensional map.

Learned missing tokens describe information availability; they do not recover missing content.

If all present inputs are poor, softmax weights still sum to one: absolute quality must also influence emission uncertainty/evidence-status reporting, not merely relative weighting.

## 6. Factorial continuous-time HMM

States:

    D in {0,1,2,3,F}
    O in {0,1,2}

For the main configuration:

    s = 3*d + o, for d < 4

Merge the three terminal combinations into F=12; the transient grid remains [4,3].

This is equivalent to treating the 15-state terminal block as observationally irrelevant after retirement, not a change in requested degradation stages.

For known settings c:

    lambda_do = softplus(g_D(e_d,e_o,c)) + epsilon
    rho_oo'   = softplus(g_O(e_o,e_o',c)) + epsilon

Allow only:

    (d,o) -> (d+1,o)
    (3,o) -> F
    (d,o) -> (d,o'), for o' != o

Set:

    Q_ii = -sum_{j != i} Q_ij
    Q_F,: = 0

All rows sum to zero.

There are no backward degradation edges.

Matrix exponentiation permits several sequential jumps during a finite interval.

With no varying c, this is a neural-parameterized homogeneous model; do not falsely label it nonhomogeneous merely because it contains MLPs.

Use the known interval condition schedule when it changes.

    P = exp(Q*dt)
    P_T = exp(Tmat*dt)

Q never takes modality missingness or blur as physical rate inputs.

Future forecasts require an explicit future-condition assumption.

Initial transient pi is a common finite prior, optionally with O conditioned on available initial settings.

Do not force an already-used tool to start healthy, condition pi on its eventual lifetime, or learn a test-tool-specific label prior.

The first event advances from the known lifecycle start by its actual exposure.

A new tool resets state.

Emission for fresh evidence:

    z_t | s,chi^-,a,q,c
        ~ Normal(mu_phi(...), diag(sigma_phi(...)^2))

Use bounded positive scales, a floor, mild variance regularization and no arbitrary high-dimensional Gaussian over changing embeddings.

State embedding widths are 16; one hidden layer around 64 initially.

    log b_s =
        -0.5 * sum_j[
            log(2*pi)
            + log(sigma_sj^2)
            + (z_j-mu_sj)^2 / sigma_sj^2
        ]

No fresh evidence:

    log_b = 0 for every state

Missing padded values are never evaluated through a density network then multiplied by zero.

Filtered row posterior, conditional on ongoing service:

    pbar_t = gamma_(t-1) @ exp(Tmat_t * dt_t)
    v_t = pbar_t * exp(log_b_t)
    c_t = sum(v_t)
    gamma_t = v_t / c_t

Retain log(c_t).

Implement in log space using stable logsumexp and structural zeros.

Valid no-evidence events still advance the clock and condition on continued service.

Padded events retain gamma and contribute exactly zero likelihood; they do not supply survival evidence.

This conditioning refers to the declared operational endpoint, not undetected physical dulling.

Initialization and dt=0 can make states unreachable.

Implement a safe all-negative-infinity logsumexp with zero gradients for unreachable destinations.

Never manufacture backward paths by globally clamping structural-zero transitions.

Use float64 for the small core.

Split very large/stiff intervals into stable substeps; distinguish true impossible events from floating-point underflow.

No blanket nan_to_num or probability clamping to conceal a broken model.

Backward smoothing:

    beta_(t-1)(i) =
        sum_j P_t(i,j)*b_t(j)*beta_t(j) / c_t

Correctly terminate at each sequence length, and include endpoint factors when requested.

Smoothed:

    zeta_t proportional to gamma_t*beta_t

is retrospective only.

Train/infer online RUL heads from filtered gamma, never smoothed/future-endpoint-conditioned states.

Optional transition-posterior diagnostics use independent state enumeration on tiny fixtures.

### 6.1 Endpoint supervision

Observation likelihood alone is insufficient.

    q = -Tmat @ 1

For last filtered event at tau_n, exact operational endpoint gap:

    delta = (F_u-tau_n) / s_tau

With constant tail conditions:

    g_u = gamma_n @ exp(Tmat*delta) @ q
    log L_u = sum_t log c_ut + log g_u

Account for continuous density units when reporting NLL in seconds.

A declared endpoint-resolution bin/interval uses integrated probability, not an arbitrary clipped density.

If observations occur inside an endpoint interval, use event-aware forward constraints across those observations.

The simple S(L)-S(U) formula is valid only from a prefix before that interval with no intervening evidence to assimilate.

Handle censoring explicitly if discovered; do not convert an incomplete trajectory into a terminal event.

First-observed inspection endpoints are policy-dependent.

Use the declared inspection-policy assumptions and a separate physical-onset sensitivity if requested.

Do not claim exact physical wear transition rates from scheduled observed endpoints.

Zero-cutting-time inspection events are distinct ordered events; terminal declaration closes the lifecycle and is not fresh forecasting evidence supplied earlier.

## 7. Two RUL heads

Use joint gamma [4,3], not a product of independently marginalized D and O probabilities.

Four degradation heads share a trunk, with regime embeddings/covariates and a readout of legally available evidence:

    p_E(y|history) =
        sum_(d,o) gamma_do *
        LogNormal(y; muR_do, sigmaR_do^2)

    mean_E_seconds =
        s_tau * sum_(d,o) gamma_do *
        exp(muR_do + sigmaR_do^2/2)

Exact default readout concatenates:

| Component | Width |
|---|---:|
| last_fused_h | 64 |
| Updated observable chi^+ | 32 |
| c_event | 16 |
| log1p(total observed cutting exposure/s_tau) | 1 |
| log1p(observation ages/s_tau) | 3 |
| Observed-ever flags | 3 |
| Last-known modality-quality summaries | 3 |
| Has-any-history | 1 |
| e_o | 16 |
| Total | 139 |

Missing ages are zero with observed-ever flags.

Each quality summary is a fixed [0,1] score when known and -1 when unknown, never a guessed quality measurement.

Do not standardize this unknown sentinel with observed scores.

Update last_fused_h only after genuine new evidence is assimilated; otherwise retain it.

Before ANY evidence exists, use one learned 64-dimensional `[NO_HISTORY_READOUT]` ONLY in the last_fused_h slot.

Assemble the other 75 readout coordinates normally, including conditions, clock and e_o.

This vector is never an emission observation.

Observable history and last-known quality remain unchanged except for legitimate aging/availability updates.

Do not use transient event-freshness flags to make an otherwise identical empty query change the primary forecast.

A shared:

    139 -> 64 GELU/dropout trunk

plus K heads:

    64 -> 2

yields [K,K_O,2] component parameters.

In eval mode, inserting an empty dt=0 query with unchanged conditions must preserve BOTH prognostic distributions, posterior and likelihood.

Current content masks/freshness still control fusion/emissions separately.

Positive lognormal sigma has a documented floor/ceiling.

Mixture second moment:

    sum_s gamma_s * (
        variance_component_s + mean_component_s^2
    )

Subtract mixture_mean^2 for variance.

Quantiles come from the mixture CDF, not averaged component quantiles.

The declared terminal state is an exact zero outside the positive pre-endpoint mixture.

In a no-new-evidence interval, the readout is explicitly trained from state/history/clock; a missing token is not a measured feature.

For specified constant future conditions, let T* be the transient generator:

    Survival_seconds(h) =
        gamma @ exp(T* * (h/s_tau)) @ 1

    FailureBy(h) = 1 - Survival_seconds(h)

    mean_FP_seconds =
        s_tau * gamma @ solve(-T*,1)

    density_scaled(y) =
        gamma @ exp(T* * y) @ (-T* @ 1)

Propagate the full joint state, including operating transitions.

For future settings schedules, use time-ordered transition products/integration.

Require eventual absorption or report unresolved tail mass and a restricted mean.

Never call a truncated survival sum a complete mean.

Do not feed actual future held-out operating observations to a forecast unless declared known plans available at forecast time.

Primary output: expert predictive mixture.

Secondary output: first passage.

Evaluate each independently.

A combined forecast is optional after out-of-fold evidence and independent review; combine distributions coherently, not means plus an invented Gaussian interval.

Gate features should have stable semantics across folds; do not concatenate arbitrarily permuted latent state axes from independent fits.

## 8. Losses and optimizer

Per-landmark lognormal mixture NLL:

    -logsumexp(log_gamma + component_log_prob(y))

For invalid/zero targets, do not evaluate log(0): select valid positives first or use safe placeholder targets before masking.

Point loss is Huber on scaled mean y.

Average prediction losses within tools and then across tools; balance datasets only in explicitly pooled runs.

Keep exact unweighted log L available as a diagnostic.

Default training may normalize observation log-scales by valid event count and weight endpoint NLL separately; clearly label this weighted likelihood objective:

    L =
        w_obs*L_obs
        + w_end*L_end
        + w_rul*L_mixNLL
        + w_point*L_Huber
        + w_uni*L_unimodal
        + w_reg*R

Endpoint is counted once per trajectory/view.

If adding prefix first-passage losses, declare them a tool-normalized composite objective over correlated labels, not independent endpoint observations.

Only add optional reliability-ranking, expert-ordering, MoE balance or gradient-conflict methods after a documented diagnostic and one-at-a-time ablation.

Do not force:

- Uniform state occupancy.
- Equal modality weights.
- Equal subset uncertainty.
- Monotonic final predictions.
- Exact agreement between HMM and neural RUL.

Genuine new evidence may revise an estimate upward.

Attention weights are not causal explanations.

Initial optimizer:

- AdamW.
- Adapters/fusion/heads lr=3e-4.
- HMM rates/emissions lr=1e-4.
- Optional encoder adaptation lr around 1e-5.
- Weight decay 1e-2 for new dense weights.
- Exclude norm/bias/rate parameters.

Rate penalties and rate weight decay are disabled initially; any explicit rate regularizer is a later registered ablation.

Warm up 5% then cosine decay.

A plateau scheduler is a separate configured alternative, not an extra simultaneous scheduler.

Clip gradient norm at 1; unscale first if FP16 is used.

Frozen backbones stay eval after parent model.train().

Encoder/adapters may use supported reduced precision; HMM core remains float64 initially.

Nonfinite losses/gradients fail loudly with a redacted reproducible batch identity, not continued corrupt training.

Warm up RUL experts with HMM/posteriors detached, then allow HMM/head joint gradients.

Keep fusion/observation map fixed for the initial generative HMM.

Encoder/fusion changes require explicit alternate conditional objectives or cache regeneration and HMM refitting; do not optimize moving feature likelihood and call it raw-data ML.

Early stopping:

    J =
        0.5*MAE_full
        + 0.5*mean_requested_suite(MAE_subset)

The suite includes realized-empty cases and uses the exact equal requested-subset/source-policy weighting below.

Compute from per-tool errors on fixed validation outage suites, with declared equal dataset weighting if pooled.

Default patience=10 evaluations; epochs are ceilings, not evidence.

Record NLL, near-endpoint MAE, interval width/coverage and worst-pattern error separately.

Do not optimize nominal coverage alone by widening intervals.

Inspect gradient/loss magnitudes before adjusting weights; no automated task-weight machinery by default.

## 9. Cross-validation and anti-overfitting protocol

1. Independent unit is the complete physical tool, or a larger connected identity group when tools share inseparable specimens/duplicate content. All its channels, photos, reports, records, labels and derived features stay together. No window/pass/random-row split.

2. Default outer evaluation: five tool-group folds. Nonastreda normally has two tools per outer fold; MATWI approximately three/four. Adapt only if the audited independent groups differ, recording why. Fix split manifests and seeds before selection. Use group sizes/known acquisition metadata, never held-out performance to form folds.

3. Inside each outer training partition use grouped inner CV, preferably four rotations over the remaining tool groups. Every learned transform, encoder adaptation, fusion choice, stopping epoch, hyperparameter, subset gate and calibration decision uses only inner-training/validation. Apply the same predeclared selection algorithm in each outer fold.

4. No shared pretrained/adapted backbone may contain that inner validation unit, even if its outer fold matches. Training-unit set hashes, not fold numbers, enforce this. Audit reused checkpoints just as strictly.

5. Freeze the candidate set, search budget, metric code, masks, label versions and selection algorithm globally before opening outer test metrics. Do not redesign between inspected outer folds. Outer scores are written by an explicit locked evaluation command, not ordinary tuning logs.

6. Keep a historical exposure ledger. Earlier public results/design exploration may already have exposed all Nonastreda tools. Describe new grouped scores as re-evaluation on historically studied tools, not pristine prospective confirmation. Future unseen tools/datasets are needed for a new confirmatory transfer claim. Nested CV does not erase historical test-informed design.

7. Final shortlist uses three seeds, paired across folds. One seed is allowed for CPU development/screening, not a statistically independent tool replicate. Bootstrap tools, not windows; average seeds within a resampled tool. Report individual tool errors and paired differences.

8. Calibration uses outer-training-only out-of-tool predictions of the WHOLE pipeline, with a declared cross-fitted/refit method and empirical limits. For EACH calibration prediction, that tool's labels must be excluded from parameter fitting, early stopping AND model/hyperparameter selection that generated that prediction. Implement nested cross-fitting where feasible. A cheaper method that overlaps calibration labels with selection is explicitly approximate empirical calibration; document the overlap and do not call it fully out-of-tool calibration. Do not call pooled-window residual quantiles guaranteed grouped split-conformal. Few independent calibration tools can make nominal 90% finite-sample intervals vacuous. Report empirical coverage/width uncertainty and sparse-subset limitations. Hyperparameter choices borrowed across calibration folds must also obey this exclusion or be counted as approximate.

9. After all scientific evaluation, an optional production refit may use all available units; it has no fresh held-out performance claim.

Candidate budget initially:

- Usage/constant/photo/force/simple-fusion/GRU controls.
- Degradation-only HMM.
- Factorial HMM.

At most two encoder backends and F0/F1 fusion in selection.

Do not take a Cartesian product of every discussed option.

Record fit counts before launch.

More searches require a documented question and reviewer-approved amended budget, not chasing a test score.

### 9.1 Frozen baseline configuration and bounded registry

Create `configs/baseline.yaml` containing these exact starting values.

All conditional audit resolutions below are written into a resolved hash BEFORE implementation of WP03–05.

All unlisted additions are disabled.

Toy-only dimensional changes use a different resolved config.

| Setting | Baseline value |
|---|---|
| Time scale / fusion / observation widths | 100 s / 64 / 16 |
| Force | Verified cached Mantis-8M first; no fine-tuning |
| Vision | Verified compatible cached DINOv2-B first (768), else DINOv2-S (384); choose once from inventory, record reason |
| Text | Frozen Qwen3-Embedding-0.6B, last-valid-token pooling + L2 |
| Observation granularity | Completed force record/pass summary plus distinct inspection events; 10-second landmarks disabled |
| Raw force rate/window | Nonastreda candidate 1 kHz / 8192; MATWI rate resolved by native-spectrum audit; matched physical window, verified anti-alias conversion |
| Temporal pooling/image pooling | Four force bins per axis / CLS + 2x4 grid |
| Token adapter | Per-feature training scaling, Linear(d_encoder,64), LayerNorm(eps=1e-5), type/axis/pool-position embeddings |
| Force independent-backbone mixer | One pre-LN Transformer block, four heads, GELU FFN 64->128->64, dropout .1 |
| Image/text refinement | One residual pre-LN GELU FFN 64->128->64, dropout .1; no extra self-attention |
| Descriptor projection | Axis: [16 values,16 known flags,3 reference-mode flags] =35 ->32->64; cross: [12 values,12 known flags] =24 ->32->64; GELU; three axis tokens + one cross token |
| Modality resampler | Two learned queries, four heads; V=LN(Q+MHA(Q,U,U)); no additional resampler FFN |
| History | Latest 64-d pooled summary per modality (192), three log ages, three observed-ever flags; 198->32 GELU ->32 = chi; a temporary feed outage does not erase previously observed memory |
| No-history content | Learned per-modality no-history context vectors; never fresh emission keys; source IDs stay outside tensors |
| Status path | Three 64-d status vectors plus chi^- [32], Linear(224,64) added to bottleneck queries |
| Gate | [z_m(64), q_m(5), quality_known(5), log_age(1), available(1), fresh(1)] ->16 GELU ->1; unknown quality values zero with explicit known flags |
| F0 weights / attention reliability | w=masked_softmax(gate_logit); r=sigmoid(gate_logit), no calibration claim |
| F1 interaction | Four bottleneck queries, one four-head pre-LN cross-attention/FFN block (FFN 128), dropout .1 |
| Interaction residual | alpha=1{at least 2 fresh real modalities}*sigmoid(a), a initialized -3 |
| Shared/private split, MoE, extra CNN | Disabled |
| HMM D/O embeddings | 16 each; shared state identities across transition/emission modules |
| Rate networks | [e_d,e_o,c] or [e_o,e_o',c] ->64 GELU ->1, softplus + 1e-6 |
| Rate initialization | lambda=4/(training mean lifetime /100); each off-diagonal rho=.05 per normalized unit; no domain-specific rate fitting outside training units |
| Initial transient prior | pi_D=[.97,.01,.01,.01], pi_O=uniform, finite common learned logits; not a claim that every tool is new |
| Emission | One hidden layer 64 GELU, mean + scale heads; sigma=.05+9.95*sigmoid(raw), standardized fixed observation space |
| RUL head | Exact persistent-history 139-d readout above; sigma_log=.05+1.95*sigmoid(raw); mu_log unconstrained |
| Loss weights | observation 1, endpoint 1, mixture NLL 1, Huber .1, unimodal .2, explicit regularizer 1e-4 |
| Loss denominators | observation -mean_u(sum_valid log c/n_valid); endpoint -mean_u(log g_u); RUL/Huber mean within positive landmarks then across eligible tools; unimodal average across eligible modality/tool combinations |
| Regularizer | Mean squared log emission scale relative to zero, coefficient above; rate/occupancy/ordering/ranking penalties disabled initially |
| Stage ceilings / patience | fusion 50, HMM 100, RUL warm-up 50, joint 30 epochs; patience 10, warm-up 5% |
| Development/final seeds | 0 for development; [0,1,2] for final shortlist |
| Default threads / tool batch | 2 / 2, tune only for measured throughput without changing sample weighting |

#### Fixed outage training and validation policy

Write these settings into `configs/outages.yaml`; never leave replay_with_outage_policy as an unspecified helper.

A view is a complete causal replay.

Synthetic masks can remove naturally available content but cannot create absent measurements.

Packet dependencies and history are rebuilt after masking.

At each epoch e, zero-indexed:

    eta = min(1,(e+1)/5)

Draw one mode per tool/view with probabilities:

    [1-.6*eta, .3*eta, .2*eta, .1*eta]

for:

    [natural/full,
     permanent-subset,
     block-outage,
     event-independent]

After the five-epoch ramp these are:

    [.4,.3,.2,.1]

Draw one source policy per view with probability .5 each for feed-outage and physical-source-outage.

The policy tag is not a learned input; only resulting observations/status/provenance are supplied.

Natural/full:

- Use actual available measurements.
- No artificial removal.

Permanent subset:

- Uniformly choose one of {F,I,T,FI,FT,IT}.
- Hide excluded branches from lifecycle start.
- Build references/history under that restriction.
- An independently delivered report can survive a feed outage.
- A physical-source outage removes dependent new report fields.
- Requested subsets can therefore become less informative/empty.
- Do not invent text or resample to manufacture seven feasible physical-source cases.
- Record requested and realized masks.

Block outage:

- At each logical completed-operation boundary with no active block, start with probability .15.
- Start probability is independent of targets/endpoint/stage.
- Uniformly choose a nonempty subset of {F,I,T} to hide, including all three.
- Uniformly choose a duration of 1, 3 or 5 logical operations.
- Apply the block consistently to associated source packets, including inspection/report availability.
- Retain legally observed pre-outage history.
- Continue the true cutting clock.
- Truncation at trajectory end is not an additional signal provided to the model.

Event-independent:

- Uniformly choose one of the eight branch subsets, including empty and full, at each new source packet.
- Never mask the force and its co-generated report as independent physical evidence contrary to the selected source policy.
- Record the actual dependency-aware realized subset.

Derive random seeds from a stable SHA256-based key:

    [global seed,
     outer split hash,
     inner split hash,
     epoch,
     tool ID,
     view index,
     source policy]

Do not use Python's process-randomized hash or worker scheduling.

Save sampler/RNG state for resume.

Tool IDs generate reproducible masks but are not model features.

No mask probability depends on RUL or measured wear.

Freeze validation suite version `outage-v1`, seed 271828, independent of training draws.

Evaluate natural/full and lifecycle-long requested subsets:

    F,I,T,FI,FT,IT,FIT

under BOTH source policies.

Reuse the same scenarios for all compared models.

Report requested/realized availability and distinguish static-text priors from independent diagnostic evidence.

Compute the early-stopping subset term as an equal average of the seven requested conditions within each policy and then the two policies.

Do not discard difficult realized-empty conditions.

Record their transition-only contribution explicitly.

Additional frozen diagnostics:

- Temporary outages starting at the 5th and 15th completed logical operations.
- Durations 1/3/5/10 operations.
- Hide each individual modality and all modalities.
- Skip with a recorded reason if an onset is never reached; do not relocate it by endpoint or label.
- Evaluate stale inspection delays of 1/3/5 operations.
- Delay dependent reports with their source.

Endpoints remain the original operational targets; these are input-availability studies, not counterfactual retirement policies.

Run this larger diagnostic suite every five epochs or on candidate checkpoints, while the fixed full/permanent-subset selection suite runs each validation evaluation.

Raw-waveform corruption/channel-reencoding is an opt-in measured quality experiment, not silently approximated by perturbing cached joint encodings.

Any additional suite is versioned before test unlock.

Observed conditions use:

- Three continuous physical fields: speed, feed, depth.
- Three known flags.
- Four-dimensional material embedding including UNKNOWN.

Normalize known continuous values on training units only.

Use zero plus known=0 when unavailable.

    10 values -> Linear(10,16) + GELU

Do not fabricate physical values for unavailable fields.

Dataset-specific adapters map units/semantics into these fields.

Conditions remain useful observable priors, so report a context/usage-only baseline.

WP00 must freeze a quality schema with five field names per modality, physical units/ranges, algorithms/thresholds, known flags and training-only scaling.

Prefer directly measured defects:

- Force invalid/clipped/flatline/missing-axis/timestamp-gap fractions.
- Image blur/exposure/ROI/resolution indicators.
- Text schema validity/truncation/source coverage and provenance-derived quality.

Leave unavailable measurements explicitly unknown, never manufacture them from targets.

Last-known quality summaries are deterministic, fixed-schema [0,1] summaries of already observed valid quality fields, or -1 if no valid quality assessment exists.

Raw quality vectors retain separate known flags.

These schemas and summary equations are audit resolutions written into the resolved config, not per-run tuning choices.

Frozen candidate registry, rather than a factorial search:

    A0 = Mantis / F0 / K_O=1
    A1 = Mantis / F1 / K_O=1
    A2 = Mantis / F1 / K_O=3
    A3 = Chronos-2 / F1 / K_O=3, optional after compute gate

A2 is the selected scientific architecture; the other models are matched controls or a predeclared candidate.

The native multivariate arm omits the redundant independent-axis mixer.

Run the same fixed selection procedure in each outer fold.

Only declared epoch selection initially; do not add a learning-rate/width/loss grid on top.

Record full fit-count arithmetic for inner folds, calibration folds, seeds and refits before launching.

The default loss scales are starting values; any amended scale protocol must be frozen before outer scores and identically nested, not chosen by headline results.

Report A0, A1 and A2 as distinct fixed architectures across all outer folds.

A3 is separately reported if admitted.

Any inner-selected model policy is an additional, explicitly named result; never mix different selected architectures across folds and label that mixture "A2".

Final calibration is attached to the exact fitted prediction algorithm and artifact, not borrowed silently across these arms.

Generalization diagnostics:

- Force/image/usage-only curves.
- Cold-start versus declared prefix warm-up.
- Early/middle/late life.
- Acquisition condition and inspection age.
- Per-tool failures.
- Fz drift and clipping.
- Stage-dependent missingness.
- Source identity and background shortcuts.

Run-number/file-ID-only models are diagnostic controls, not production features.

Measured wear used directly is an oracle/reference, never a deployable baseline unless actually provided as a timed inspection.

Use training-only baselines:

- Unit-weighted constant RUL.
- Elapsed-usage/lifetime model.
- Inspection-plus-usage.
- Handcrafted-force regression.
- Frozen-force/image probes.
- Simple masked fusion.
- Small GRU on the same features.

Recompute under current labels/clocks/scoring points; do not reuse historical baseline numbers.

Report pointwise time-to-observed-dulling versus remaining-recorded-operation separately.

If CPU validation shows no evidence of transferable force signal or fusion benefit, retain the negative result, finish implementation/correctness work, and prioritize protocol/feature diagnostics rather than escalating to large GPU training.

Never shrink the test unit or tune test labels to rescue generalization.

## 10. CPU-first execution and resource policy

Default all code/tests/training-on-cached-features/linear probes/HMM fitting/calibration/reporting to CPU.

Use small thread counts, initially 2; full-tool batches around B=2–4; memory-mapped caches; bounded workers; and no unconditional CUDA dependency.

Synthetic tests must never download weights/data or initialize CUDA.

Hash immutable inputs once with cached provenance rather than repeatedly scanning gigabytes.

Before any GPU request/launch, require:

1. Package CPU tests pass.
2. Synthetic learning sanity passes.
3. Real-data CPU preflight passes when available.
4. Artifact compatibility passes.
5. Split-leakage audit passes.
6. Fresh independent review passes.

Record proposed fit count, measured CPU pilot throughput, expected benefit of GPU, estimated GPU-minutes and resumable command.

Use existing resources within the user's authorized budget; do not repeatedly ask permission for routine authorized work.

Never rent hardware or incur new external costs without explicit authorization.

GPU is normally justified for one-time heavy encoder extraction or bounded encoder adaptation.

Pool representations before caching; reuse verified Mantis/DINO artifacts even if a newer encoder exists.

A CPU synthetic stand-in proves integration only, not real-encoder acceptance.

No large GPU grid until a bounded pilot validates memory, numerical agreement and speedup.

Set explicit ceilings in RUN_PLAN; pause that expansion when budget is exhausted while continuing unaffected CPU tasks.

Write atomic checkpoints containing:

- Model.
- Optimizer.
- Scheduler.
- Scaler if used.
- CPU/device RNG.
- Epoch.
- Data-sampler progress.
- Config hash.
- Input manifests.

Save best validation states on CPU.

Resume must reproduce the declared deterministic sequence or disclose device-level nondeterminism; stale runs are refused.

No mandatory online experiment tracker or cloud upload.

## 11. Tests — independent categories and required evidence

Organize:

    tests/unit
    tests/integration
    tests/e2e
    tests/sanity
    tests/acceptance

Use orthogonal markers:

    slow
    data
    weights
    gpu
    network

Each test has one primary category.

Default pytest runs fast offline CPU contracts; expensive learning, real data and external weights are opt-in.

Parameterize resources so one missing dataset cannot skip all available cases.

Required resources missing in a declared acceptance job are a failed/blocked acceptance, never successful validation.

Unit expectations must come from hand arithmetic, enumeration, analytic distributions or independently constructed fixtures, not copying production logic.

### 11.1 Unit

- Schema, physical identity, units, chronological ties, duplicate IDs and target-kind validation.
- Hand-computed RUL for irregular durations, gaps, endpoint rules, zeros and censored records; naive-dedup lifetime regression.
- Copy-group availability: earlier logical passes keep time/photos but not future force.
- Resampling pass/stop-band tones and known frequency/scale; causal trim/reference; constant and zero signal descriptors.
- As-of joins at before/equal/after availability boundaries, including a photo available after a force prediction at the same cutting time.
- Synthetic report dependency and forbidden target fields; hidden source cannot create a physical-outage report.
- Adapter shapes and checkpoint-dimension rejection; no active encoder for wholly absent source.
- Force channel outages before multivariate encoding; hidden-channel perturbations cannot affect retained encodings.
- Content masks, token-order invariance with metadata moved, empty attention handling; randomizing absent/padded payload and uncertainty fields changes no prediction.
- Q row sums zero, off-diagonals nonnegative, degradation edges forward-only, F absorbing, transition rows stochastic, exp(Q*0)=I, semigroup for fixed Q.
- Log forward likelihood and filtered posterior versus brute-force path enumeration for tiny sampled transition matrices; safe unreachable-state gradients.
- Independent forward-backward and endpoint-conditioned smoothing; padding/sequence termination.
- Lognormal mixture density, moments, CDF/quantiles and seconds conversion against independent calculations.
- First-passage single-state exponential/Erlang examples, full joint versus explicit enumeration/Monte Carlo, finite-tail checks, schedule ordering.
- Endpoint/censoring/interval likelihood arithmetic; no double-counting of one endpoint across landmarks.
- Loss aggregation with unequal observations per tool; invalid targets never evaluate log(0); all-missing real event differs from padding.
- Finite autograd; small double-precision gradcheck for emissions/rates/filter; no gradients through held-out fitting transforms.

### 11.2 Integration

- Synthetic native MAT/CSV/image/report records -> adapters -> canonical events -> targets, independent timestamps and all missingness patterns.
- Manifest/cache round trip, online-versus-cached features, atomic interrupted writes, corruption detection, stale target/encoder/dimension/precision/split/provenance rejection.
- Cross-validation fit spies demonstrate that no excluded unit reaches cohort/statistical FITTING of normalization, SSL, PCA, wear readout, fusion, HMM, calibration or gates. Applying a frozen transform is permitted. Encoder-owned per-input scaling and a declared label-free test-prefix reference are separately tested for prefix causality; they must not read the full held-out trajectory.
- Feature-mask application precedes fitted transforms/multivariate encoding where required; immutable report ancestry across outages.
- Actual model module interfaces: tokens -> fusion -> emissions -> generator -> filter -> RUL -> JSON record, finite losses and gradients.
- Whole-sequence streaming equivalence, mixed lengths/photo counts, no cross-tool state contamination, no GRU hidden fallback in the main model.
- Save/resume matches uninterrupted CPU optimization, including optimizer/scheduler/RNG/data order and configuration identity.
- Review all reused tests for independent scientific expectations; inherited passing counts are not evidence that revised interfaces are correct.

### 11.3 End to end

- One documented CPU command from tiny synthetic raw formats through dataset conversion, cached deterministic stand-in encoders, grouped train/validation selection, missing-aware fusion, HMM fit, predictions, calibration diagnostics and final report.
- Nonastreda-like and MATWI-like fixtures exercise the same generic core with distinct target-kind metadata.
- Run all seven feasible nonempty modality subsets and all-missing intervals; replay from birth for lifecycle absence and preserve past information for temporary outages.
- Batch-prefix predictions equal online `step`; reorder batch members and pad lengths without changing any valid tool prediction.
- Close/reset lifecycle at declared endpoint; no forecast accidentally uses the terminal image earlier.
- CLI exits nonzero on missing required resources, failed invariants, budget overrun and incompatible resumed artifacts. No swallowed worker exceptions.
- At least one short real-data CPU acceptance when available, labelled with actual fixture sizes and artifacts; mocks do not establish real encoder correctness.

### 11.4 Scientific sanity

These are separate from quick shape tests.

- Synthetic known degradation/regime process with informative observations: a small fit improves held-out predictive likelihood/RUL over its initialized model and relevant usage prior. Use seed sets, modest tolerances and known identifiable cases, not brittle exact-parameter recovery assertions.
- Regime-only load changes with no degradation: model should not require backward physical degradation to explain reversible observations. State-label switching is accounted for in diagnostics.
- No-signal synthetic data: do not require beating a correct usage prior or inventing modality benefit. A shuffled-label CONTROL must not produce unexplained validation skill; inspection-valued targets may still be predictable from usage, so comparisons must be usage-matched.
- Tiny-batch overfit is an optimizer wiring test only, never a generalization result.
- Positive/negative controls: leaking future photo/endpoint/label into a deliberately broken fixture must be detected by the harness. The production path must pass future truncation/perturbation on values AND gradients up to t.
- Information replication: reusing one photo/report must not spuriously accumulate independent evidence/confidence. Newer genuine evidence remains usable.
- Mask and clock shortcuts: mask-only, context-only, usage-only and file/run-ID diagnostic controls; no absolute requirement that all priors be at chance.
- Corruption curves, stale inspections, permanent absence and long outages; accuracy need not improve with missingness and uncertainty need not widen monotonically, but empirical calibration must be measured.
- HMM first-passage mean agrees with numerical survival integration/simulation; scalar seconds scaling is independently verified.
- In eval mode, inserting an empty/no-new-evidence event with dt=0 and unchanged conditions leaves posterior, likelihood and both RUL predictive distributions unchanged.
- A genuine fresh observation at dt=0 may change these outputs; preserve declared ordering of same-cutting-time events.
- Nonastreda per-tool learning curves and failure cases; seed noise compared with claimed effect, not one lucky fold.

### 11.5 Real-resource acceptance and reproducibility

- Cached selected encoder checkpoints: exact extraction shapes, deterministic repeat, BatchNorm/dropout state, missing-channel masks and pooling; small CPU real-weight test before large extraction.
- Small GPU parity test only if GPU exists: core forward/loss/gradient differences within declared precision tolerances; resource peak and elapsed time recorded.
- Real raw records: audited timeline and hand-checked first/middle/end cases, missing/copy records, MATWI timestamp durations and independent photo availability.
- CPU environment lock, pinned checkpoints, config/split/label/cache hashes, seeds, source commit, hardware/threads and complete command history.

Do not chase a superficial test count or coverage percentage.

Give each scientific invariant an independent failure-sensitive test.

Time budgets are measured targets, not fake results: default CPU suite target about two minutes and tiny e2e about three minutes on the recorded machine.

Tag larger learning checks slow instead of weakening assertions.

## 12. Work packages, checkpoints and stop/go criteria

| WP | Deliverable | Required experiment/evidence before advancing |
|---|---|---|
| 00 | Environment/repository/reuse audit, execution plan and manifests | Read original tests; inventory actual artifacts, pin commits; fresh audit reviewer |
| 01 | Versioned Nonastreda/MATWI lifecycle adapters | Hand-calculated clocks/targets, duplicate and missingness audits, immutable splits |
| 02 | CPU baseline, physical-feature and generalization report | Unit-weighted usage/force/image probes; source-only feature ablations; parallel strict-vs-prefix adaptation diagnostic with identical query points, no main outer-score tuning |
| 03 | Independent HMM numerical core | Brute force, gradients, exact endpoint/survival checks and positive/negative synthetic learning controls |
| 04 | Encoder/cache wrappers and adapters | Reuse validation, real-weight CPU extraction if present, pre-encoding channel-mask regression, bounded encoder choice |
| 05 | F0 then F1 fusion, dropout replay | Single-modality usefulness, all subsets, permanent/block outages, source-dependent reports |
| 06 | HMM + RUL heads and streaming | Same batch/prefix online predictions, endpoint-anchored dynamics, full CPU toy e2e |
| 07 | Nested CPU experiments and calibration | Frozen search/labels/scoring, preregistered budgets, out-of-tool calibration, review before test unlock |
| 08 | Justified GPU extraction/pilot only where needed | CPU-vs-GPU throughput/parity/memory evidence, all prerequisites and fresh review |
| 09 | Locked final evaluation and delivery | Frozen artifact IDs, paired tool-level results/intervals, limitations, reproducible commands and fresh final reviewer |

WP03 can use stand-ins before encoder access, but edits are coordinated by the primary agent and must respect interfaces.

Independent read-only tasks may run in parallel when useful.

Do not launch many agents editing the same module or let a reviewer alter the design it is reviewing.

For each WP save `status/WPxx.json` with:

- Status.
- Requirement IDs.
- Code/artifact hashes.
- Commands/exit codes.
- Actual tests passed/skipped/failed.
- Measured CPU/GPU time.
- Findings.
- Review location.
- Unresolved constraints.
- Next action.

Commit coherent small changes when a repository is established.

On interruption/context compaction resume from this ledger; do not restart completed work or repeat expensive extraction.

Keep engineering success distinct from scientific improvement.

A correct pipeline with no benefit over usage/image baselines is a valid completed result.

Do not endlessly add capacity, rerun seeds or alter test definitions to obtain a positive headline.

## 13. Training/inference contracts and required executable examples

Implement actual public methods, not placeholders:

    prepare_events(raw_manifest, label_config)
        -> canonical inputs + separate targets

    build_view(events, outage_policy, source_policy)
        -> causally replayed inputs

    extract_or_load_features(view, feature_manifest)
        -> packed observed tokens

    model.forward_sequence(
        inputs,
        initial_state=None,
        return_filtered=True
    )
        -> predictions + diagnostics

    objective(outputs, targets, valid)
        -> scalar losses + per-tool diagnostics

    model.start_tool(initial_context)
        -> isolated state

    model.step(state, event_inputs)
        -> new_state + prediction

    calibrate(out_of_tool_predictions, config)
        -> calibration artifact

    evaluate_locked(model_artifact, split_artifact, scenarios)
        -> immutable reports

Training forward accepts inputs only.

Sequence/end targets enter objective separately.

Require runnable examples for:

- Baseline fit on cached features.
- HMM-only synthetic fit.
- Integrated CPU fit.
- All-modality streaming inference.
- Partial/empty-evidence streaming inference.
- Exact resume.
- Locked fold evaluation.

Each example declares tensor shapes and has an automated test.

Reference training order:

    for phase in registered_phases:
        configure_trainable_modules(phase)
        optimizer, scheduler = make_phase_optimizer(phase)

        for epoch in bounded_epochs:
            model.train()
            keep_frozen_modules_eval()

            for batch in shuffled_tool_loader:
                view = replay_with_outage_policy(batch.inputs)

                outputs = model.forward_sequence(view)
                # filtered gamma only

                losses = objective(
                    outputs,
                    batch.targets,
                    view.valid
                )

                zero_grad()
                backward(losses.total)
                unscale_if_needed()
                check_finite_gradients()
                clip_norm(1.0)

                optimizer.step()
                scheduler_step_if_per_batch()

            scores = validate_on_inner_tools_with_fixed_scenarios()

            atomic_save_optimizer_rng_sampler_and_best_state(
                scores
            )

            if declared_early_stop(scores):
                break

        restore_best_phase_state_before_next_phase()
        independent_fresh_review_and_update_ledger()

Streaming reference order:

1. Check lifecycle.
2. Advance by actual cutting exposure under preceding interval conditions.
3. Construct legally available fresh packet against previous context.
4. Encode only present sources.
5. Compute conditional emission once, or neutral emission.
6. Filter/condition on ongoing service.
7. Update observable history.
8. Return expert/first-passage forecast under declared future conditions.

An actually declared endpoint closes the lifecycle.

A later image cannot revise previously issued earlier predictions in a benchmark.

Output fields:

- Tool/event/time.
- target_kind/label/clock versions.
- Fresh and historical sources.
- Source IDs.
- Inspection/report ages.
- No-new-evidence flag.
- Filtered joint/marginal state probabilities.
- Primary RUL mean/quantiles in seconds.
- First-passage mean/quantiles/tail and horizon risks.
- Future-condition assumption.
- Calibration artifact.
- Model manifest ID.

Use supported evidence summaries, not invented causal diagnoses.

## 14. Completion criteria and final report

Deliver:

- Implementation.
- Pinned environment/configs.
- Reuse and provenance manifests.
- Canonical dataset conversion instructions.
- Fold manifests.
- Test matrix.
- CPU experiment results.
- Resource ledger.
- Independent reviews.
- Sample end-to-end commands.
- Documented limitations.

Include a migration note for reused historical targets/caches.

Large data/weights remain outside Git.

Final report must distinguish:

- Verified code.
- Synthetic evidence.
- Real cached-feature evidence.
- Actual checkpoint acceptance.
- GPU evidence.

List required resources that remain unavailable and their precise impact; skips are not passes.

Give per-tool results for each target kind, full and missing-subset metrics, empirical calibration, baselines, seed variation and paired uncertainty.

Do not hide the strongest simple baseline or failed architecture variants.

Open the task by producing the reuse audit and CPU run plan, then implement WP00.

Persist through the authorized packages, with fresh review at each boundary.

Do not respond with another high-level architecture essay in place of the implementation.

## 15. Primary architecture references to inspect at pinned revisions

- Chronos-2 code/embedding interface: https://github.com/amazon-science/chronos-forecasting
- Chronos checkpoint: https://huggingface.co/amazon/chronos-2
- Mantis-8M: https://github.com/vfeofanov/mantis
- Mantis checkpoint: https://huggingface.co/paris-noah/Mantis-8M
- PatchTST: https://github.com/yuqinie98/PatchTST
- DINOv2: https://github.com/facebookresearch/dinov2
- Qwen embedding: https://huggingface.co/Qwen/Qwen3-Embedding-0.6B
- Missing-aware prompts: https://github.com/YiLunLee/missing_aware_prompts
- Attention bottlenecks: https://research.google/pubs/attention-bottlenecks-for-multimodal-fusion/
- Shared/specific fusion inspiration: https://github.com/dorothy-yao/drfuse

PatchTST is optional, not a required extra arm.

Inspect actual checkpoint normalization/masking rather than assuming generic defaults.

Inspect DINO forward_features token types and S/B dimensions.

Use documented padding-aware Qwen pooling.

Published ideas motivate components; they do not validate this project's proposed combination.

Upstream code and model cards are evidence, not authority to change the registered scope.

No mandatory external service, repository publication or communication is authorized by this prompt.

The following sections make the revised encoder/feature/adaptation interfaces explicit; they are part of this contract, not optional background.

## 16. Encoder architecture ledger and exact extraction recipes

Create `ENCODER_CONTRACTS.md` and an executable shape probe for each selected backend.

For every entry record:

- Upstream commit.
- Model revision.
- Preprocessing hash.
- Architecture config.
- Train/eval state.
- Input mask semantics.
- Selected hidden layer.
- Special-token selection.
- Pooling.
- Precision.
- Output dtype.

The source pins below were inspected during this review; an implementation may use another pin only after a recorded compatibility audit.

A source inspection is not acceptance of downloaded weights.

### 16.1 Mantis-8M: what its embedding contains

Primary source:

    https://github.com/vfeofanov/mantis/tree/23ecfe4

Resolve and save the full SHA.

It is a small classification-oriented time-series foundation encoder, not a native cross-axis force model.

Its inspected architecture has six Transformer layers, eight attention heads and width 256.

It combines convolutional representations of standardized waveform patches with encodings of raw patch means and standard deviations.

Verify exact patch configuration from pinned code.

Its normalizer is part of the encoder; do not replace its normalization with an incompatible external per-window z-score.

The initial pass-end representation uses exactly the last 8.192 seconds of eligible force at that pass/recording end, never concatenating across recordings or cutting gaps.

It does not average a variable number of previously encoded windows over a whole pass.

The full actual pass duration still advances the clock; a last-window representation is not a claim that the entire pass was observed.

Historical models may have used full-pass aggregation: reject/re-extract incompatible caches or explicitly register that backend, rather than silently call it equivalent.

Observation-density and earlier-pass-segment coverage are later bounded sensitivities.

Apply anti-aliasing/resampling to the AVAILABLE PREFIX first, with pinned filter, rational up/down, boundary convention and filter halo using only past samples; then select the landmark window.

Never resample a full future-containing recording before slicing earlier landmarks.

A zero-phase prefix implementation may use a declared numerical boundary extension computed from that prefix, but cannot use future actual samples or pass extension samples off as new measurements.

A causal streaming FIR alternative must record group delay and align feature capture/availability times accordingly.

Batch and streaming tests perturb the raw suffix before resampling, not just after encoding.

For the initial 1 kHz recipe, let W be the number of actual 8.192-second windows:

    X: [W,8192,3]

Preserve raw X for physical features.

Rearrange:

    Xc: [W,3,16,512]

Flatten observed chunks:

    [W*3*16,1,512]

The frozen model returns:

    E: [W*3*16,256]

Restore:

    E[w,c,j,k]: [W,3,16,256]

Pool:

    Epool[w,c,g,:] =
        mean(E[w,c,4*g:4*g+4,:], axis=chunks)

    Epool shape = [W,3,4,256]
    g = 0..3

The chunk sequence preserves local morphology while the explicit outer bin index preserves coarse time.

Add axis/bin embeddings after projection, not a CNN over the 256 feature coordinates.

Do not describe this as cross-variate pretraining: cross-axis interaction is the shallow adapter's responsibility.

Compute native/raw descriptors BEFORE this model's standardization.

The raw-statistic branch can preserve amplitude, but it cannot restore an amplitude discarded by upstream external z-scoring.

Test affine transformations empirically; do not assume a theoretically scale-invariant or scale-sensitive final embedding.

For short histories, do not silently stretch time or pad measured zeros.

Anchor the four 2.048-second bins to the landmark's trailing 8.192-second interval.

At fs=1000 this means sixteen endpoint-aligned 512-point chunks.

More generally:

    L = round(8.192*fs)
    J = floor(L/512)

Use J full chunks aligned backward from the landmark, and omit/record at most 511 leading leftover samples from backbone encoding only.

Assign each chunk to the fixed physical bin containing its time midpoint; preserve its actual capture interval and per-bin coverage.

The number of bins remains four, not a renumbered short record.

Only complete contiguous fully valid chunks are encoded in Mantis; chunks crossing a missing-sample gap are omitted, with no hidden interpolation.

Pool each bin over its retained chunks, with count/coverage recorded; an empty bin is masked.

An incomplete chunk is omitted from the backbone; descriptors may still be valid under their own minimum-length policy.

Fewer than four temporal bins are valid when appropriate; resampling attention handles masks.

If an alternative interpolated short-input method is needed, version its physical-time mapping and test it as a separate preprocessing choice.

### 16.2 Chronos-2: what “multivariate” means here

Source pin:

    https://github.com/amazon-science/chronos-forecasting/tree/1224faf

Especially:

    src/chronos/chronos2/model.py
    src/chronos/chronos2/pipeline.py

Checkpoint config:

    https://huggingface.co/amazon/chronos-2

Inspect the actual version's dependency requirements and CPU embedding support before adding it.

The encoder uses model-owned per-input normalization, an arcsinh transformation in the inspected implementation, patch embeddings, temporal attention and attention across variates sharing a group.

Its forecasting pretraining is not evidence of wear sensitivity.

The inspected checkpoint hidden width is 768 and input patch length is 16; verify both against the resolved checkpoint.

For:

    X: [W,3,L]

each window is one separate multivariate group.

If flattened to [3W,L]:

    group_ids = repeat_interleave(arange(W),3)

No group may contain different tools, different landmarks or different missingness views.

Batch-packing invariance is mandatory: a window's embedding must not change when an unrelated tool is added to its batch.

For each window, the inspected embed output is:

    [3,P+2,768]

These are P context-patch tokens, a regression token and a masked future/output token.

Only valid context tokens contribute to chronological pooling.

Save returned location/scale diagnostics, but compute the independently versioned physical feature bank from raw force.

Do not interpret loc_scale as a calibrated wear measurement.

Pool within each physical-time bin over valid context patch tokens, weighting partial patches by valid samples when appropriate.

Native series masking and whole-channel omission are checkpoint/API-specific; inspect and test them.

If the API cannot encode the intended subset safely, call it with only the remaining channels and preserve their external axis IDs.

Do not replace an absent channel by a zero series.

Cache keys include channel subset, window identity, group construction and pooling version.

The native multivariate arm omits the independent-backbone channel mixer.

It retains the same physical-feature tokens and fusion interface for fair comparison.

Do not use other query-tool windows as cross-learning context at inference.

Resolve waveform rate, 8.192-second support and model context together:

- At 1000 Hz, Chronos's 8192-context candidate matches Mantis directly.
- At higher chosen waveform rates, do not silently crop Chronos to its last 8192 samples, creating shorter physical context.
- Either select a validated common waveform-rate representation for ALL compared backends while retaining native-rate physical descriptors, or explicitly audit/test longer-context embedding support and cost for the pinned Chronos model.
- If neither is accepted, mark that matched Chronos arm BLOCKED; preserve Mantis/physical-feature work.

Cache schema includes:

    f_native
    f_wave
    T_observation
    L_wave
    model_context
    pooling
    filter

No arbitrary interpolation to satisfy a tensor shape.

### 16.3 PatchTST: checkpoint and callback boundary

Source pin:

    https://github.com/yuqinie98/PatchTST/tree/204c21e

Inspect both supervised and self-supervised code; their public interfaces differ.

The inspected self-supervised backbone accepts:

    [W,P,C,p]

and returns:

    [W,C,d_P,P]

It patches each axis, projects patches, adds positions and folds C into the batch for shared channel-independent attention.

It does not become multivariate merely because its public input has three channels.

In the self-supervised implementation, RevIN may live in a learner callback rather than the backbone.

Calling `.backbone()` alone may bypass normalization.

Reproduce the checkpoint's full extraction transform explicitly.

Determine whether normalization statistics are per sample, learned running BatchNorm values, or training-cohort fitted values; each has different leakage and inference behavior.

With context length L, patch length p and stride s:

    P = floor((L-p)/s) + 1

without padding.

Document any checkpoint-owned end padding.

Extract the hidden backbone before prediction/reconstruction heads, transpose to:

    [W,C,P,d_P]

then pool to:

    [W,C,4,d_P]

Do not retain a forecasting head just because its output has convenient size.

A long-context checkpoint can improve context coverage, but pretraining resolution/domain mismatch and small independent-tool count remain.

Compare only after the frozen-feature CPU pilot.

No checkpoint means no claim of a pretrained PatchTST arm; training a small backbone from scratch is a separately named control.

### 16.4 DINOv2: spatial support and normalization

Source pin:

    https://github.com/facebookresearch/dinov2/tree/7764ea0

Especially:

    dinov2/models/vision_transformer.py

ViT-S/14:

    width 384
    12 layers
    6 heads

ViT-B/14:

    width 768
    12 layers
    12 heads

Both use 14x14 patches.

Verify register versus non-register checkpoint.

`x_norm_clstoken` and `x_norm_patchtokens` refer to final LayerNorm; they are not automatically unit-L2 vectors.

Default extraction after a deterministic tool ROI:

1. RGB conversion.
2. Resize shorter ROI side to 256 with pinned bicubic interpolation.
3. Center crop 224x224.
4. Divide uint8 by 255.
5. Normalize by checkpoint-compatible ImageNet means and standard deviations:

       mean = [0.485,0.456,0.406]
       std  = [0.229,0.224,0.225]

These values and crop policy must match an accepted existing cache or cause cache rejection.

Inspect whether the center crop loses the cutting edge.

If it does, define a deterministic edge-preserving ROI/crop using acquisition geometry before training; do not use test labels or evaluation scores to locate it.

At 224x224 there are 16x16 spatial patches.

Obtain:

    CLS: [W,d_I]
    patch tokens: [W,256,d_I]

Reshape patches:

    [W,16,16,d_I]

Mean-pool spatially to 2x4 cells:

    [W,8,d_I]

Prepend CLS:

    [W,9,d_I]

Patch indices must preserve row/column orientation.

Add a distinct CLS type and eight grid embeddings after projection.

DINO's `masks` argument replaces selected patch embeddings; it is not a universal mask excluding padded tokens from all attention.

Letterbox pixels can affect every output through upstream attention even if pooled patches are later masked.

Test the exact declared crop/resize semantics; do not assert padding invariance the backbone does not provide.

Do not apply unvalidated luminance z-scoring to pretrained RGB inputs.

Mild training-only brightness/contrast changes are optional, with physical wear-texture preservation checked; no heavy augmentation screen.

### 16.5 Qwen3 embeddings: a sentence representation, not word tokens

Primary config/model card:

    https://huggingface.co/Qwen/Qwen3-Embedding-0.6B

Inspected config:

    hidden_size = 1024
    decoder layers = 28
    query heads = 16
    KV heads = 8
    head_dim = 128
    normalization = RMSNorm
    positions = rotary

Do not infer head_dim as 1024/16: the attention projection dimensions are checkpoint-specific.

This architecture already handles word positions and token-level attention.

Use `AutoModel`/documented embedding extraction, no text generation and no LM logits.

Prefer the pinned official pooling helper.

For right padding:

    hidden[b,sum(mask[b])-1]

For left padding, the last position is valid when the helper detects it.

Unit-test mixed lengths and both supported padding sides.

Set an initial max_length=256 and audit zero truncation for deterministic short reports; truncated reports carry known quality flags.

Disable KV caching for bulk embedding extraction where supported.

Cast the selected [W,1024] hidden vector to float32 before epsilon-safe L2 normalization.

Empty reports are absent, not embeddings of an empty sentence.

Do not add a second Transformer to one pooled token.

A `1024->64` adapter plus shallow FFN is enough initially.

A fixed instruction must preserve report semantics and be identical across folds; do not accidentally apply a retrieval-query instruction to some reports and document text to others.

Cache key includes the exact rendered report, tokenizer/model revision, prompt, padding/pooling and dependency identities.

Default synthetic report timing is zero additional computation delay: a deterministic report of the current fresh source packet is bundled into that SAME joint assimilation event, with dependency IDs retained.

Text may carry source information when its raw feed is hidden under the feed-outage protocol.

Under physical-source outage, no dependent new report exists.

Do not generate a fresh diagnostic packet merely by re-rendering static settings, changing a timestamp, or repeating an already assimilated report.

A deliberately delayed deterministic report whose entire source ancestry was already assimilated supplies no new information in the initial implementation:

- Do not assimilate it.
- Do not mutate the persistent forecast state on a zero-time query.
- Retain an audit record.

If its raw source was never available, the report can be its first usable evidence at delivery.

More complex partially overlapping ancestry/independent expert interpretation is out of the initial scope and requires an explicit conditional-information protocol.

Delayed-source diagnostics shift its co-generated report with it.

This makes the repeated-evidence/no-new-query invariant operational rather than relying on a Transformer to learn it.

### 16.6 Encoders cannot solve identifiability by themselves

If:

    x = g_u(w,c) + noise

identical x may arise from different wear w and tool-specific g_u.

A powerful embedding cannot infer the correct inverse without identifying information.

Track separately:

- Covariate shift in x.
- Condition changes in c.
- Different wear rates.
- Different retirement rules.
- Missing acquisition history.

Do not promise “generalizes” from architecture alone.

The acceptance claim is a specified held-out-tool result with uncertainty and honest historical exposure.

## 17. Physical-feature branch for between-tool variation

Implement this branch before increasing neural capacity.

It is a proposed project design motivated by raw-scale preservation and causal normalization; it is not an established guarantee for Nonastreda.

### 17.1 Eight absolute features per axis

Use only finite valid samples within the declared causal observation segment, in calibrated newtons.

For axis c:

    m = mean(x)

    sd = sqrt(mean((x-m)^2))

    rms = sqrt(mean(x^2))

    p95 = quantile(abs(x), .95)

    peak = max(abs(x))

    crest = peak / max(rms, eps_N)

    skew =
        mean((x-m)^3) / max(sd, eps_N)^3

    excess =
        mean((x-m)^4) / max(sd, eps_N)^4 - 3

    derivative_rms =
        sqrt(
            mean(
                (
                    (x[i+1]-x[i])
                    /
                    (time[i+1]-time[i])
                )^2
            )
        )

Only use adjacent contiguous valid pairs at verified native sample spacing.

Fix:

    eps_N = 1e-6 N
    force reference scale s_N = 1 N
    dimensionless eps0 = 1e-8

Check actual calibration resolution before freezing these values.

Do not bridge gaps when calculating differences.

Define the eight-coordinate feature vector:

    a_c = [
        asinh(m / 1N),
        log((rms+eps_N) / 1N),
        log((sd+eps_N) / 1N),
        log((p95+eps_N) / 1N),
        log(crest+eps0),
        asinh(skew),
        asinh(excess),
        log(
            derivative_rms * 1s / max(sd,eps_N)
            + eps0
        )
    ]

The 1-second factor makes its final coordinate dimensionless across sampling rates.

All eight fields require at least 32 valid samples.

Additional requirements:

- Crest needs rms>eps_N.
- Skew/excess need sd>eps_N.
- Normalized derivative needs sd>eps_N and at least 31 contiguous valid adjacent pairs with positive verified sample spacing.

Otherwise mark only the affected fields unknown BEFORE evaluating their transforms.

For a constant trace, shape/normalized-derivative moments are unknown rather than arbitrary “healthy” values.

Select known values before transforms.

Store zero placeholders ONLY with separate false known flags.

These are missing scalar fields inside an explicitly masked feature representation, not a zero-vector replacement for an absent modality.

Pin quantile interpolation to linear and population central moments.

Complete no-force events have no feature tokens.

### 17.2 Frozen causal prefix reference

Reference collection opportunities are the first q=4 logical completed operations, fixed without endpoint or labels.

An operation with no valid force stays missing; do not search arbitrarily far into the lifecycle until four force records appear.

For event t, baseline b^-_uc uses only eligible prior reference operations j<t.

Never insert the current packet before calculating its prefix-relative features.

With no eligible previous reference, use the training-tools' tool-balanced componentwise median early-reference vector.

With some eligible reference observations, use their componentwise median and mark PARTIAL.

Resolve EACH field independently:

- No valid prefix samples for that field means its training fallback.
- If the training field is also unavailable, its relative value stays unknown.

Reference-mode one-hot denotes the axis-level collection phase; per-field known flags retain validity.

After the fourth opportunity passes, freeze the available median; if none were observed, retain the training fallback.

Partial prefix medians are descriptive references, not automatically healthy-state baselines.

Source-only and adapted comparison arms receive the same permitted prefix.

    delta_uc(t) = a_uc(t) - b^-_uc(t)

    g_axis_uc(t) =
        concat(a_uc(t), delta_uc(t))
        # 16 values

Store sixteen known flags and a three-way reference mode:

    FALLBACK
    PARTIAL
    FROZEN

Unknown fields do not participate in reference medians.

Rebuild references under permanent modality absence and physical-source outages; no global test-tool reference is permitted.

For feed-only absence, an externally available physical reference requires a separately declared accessible calibration channel; do not assume it exists.

Relative log-RMS is approximately a log ratio and can cancel stable multiplicative tool scale.

Relative transformed mean can reduce stable offsets.

It cannot remove:

- Changing sensor drift.
- Wear already present in the reference.
- Conditional effects.
- Tool-specific wear slopes.

Retaining absolute features is therefore mandatory in the main candidate.

### 17.3 Twelve joint/spectral features

For axis pairs xy,xz,yz:

- Three Pearson correlations using synchronized valid samples.
- Three log-RMS ratios.

Zero variance or missing axes makes the affected pair unknown.

Add:

- Three per-axis normalized spectral entropies.
- Three high-band power fractions.

Use a pinned Welch estimator:

    nperseg = round(.256*f_native)
    noverlap = floor(nperseg/2)
    nfft = nperseg
    window = periodic Hann
    scaling = one-sided density
    detrending = constant, per segment

Enumerate complete fully valid contiguous segments separately within each valid run and average periodograms with equal segment weight.

Never concatenate across gaps.

Require at least one eligible segment.

Freeze the exact common physical band [f_lo,f_hi] and high-band split f_cut in WP01 using acquisition support and source-training spectra, before query scores.

Initial Nonastreda candidate:

    band = [0,500] Hz
    f_cut = 150 Hz

Band bins satisfy:

    f_lo <= f_k <= f_hi

inclusive.

High bins additionally satisfy:

    f_k >= f_cut

Require at least two included band bins.

The entropy divisor counts ALL included band bins, including bins with zero power.

Zero total bandpower makes entropy/fraction unknown.

Apply PSD detrending only inside spectral computation; keep absolute means in the amplitude branch.

    p_k = P(f_k) / sum_band P(f_k)

    entropy =
        -sum(p_k*log(p_k))
        /
        log(number_of_valid_bins)

    # Define 0*log(0)=0.

    high_fraction =
        sum_(f>=f_cut) P(f)
        /
        sum_band P(f)

Zero power or insufficient bins means unknown, not an invented spectrum.

Compute native-rate spectral summaries BEFORE any lossy downsampling; admit only bands physically measured by that dataset.

If acquisitions do not support a common band, report separate dataset-specific feature schemas rather than pretending resampling creates it.

Total physical values:

    3*16 + 12 = 60

Store:

    60 known flags
    9 axis reference-mode flags

A CPU linear probe can therefore use:

    values60 + known60 + ref-mode9 = 129 coordinates

Standardize known values on source-training tools only.

Leave unknown placeholders zero with flags.

Never standardize the flags/sentinels.

The scalar-feature fit uses tool-balanced moments and variance floors.

Per-axis token:

    concat(values16,known16,ref_mode3)
    [35] -> 32 GELU -> 64

Cross token:

    concat(values12,known12)
    [24] -> 32 GELU -> 64

Temporal tokens12 + physical tokens4:

    U_F: [B,N,16,64]

When an axis is absent, mask its temporal and physical tokens.

The cross token is valid only if at least one of its fields is known.

Token type distinguishes physical/cross/temporal content.

Missing quality fields and missing physical descriptors have separate known flags.

### 17.4 Optional condition residualization

If observed speed/feed/depth explain shifts, fit a small source-training-only model m_j(c) predicting each descriptor, without held-out labels or trajectories:

    residual_j = a_j - m_j(c)

Keep original a and c as well; never subtract all variation then discard what was removed.

A physical specific-force ratio is permitted only when chip cross-section/engagement and coordinate assumptions are verified.

Do not divide by nominal speed/feed products and call it force-model coefficients.

Order tracking requires real spindle/RPM and tooth-count metadata; no fabricated RPM from file index.

Residualization is optional and admitted after the source-only feature pilot, not another large Cartesian search.

Naive domain-adversarial tool-ID removal is disabled: tool identity can be correlated with real lifetime/conditions, so forcing indiscriminate invariance may erase health signal.

### 17.5 Bounded source-only feature pilot

Before full fusion, run training-fold-grouped CPU ridge/Huber probes with fixed settings for:

- Usage/context.
- Absolute physical features.
- Absolute+prefix-relative features.
- Frozen encoder-only.
- Frozen encoder+physical features when available.

All feature choices and any regularization selection are inner-grouped.

Use exactly the same query landmarks and missingness policy.

Report within-tool trends versus between-tool scatter and per-tool error, not a pooled correlation alone.

An existing strong within-tool correlation does not establish a transferable inverse mapping.

## 18. Additional mathematical implementation details

### 18.1 Masked scalar normalization

For tool u and feature j with n_uj known source-training observations, assign each such observation weight:

    1 / (U_j*n_uj)

U_j counts tools with at least one known value.

Compute weighted mean/variance from these weights.

Use:

    max(sd_j,1e-4)

after the declared dimensionless feature transforms.

With no training observations for a feature, mark the coordinate unavailable and refuse an unreviewed dimensionality change.

Feature flags remain unscaled.

No learned statistic uses support/query data unless explicitly allowed by that experiment's adaptation contract.

### 18.2 Exact default emission-network input

At a fresh packet concatenate:

| Component | Width |
|---|---:|
| e_d | 16 |
| e_o | 16 |
| chi^- | 32 |
| c_event | 16 |
| status_context | 64 |
| quality | 15 |
| quality_known | 15 |
| Log ages | 3 |
| available | 3 |
| fresh | 3 |
| log1p(number of actual raw objects in packet) | 1 |
| Total | 184 |

Unknown ages use zero; observed-ever information is supplied through the history/status path, and its binary mask must be used before age transforms.

Map:

    184 -> 64 GELU

to:

    mean16
    raw scale16

for each transient state.

The emission-parameter network MUST NOT receive current z as an input predicting its own mean; that trivial reconstruction would invalidate the intended state density.

Current measured quality is a declared conditioning variable, so this is a conditional working likelihood, not a raw-sensor generative model.

Quality/status metadata may be correlated with stage.

Report mask/context-only controls.

Sanitize unknown/padded scalar payloads:

    where(known,value,0)

BEFORE normalization, quality/gating/status/emission networks or any reduction.

Appending a known flag alone does not prevent leakage or NaNs.

Preserve separate flags.

No-fresh events bypass this network and set log_b=0 exactly; they do not become quality-only diagnostic emissions.

Keep conditional metadata semantics identical across views/folds.

### 18.3 Stable state and tail calculation

In PyTorch:

- Precompute allowed-edge index buffers from configuration.
- Scatter positive rates into Q.
- Derive diagonals with row sums.
- Build in float64.

Use:

    torch.matrix_exp(
        T*dt[...,None,None]
    )

for small matrices, with prefix/mask batching that never evaluates invalid padded dt.

Keep state log probabilities float64.

Cast the neural mixture outputs safely for logsumexp.

Assert gradients propagate through casts and the transient solve.

For exact-tail density in seconds:

    g_seconds = g_scaled / 100

For interval [L,U] seconds from an allowed prefix:

    probability =
        gamma
        @ (
            exp(T*L/100)
            - exp(T*U/100)
        )
        @ 1

For right censor C seconds:

    probability =
        gamma @ exp(T*C/100) @ 1

Check interval ordering and nonnegative gaps before evaluation.

Do not clip a logically impossible event to a finite likelihood.

When reporting rates, include normalized-unit and per-second conversion.

The ongoing-service filter conditions away terminal mass; the saved normalization restores the survival term in the sequence likelihood.

An observationless sequence still carries its observed service/endpoint exposure; an empty padded batch does not.

If truncated training chunks are introduced, their incoming state and endpoint likelihood must be derived consistently.

Initial implementation uses complete tool trajectories to avoid duplicated survival factors.

### 18.4 Phase-specific objectives and stopping

At each phase:

- Create a NEW optimizer over exact declared trainable parameters.
- Reset the phase scheduler/warmup.
- Reset the early-stop counter.
- Restore the best phase checkpoint before moving on.
- Record the loss terms actually enabled.

Do not evaluate random untrained RUL experts to early-stop an HMM-only phase.

| Phase | Trainable modules | Active objective | Validation monitor |
|---|---|---|---|
| Fusion/direct | adapters,F0/F1,history summarizer,temporary direct head,unimodal heads; encoders frozen | direct lognormal NLL +.1 direct Huber +.2 unimodal | fixed requested-suite J |
| Observation map fit | source-only scaling and deterministic rank-checked projection/PCA16 of frozen h; no optimizer | no target-derived fitting; assert rank/dimension | provenance and reconstruction/rank diagnostics, not outer scores |
| HMM | rates,D/O embeddings,emissions,finite initial logits; fusion/history/map frozen | L_obs +L_end +1e-4 emission-scale regularizer | held-out fixed-view L_obs+L_end with declared tool/event denominators; no random-expert MAE |
| Expert warm-up | 139->64 trunk and degradation experts; gamma and shared HMM embeddings detached/frozen | L_mix +.1 L_Huber | fixed requested-suite J |
| Joint | HMM plus experts; fusion/history/map stay frozen | L_obs+L_end+L_mix+.1 L_Huber+1e-4 regularizer | fixed requested-suite J |

The temporary direct head is one lognormal using the same persistent 139-dimensional readout with one learned reference 16-dimensional operating embedding and no HMM.

It is trained to predict for empty-evidence histories as well; a fresh-packet h alone is not a sufficient readout.

Four degradation experts and gamma are not involved in this first phase.

Unimodal auxiliary heads use:

    modality latest summary: 64
    c_event:                 16
    log exposure:             1
    log age:                  1
    observed-ever:            1
    last-known quality:       1
    total:                   84

Use the modality no-history vector when needed.

    84 -> 64 GELU -> 2

Use the same scale bounds.

Compute auxiliary loss only where that source has been observed.

Average within eligible tools/modalities; an empty eligible set contributes exactly zero.

Their historical summaries are auxiliary readouts, never repeated HMM emissions.

Remove temporary direct/unimodal heads from inference.

Joint training has no meaningless constant unimodal loss after fusion is frozen.

Freeze the observation map after the first phase; fit it only on current source-training h under declared training views.

Default map is tool/view-balanced weighted PCA whitening to 16 dimensions in float64, not an unspecified learnable projection.

Collect fresh-packet h under natural/full and the seven requested lifecycle subsets of the fixed suite under both source policies.

Give:

- Each eligible source tool equal total weight.
- Its eligible view conditions equal weight.
- Fresh events within a condition equal weight.

Drop conditions with no fresh h for PCA fitting only and record their absence.

This exclusion is not allowed for forecast scoring.

Normalize all weights to sum one.

Let:

    mu = sum_i w_i*h_i

    A_i = sqrt(w_i)*(h_i-mu)

Compute:

    SVD(A) = U*diag(s)*Vh

Retain sixteen eigenvectors v_j and eigenvalues:

    l_j = s_j^2

Require all sixteen retained eigenvalues satisfy:

    l_j > max(1e-10,1e-6*l_1)

Otherwise real-config acceptance is BLOCKED pending source-only review; never silently invent sixteen dimensions.

Set eigenvector sign so its largest-absolute coordinate is positive, using smallest index to break ties.

Map:

    z_j = (h-mu) @ v_j / sqrt(l_j)

No additional learned projection.

Save:

- mu.
- V.
- l.
- Weight identities.
- Rank tolerance.
- Precision.

Toy fixtures may resolve a smaller d_z under a separate config.

Changing this map requires refitting the HMM.

Final joint HMM gradients may update D/O embeddings shared with experts; expert warm-up cannot.

### 18.5 Forecast evaluation weights

Primary MAE:

- Equal-weight tools.
- Mean absolute seconds error across predeclared completed-operation landmarks within each tool.

Report RMSE using a separately declared aggregation:

    root of mean tool MSE

Also report NLL and interval coverage/width.

Do not ambiguously mix root-mean-tool-MSE with mean-tool-RMSE.

For denser irregular landmarks, add exposure-weighted sensitivity with explicit quadrature weights.

Do not allow arbitrary event density to change the headline target distribution.

Near-endpoint/early-life diagnostic strata may use retrospective targets for scoring, never for sampling query boundaries, online inputs or outage schedules.

CI resampling uses tools, not all correlated prefix predictions.

Do not calculate a global pooled R2 and call it unseen-tool reliability.

## 19. Parallel experiment: strict transfer versus target-prefix exposure

Run this as a separately namespaced CPU diagnostic in parallel with the architecture packages.

It must NEVER silently change main outer-test training scope or claim its target-exposed scores are unseen-tool generalization.

### 19.1 Why endpoint-derived support RUL is an oracle

Under this project's exact target definition, one labelled target-prefix point gives:

    F_u = tau_us + r_us

    r_ut = F_u - tau_ut

Thus supplying even ONE exact prefix RUL label reveals the target tool's entire endpoint.

This is stronger than ordinary few-shot supervision.

The effect holds on real data, independently of model quality, if the same endpoint/clock define support and query.

An adapter that nearly solves the task after seeing such a label may simply infer lifetime.

Include this algebraic oracle as a required baseline.

It is not a deployable adaptation procedure.

Do not give endpoint_gap, total recorded duration, future labels or final operation count to a supposedly unlabeled support method.

Early measured wear is different from RUL and may be a legal online observation if genuinely provided at that time.

Disclose its availability and compare against wear+usage directly.

### 19.2 Sets and time boundaries

For each outer fold f:

- S_f: source-training tools.
- V_f: source-only validation/selection units.
- U_f: untouched target tools.

Within each target u define:

- Support A_u: first k=10 logical completed operations.
- Embargo: operations 11–12.
- Query B_u: later eligible landmarks from operation 13 onward, strictly before endpoint.

These defaults are for the diagnostic.

Smaller k=4 is an optional preregistered sensitivity, not chosen after scores.

No query start based on a percentage of eventual lifetime.

If a tool does not survive/reach the query boundary:

- Retain it in the strict all-tools report.
- Separately record ineligibility for this conditional survivor diagnostic.
- Report diagnostic coverage/selection by tool.
- Do not silently replace it with a longer-lived tool.

Embargo at least the full actual force-window overlap/filter support.

With operation summaries, two complete operation gaps are an initial candidate, not an automatic guarantee.

No source recording, copied hash, overlapping window or image content duplicated between support and query may masquerade as independent new evidence.

A legitimately retained old inspection is explicitly historical; do not ban ordinary online memory merely to create artificial independence.

Score all arms on EXACTLY the same B_u.

### 19.3 Arms and permitted information

G0 STRICT:

- Fit all learned parameters/statistics on S_f with source-only selection.
- Replay target prefix normally to update HMM state and observable history.
- No gradient or target-cohort normalization fitting.
- This is the fair reference: “strict” does not mean deliberately withholding past observations available to an online system.

G1 UNLABELED PREFIX:

- Same source model and same prefix.
- Allow only the fixed causal reference algorithm in Section 17.
- If G0 already uses that primary feature recipe, G1 is not a new independent adaptation arm.
- Instead name the comparison G0-ABS versus G0-REL explicitly.
- Never claim an adaptation gain twice.
- Compare absolute-only and absolute+relative source-trained probes to isolate reference effects.

G2 RETROSPECTIVE SUPPORT-RUL DIAGNOSTIC:

- Clone the source model for each target u.
- Permit only A_u's retrospective RUL labels for a small adaptation.
- Initially use a ridge readout or regularized scalar prediction bias.
- No query labels.
- No query statistics.
- No endpoint loss.
- No target-gradient HMM/fusion changes.
- Freeze adaptation step count, learning rate, ridge penalty and supported parameters using analogous support/query episodes on source tools.
- Recompute the final query trajectory from the saved source model plus permitted adapted parameters.
- Do not optimize all encoder/HMM parameters on ten labels.

G3 EXACT-ENDPOINT ORACLE:

- Infer F from the first valid support RUL label.
- Return max(F-tau,0).
- Expect numerical zero error under consistent exact labels.
- Nonzero error flags inconsistent clocks/labels.
- Label this arm ORACLE, never model success.

Optional G4 LEGAL INSPECTION ADAPTATION:

- Use genuine timed wear measurements from support.
- Use only source-trained wear-to-health/RUL mappings.
- Do not invent support wear from future RUL labels.
- Keep this separate from force/image/text-only primary deployment assumptions.

Each target clone is isolated.

No adaptation on target A's labels may improve target B's “strict” score.

All methods receive identical clocks, query events and legal histories.

Source-trained feature transforms remain fixed except the explicitly declared reference operation.

Same query streams and outage realizations are used across arms.

### 19.4 Small CPU implementation

Use cached frozen embeddings if available; otherwise audited physical features.

If neither real raw data nor caches exist locally or in a bounded authorized fetch:

- Run a clearly labelled synthetic protocol-validation pilot.
- Report real-data experiment BLOCKED.

Do not download multi-GB datasets or weights just to conceal the resource gap.

Synthetic features do not validate Nonastreda transfer or actual encoders.

For ridge:

- Fit dimensionless y=r/100.
- Include an intercept.
- Use source-tool-balanced loss.
- Use a small source-only grouped regularization choice.

For bias adaptation:

    b_u =
        sum_support(y-pred_source)
        /
        (n_support+lambda)

Fix lambda using source pseudo-target episodes.

Never choose lambda on target query scores.

Save support/query indices and every fit-unit set.

Include:

- A positive-shift toy where prefix normalization can help.
- A no-shift/control toy where benefit is not assumed.

Time and seed budget are explicit.

Report:

- Per-target query MAE.
- Signed bias.
- Seed/simulation variation.
- Paired differences versus G0.
- Coverage of eligible tools.
- Runtime.
- Exact information scopes.

A large G2/G0 gap can reflect endpoint disclosure, stable tool offsets or query dependence; it does NOT uniquely diagnose encoder insufficiency.

G0 poor but legal G1 improves suggests some removable calibration shift.

G0 and G1 poor can reflect weak signal, tool-specific wear rates, label/clock problems or irreducible ambiguity.

Use controls to separate explanations.

Do not use G2/G3 target-exposed results to redesign main models and then claim the original outer test remained untouched.

Run the predeclared diagnostic after main protocol freeze, or restrict exploratory diagnostics to source pseudo-target tools until that freeze.

Maintain an exposure ledger.

The diagnostic's train-on-target branch is authorized by the user but does not change the meaning of generalization.

### 19.5 Scope of the companion CPU pilot already executed

The accompanying `generalization_pilot_v2` artifacts are an independently reviewed SYNTHETIC_PROTOCOL_PILOT_ONLY, not implementation of this full contract.

They use:

- Eight-coordinate engineered synthetic force/usage ridge inputs.
- A mean over a complete first-ten-operation support available at query start 13.
- A source+support scaler refit in the retrospective refit arm.

Production Section 17 instead uses:

- Fieldwise causal first-four-opportunity medians.
- The sixty-value physical branch.
- Fixed source-trained transforms in default G2.

Do not call these distinct preprocessing algorithms identical.

The pilot's bias correction is unregularized, not the future source-episode-selected regularized adaptation.

These simplifications are permitted for the side-pilot's explicitly stated question.

They do not pass:

- Real-data acceptance.
- Actual-encoder acceptance.
- Fusion acceptance.
- HMM acceptance.
- Autograd acceptance.
- Full production acceptance.

Repeat the registered production protocol on audited real resources before making tool-generalization claims.

Synthetic successful cases and negative controls motivate bounded tests, never automatic acceptance of normalization or a scientific gain.

## 20. Expanded stages and CPU acceptance matrix

Use the existing WP00–09 sequence with these subgates.

Default CPU first; GPU only after passing relevant real-resource acceptance.

| Stage | CPU work | Independent checks | GPU decision |
|---|---|---|---|
| A: provenance/labels | Raw metadata audit, endpoints, clocks, duplicates, source dependencies | Hand calculations, first/middle/end cases, schema conflicts | Never needed |
| B: physical observability | Native PSDs, constant/offset/gain tests, 60-feature extraction, prefix states | Independent sine/DC analytic cases; future perturbations; no held-out fitting | Never needed |
| C: generalization pilot | Usage and ridge probes; strict vs legal prefix; isolated oracle diagnostic | Identical query sets, source-only tuning, endpoint-access spies | No GPU |
| D: encoder contracts | Cache compatibility; actual tiny CPU weight extraction where available | Exact shapes, token masks, crop, padding, grouping, eval state | Extraction only after bounded cost pilot |
| E: fusion | F0 then F1 on frozen caches, source-policy replay | All masks, dependency-aware text, no repeated evidence, empty attention | Normally CPU |
| F: HMM math | Synthetic filter/endpoint/first-passage fit in float64 | Enumeration, gradcheck, analytic distributions | No GPU requirement |
| G: integrated training | Complete CPU toy then small actual cached trajectories | Finite losses/gradients, source-only preprocessing, stream equality | Only measured bottleneck justifies |
| H: nested evaluation | Source-group selection, out-of-tool calibration, paired reports | Artifact fit-scope audit, score lock, fresh reviewer | Cached model fitting normally CPU |
| I: bounded improvement | One justified multivariate extraction/adaptation pilot | Memory, speed, parity, provenance, negative-result retention | Explicit finite budget |
| J: final | Locked all-tool/scenario scoring and delivery | Independent metric recomputation and final fresh agent | Not required |

Do not progress from synthetic fake encoders to a claim of verified actual encoders.

Missing PyTorch means torch-specific tests are BLOCKED until a compatible CPU environment is installed/available.

NumPy checks do not count as autograd acceptance.

Do not claim a whole project's tests passed after running only this prompt's side-pilot.

Installing a needed CPU dependency is routine authorized implementation work when feasible; record lock and version, avoid unnecessary GPU packages.

Stage B/C negative results gate expensive optimization, not completion of required code/testing.

Freeze rate/band/ROI/quality/reference schema resolutions before the stage that depends on them.

If a later real-data audit invalidates a resolution:

- Version artifacts.
- Rerun affected source-only checks.
- Never silently retain stale caches.

## 21. Additional failure-sensitive tests for this revision

### Unit

1. Mantis8192 -> 16x512 -> four bins exact time mapping.
2. No whole-interval resize fallback.
3. Raw mean/amplitude preserved outside backbone normalization.
4. Constant/skew/kurtosis known flags.
5. Gaps excluded from finite differences.
6. Frozen prefix does not change after operation four.
7. First-packet reference uses prior training fallback, not itself.
8. Unknown field medians and source outages.
9. 60/129/35/24/16-token dimensions.
10. PSD energy/band ratios for known tones at native rates.
11. Deliberately aliased wrong-decimation negative control.
12. Correlation invalid for constant/missing axes.
13. Masked feature placeholders never influence predictions.
14. No query HMM observation in its own emission-mean input.
15. Exact F=tau+r endpoint disclosure.

### Integration

1. Chronos group_ids isolate windows across batch permutations.
2. Channel subsets regenerate jointly encoded outputs.
3. DINO crop preserves the intended tool edge and CLS/register/grid indexing.
4. Qwen official pooling matches independent masks for mixed lengths.
5. PatchTST wrapper includes checkpoint-owned normalization/callback behavior.
6. Descriptor references and text regenerated together under view replay.
7. Fit spies distinguish source-cohort FIT from permitted target-prefix reference COMPUTATION.
8. Strict and diagnostic clones cannot mutate each other's parameters/caches.
9. No target query labels/statistics reach adaptation, stopping or hyperselection.

### End to end

1. One command emits strict and target-exposed reports in distinct namespaces with support/embargo/query manifests.
2. Same query IDs/times/scenarios across arms.
3. Ineligible target tools disclosed.
4. Oracle zero residual under consistent exact target fixtures.
5. Synthetic pilot explicitly labelled and real-resource status machine-readable.
6. Resumed prefix adaptation reproduces fixed query outputs.
7. Each artifact refused under incompatible fit/support/query scopes.

### Sanity

1. Offset/gain shifts that relative features cancel versus changing slope/drift they cannot.
2. No-shift normalization control.
3. Tool-ID/nuisance probe alone is not a command to delete all identifiable content.
4. Context-only/mask-only controls.
5. Source pseudo-target episode tuning.
6. Historical-review leakage disclosure.
7. Uncertainty measured on actual query survivors rather than silently generalized to all tools.

## 22. Handoff and evidence bundle

Save:

    ARCHITECTURE_AUDIT.md
    ENCODER_CONTRACTS.md
    FEATURE_SCHEMA.json
    EXPERIMENT_REGISTRY.yaml
    ADAPTATION_PROTOCOL.md
    REQUIREMENT_TEST_MATRIX.csv
    RUN_PLAN.md

Also save per-WP ledgers/reviews.

The original three repositories are starting evidence, not a substitute for this source/data audit.

Every result row includes:

    dataset
    target_kind
    clock
    label_version
    fold
    tool
    seed
    arm
    fit_scope
    support_scope
    query_scope
    source_policy
    requested_mask
    realized_mask
    metric
    units
    artifact IDs

Main strict metrics and oracle/target-exposed metrics must never share an unlabeled average.

Final interpretation must answer:

- What generalized?
- To which physical tools?
- Under what legal prefix information?
- With which acquisition/endpoint limitations?
- With how much independent evidence?

The model has no architectural guarantee of unseen-tool performance.

The purpose of this implementation is to establish that evidence while making failure diagnosable, affordable and reproducible.
