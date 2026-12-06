---
name: vlt-hmm
description: Working rules for the VLT-HMM program on Project 14 (VLT-inspired PatchTST/MoE temporal encoding, reliability-aware F2 fusion, modality dropout and outages, AGE, CCL, distillation, CT-HMM with probabilistic and first-passage RUL). Use for any task that implements, trains, tests or evaluates a VLT-HMM component or experiment E01-E33.
---

# VLT-HMM program rules

Binding addenda: docs/vlt-hmm/spec/16 (§46 synthetic maintenance logs = text modality) and 17 (§47 harmonization
with WP09). They override earlier spec sections where stated.
Sources, in order of authority for facts: the repository and the actual Nonastreda data; the VLT paper
(Wang et al., arXiv:2607.14510v1, keep a copy in docs/papers/); the master spec in docs/vlt-hmm/spec/ (authority for
intent, numbers and rules). Map of the spec: docs/vlt-hmm/INDEX.md. Known discrepancies and open decisions:
docs/vlt-hmm/REPO_RECONCILIATION.md. Progress and gates: docs/vlt-hmm/MILESTONES.md.

## For every task
1. Identify the milestone and experiment id; re-read the spec files MILESTONES.md lists for it and §39's tests.
2. Check REPO_RECONCILIATION.md: if the task depends on an unanswered conflict, ask the user (ask-the-user skill)
   and work on something unblocked meanwhile.
3. Open an RCA iteration (class ARCHITECTURE, TRAINING_SETUP, FUSION, ENCODING, DATA_PREPROCESSING or
   INSTRUMENTATION) with a falsifiable hypothesis and prediction; one component per iteration (`widen` only for a
   module that genuinely spans files).
4. Implement in the VLT-HMM package (proposed `wp10/`), reusing existing modules (wp02 data, wp03 HMM, wp04 adapters,
   wp05 replay/fusion, wp06 heads, wp09 orchestration) instead of duplicating them. Configuration-driven; no
   hardcoded paths, tool ids, channel counts or encoder dimensions; typed interfaces; tensor-shape assertions.
5. Write the §39 tests for the component first or alongside; they must fail on a deliberately broken version.
6. Train only through the RCA run tooling on Ruche (never on the login node); decide on inner validation only.
7. Record status (`proposed/implemented/tested/trained/evaluated/supported`) in MILESTONES.md and the ledger; label
   every mechanism as "reproduced from VLT" or "new contribution" in docs (spec §3).

## Hard rules (spec §44 plus the RCA loop)
Preserve WP09 and its experiment definitions and checkpoints; never change the target definition; never derive the
visual or textual modality from the time series; no tool-id embeddings; held-out tools never seen by preprocessing,
pretraining, SSL, selection, calibration or early stopping; causal as-of alignment for every modality; historical
evidence never counted as fresh; dropped modalities leave every pathway (features, histories, auxiliary heads,
reliability, HMM evidence, distillation/consistency masks); filtered (never smoothed) posteriors for online results;
final observations are not automatically failures; no claims of calibrated reliability, causal attention or verified
wear states without evidence; no complexity without ablation; no improvement claims from training loss; no fabricated
results, tests or status. Tools are the statistical unit: paired comparisons and tool-level resampling only.

## Text modality (§46)
K is synthetic maintenance logs. Generator inputs come only from the audited allowlist; never use labels, endpoint,
inspection outcomes, lifetime, future events, tool identity or cross-tool fitting. Force-derived sentences vanish with
force. Always run K-shuffled and K-null controls, and label every text result "synthetic maintenance logs
(simulated)". A text-only model that clearly beats elapsed life without `[force]` sentences means leakage: stop and
audit.

## Compute discipline
Screen components on the calibrated proxy (inner folds, few seeds); run full nested evaluation only for selected
comparisons (spec §32.5). Cache frozen-encoder features with keys covering checkpoint, preprocessing, source
observation and fold; invalidate on unfreezing or augmentation (§29 Stage 3B).
