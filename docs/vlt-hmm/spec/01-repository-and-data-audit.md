<!-- VLT-HMM master spec, §2. Verbatim from the user's master prompt; read docs/vlt-hmm/INDEX.md and REPO_RECONCILIATION.md first. -->

# 2. MANDATORY INITIAL REPOSITORY AND DATA AUDIT

Before modifying the architecture, inspect the entire relevant existing repository.

Identify and document:

- Current dataset loading and preprocessing implementation.
- Actual NONASTREDA directory structure.
- Available physical tool IDs.
- Number of observations per tool.
- Time-series channel names and dimensions.
- Sensor sampling frequencies.
- Duration of individual recordings.
- Existing segmentation and windowing procedures.
- Image resolution, acquisition timestamps and image identifiers.
- Text format, content, acquisition timing and identifiers.
- Modality availability patterns.
- Operating-condition variables.
- Existing RUL target construction.
- Physical units of RUL and cutting exposure.
- Lifecycle termination and failure semantics.
- Existing model architectures and encoder checkpoints.
- Existing Mantis-8M implementation.
- Existing DINOv2 implementation.
- Existing Qwen implementation.
- Existing F0 and F1 fusion mechanisms.
- Existing HMM state definitions and transition constraints.
- Existing probabilistic RUL heads.
- Existing training, evaluation and checkpoint-management procedures.
- Existing experiment identifiers and baseline results.
- Existing unit and integration tests.

The working assumptions from the previous project specification are:

- Dataset: NONASTREDA.
- Approximately 512 observations.
- Ten physical tools.
- Multivariate force measurements.
- Independently provided images.
- Independently provided textual descriptions.
- Mantis-8M temporal encoder.
- DINOv2 visual encoder.
- Qwen3 text encoder.
- Common embedding dimension of 64.
- F0 and F1 fusion alternatives.
- Four transient degradation states.
- Three latent operating regimes.
- One absorbing terminal state.
- Continuous-time factorial HMM.
- Neural and first-passage RUL prediction mechanisms.
- Existing A0, A1 and A2 experiments.

These are assumptions requiring repository verification, not instructions to overwrite existing definitions.

If an assumption differs from the repository, document the discrepancy and preserve the correct existing implementation unless a justified modification is necessary.

Produce an audit report before implementing the extensions.

Do not invent dataset characteristics, labels, timestamps, sampling frequencies or unavailable metadata.
