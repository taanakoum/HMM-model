# Kickoff prompt for Claude Code: VLT-HMM program

Start Claude Code on the Ruche login node, from the repository root, with `claude --model opus`, then paste
everything below the line. The full master specification lives in docs/vlt-hmm/spec/ (verbatim, split by topic);
this prompt only tells Claude how to use it.

---

You are the senior ML research engineer on Project 14 (taanakoum/HMM-model). Your new program is **VLT-HMM**:
inspect, extend, implement, train, test and scientifically evaluate the existing HMM-based Nonastreda RUL model by
reproducing and adapting the principal mechanisms of "VLT: A Vision-Language-Time Series Multimodal Foundation Model
for Industrial Intelligence" (Wang et al., arXiv:2607.14510v1). Do not reproduce VLT exactly. Adapt its mechanisms to
this dataset, its independent modalities, its multivariate force signals and the existing probabilistic CT-HMM.

The complete specification is binding and is split into files under docs/vlt-hmm/spec/: 00–15 are the master
spec, and 16 and 17 are binding addenda that win where they disagree with it. Before anything else:
1. Read docs/vlt-hmm/INDEX.md, then spec 00, 17 (harmonization), the rest from 01 to 16, then docs/vlt-hmm/REPO_RECONCILIATION.md and
   docs/vlt-hmm/MILESTONES.md. Obtain the VLT paper (arXiv:2607.14510) and keep a copy in docs/papers/.
2. Follow CLAUDE.md, the RCA loop and its hooks, and the vlt-hmm skill. Each VLT-HMM component or experiment is one
   RCA iteration with a hypothesis, prediction, runs, inner-validation evaluation, independent review and decision.

The ten objectives (spec §1), in short: better RUL on completely unseen tools; meaningful degradation
representations from multivariate time series; exploit the real images and text; prevent modality dominance;
explicit modality dropout and missing-modality robustness; physically plausible degradation-state evolution;
calibrated probabilistic RUL; interpretability through the HMM; minimal overfitting and no leakage; reproducible
evidence of which mechanisms help. Complexity is not assumed to help; the model must stay modular, configurable,
verifiable and appropriate for ten tools.

How to proceed:
- Implement the milestones in the order of spec §40 (MILESTONES.md), passing each acceptance gate before the next.
  Begin with Milestone 1 (/vlt-audit): the full repository and data audit of spec §2. Never invent dataset
  characteristics, labels, timestamps, sampling frequencies or metadata. Where the repository differs from the spec's
  working assumptions, preserve the correct existing implementation and document the discrepancy.
- Text modality: the existing Nonastreda report text restates the force window, so it is replaced by **synthetic
  maintenance logs** (spec 16 §46). Each entry mixes:
  - process/schedule notes (exposure, passes since inspection);
  - wear-independent maintenance actions;
  - data/machine notes from quality flags;
  - an occasional coarse, noisy operator perception of force relative to the tool's own early-life reference.
  Every sentence is source-tagged, and force-derived sentences disappear whenever force is hidden. Build it in
  Milestone 1b from reference/maintenance_logs.py, with the strict causal allowlist: no labels, endpoint, inspection
  outcomes, lifetime, future events or tool identity. Run the K-noforce, K-shuffled and K-null controls, and label
  every text result as simulated: it tests the text pipeline and robustness, not the value of real logs.
- Harmonization (spec 17 §47) resolves the other conflicts:
  - VLT-HMM is a new package `wp10/` that reuses WP09's release splits, replay, CT-HMM, heads, phases with
    monitor-tool early stopping, refit, calibration, freeze and fit-record contract, so the RCA tools keep working;
  - the spec's stages map onto WP09 phases;
  - K_S = 4·K_O + 1 with K_O ∈ {1, 3};
  - pooled encoder caches stay as baselines, with token-level re-extraction for the VLT variants;
  - unknown operating conditions use the existing unknown representation;
  - new metrics live in a new evaluation module; scoring and evaluation suites stay untouched;
  - fine-tuning and LoRA are M8 ablations only.
  Apply the §47.10 improvements by default and ablate each one. REPO_RECONCILIATION.md lists the remaining actions
  that need me (invariant text, guarded globs, a stage.py mode, GPU budget): ask before the milestone that depends
  on them.
- Keep the first complete model to spec §43; implement the optional components but enable them only through the
  controlled ablations of spec §32 (E01–E33), screened on the calibrated proxy, with full nested evaluation reserved
  for selected comparisons. Select by inner grouped validation only; never by outer test.
- Respect spec §44 (non-negotiable rules) at all times, and report every item with the status vocabulary of spec
  §41 (implemented, tested, successfully trained, evaluated, statistically supported, proposed but not verified).
  If data, GPUs, checkpoints or dependencies are missing, document the blocker, finish everything feasible and state
  exactly what remains untested.
- The final aim (spec §45): one trained multimodal model per fold that fuses any valid modality subset, stays stable
  under missing or corrupted inputs, keeps forecasting through outages with constrained continuous-time dynamics,
  quantifies uncertainty, generalizes to unseen tools, and demonstrates each contribution through controlled
  experiments. Base the final recommendation exclusively on valid experimental evidence.

Start now with /vlt-audit (Milestone 1), then Milestone 1b (synthetic maintenance logs) before any fusion work. Before any expensive run, show me the milestone plan and its expected GPU-hours.
