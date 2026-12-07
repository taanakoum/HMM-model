# VLT-HMM milestones: working checklist

Order and gates are spec §40; do not start a milestone before the previous gate passes (§40: "Do not proceed from an
unstable milestone merely to complete the roadmap"). Every item carries one status from spec §41:
`proposed` → `implemented` → `tested` → `trained` → `evaluated` → `supported` (statistically supported improvement).
Never mark an unexecuted test as passed (§39.9). Update this file (append dated status lines under each milestone).

Each milestone runs as a series of RCA iterations (ledger.py open … close): one component or experiment per
iteration, with a hypothesis, a prediction, runs, evaluation on inner validation, review and a decision.

---

## M1: Audit and baseline (spec 01, 03, 04, 05, 12 §29 Stage 0, 14 §39.1)
Deliverables: repository audit report (every item of §2), dataset manifest (tools, observations per tool, channels,
sampling frequencies, recording durations, image resolution/timestamps/ids, text format/timing/ids, availability
patterns, conditions, RUL construction and units, termination/censoring semantics), verified HMM architecture,
grouped split implementation (reuse the WP01 release), reproduced WP09 baseline (A0/A1/A1r/A2), leakage tests,
text-leakage audit (§7.5).
Tests: §39.1 data integrity (all ten items).
Gate: no unresolved critical data-integrity issue. Answers to REPO_RECONCILIATION conflicts 1, 2, 4, 6 recorded.

## M1b: Synthetic maintenance logs (spec 16 §46, 17 §47.5; reference/maintenance_logs.py)
Deliverables: generator in `wp10/text/` adapted from the reference to the audited Nonastreda event fields (allowlist
verified label-free in M1), logs for all tools in `artifacts/wp10-logs/` (variants K-full, K-noforce, K-null; K-v
optional; K-shuffled produced at training time from training tools only), Qwen pooled + token-state extraction,
segment-level replay (force/visual segments withdrawn with their sources), freeze coverage, DECISIONS.md entry,
sample of 50 entries for the user to read.
Tests: §46.6 (allowlist/import graph, determinism, prefix invariance, no tool identifiers, tags, replay withdrawal,
final vs non-final inspection indistinguishability, same code path for controls).
Diagnostics before any K experiment: text-independence R², text-only vs elapsed life, endpoint-indistinguishability
classifier at chance.
Gate: all §46.6 tests pass and K-noforce text-only skill does not clearly beat elapsed life (otherwise audit for
leakage).

## M2: Multivariate PatchTST (spec 06 §9–10, 12 §29 Stage 1 and 1A, 13 §32.1)
Deliverables: patching with validity masks, patch/position/channel embeddings, shared temporal Transformer
(pre-norm), cross-channel attention with channel masks, chronological/sensor/global token pooling, temporal
adapter to 64, T0/T1/T2 output contract, Stage 1 training (and optional Stage 1A SSL, training tools only),
Mantis comparison.
Tests: §39.2 encoder and adapter tests.
Experiments: E01 Mantis baseline, E02 PatchTST, E03 + cross-channel.
RQ1, RQ2.
Gate: all temporal tensor-shape and masking tests pass.

## M3: VLT-style fusion (spec 07 §13–16, 09 §19, 13 §32.2)
Deliverables: modality adapters (§15 table), modality type embeddings, visual tokens (CLS + 4×4), text semantic
queries (4), FiLM on temporal first, F2 Path A (reliability-gated modality attention), F2 Path B (time-centric
attention, fallback query, mask/reliability/count biases), F2 projection, optional F3, fusion diagnostics,
F0/F1 comparison.
Tests: §39.3 subset items relevant to fusion (attention zero on missing content, weights sum to 1, fallback query).
Experiments: E08 F0, E09 F1, E10 F2, E11 + reliability and freshness, E14 optional F3; text controls K-full vs
K-noforce vs K-shuffled vs K-null on the best fusion (RQ5, labelled simulated).
RQ5, RQ6, RQ7.
Gate: all seven non-empty modality subsets produce finite valid predictions.

## M4: Robustness (spec 05 §7.2–7.4, 08 §17–18, 13 §33–34)
Deliverables: content and status pathways, learnable missing tokens (status only), quality and freshness, reliability
(fixed and learned), feature/token/whole-modality dropout, seven-subset categorical sampling intersected with natural
availability (log realized distribution), structured outages (durations 2–5, whole-trajectory, correlated,
intermittent channels, long inspection gaps, in exposure units where realistic), all-absent prediction-only path,
corruption benchmark.
Tests: §39.3 all eight masks, masked-input invariance test, strict temporal dropout removes derived features,
historical evidence never fresh.
Experiments: E12 F2 + modality dropout, E13 F2 + reliability + dropout; missing-modality matrix (§33); corruption
benchmark (§34).
RQ8, RQ9.
Gate: strict masked-input invariance and missing-modality tests pass.

## M5: HMM integration (spec 10 §20–23, 11 §28.1–28.3, 12 §29 Stage 3A/3B, 13 §32.4)
Deliverables: CT generator Q(c) with forward-only stages, regime switching and failure from the last stage; matrix
exponential over exposure intervals (piecewise conditions); initial distribution; neural evidence potentials and
optional diagonal/shared Gaussian emissions; fresh-evidence tempering ω; log-space filtering; survival conditioning
(event probability before conditioning); prediction-only propagation; marginals and entropy; 12-component lognormal
mixture and single-distribution baseline; posterior-only head (optional); first passage (survival, CDF, expectation
by linear solve, quantiles, future-condition assumption documented); event and censoring likelihoods.
Tests: §39.7 HMM tests including prefix invariance, §39.8 first-passage tests including the simulated CTMC check.
Experiments: E21 no-HMM head, E22 existing HMM, E23 robust fused observation + CT-HMM, E24 + tempered evidence,
E25 + neural mixture, E26 + first passage, E27 one vs three regimes, E28 optional physical consistency.
RQ13, RQ14, RQ15.
Gate: HMM numerical and causality tests pass.

## M6: VLT optimization (spec 11 §24–26, 12 §29 Stage 2, 13 §32.3)
Deliverables: unimodal and fused auxiliary heads, masked branch losses, EMA confidences, AGE on adapter parameter
groups with the temporal adapter as reference (order of §25.6, edge cases of §25.5, logged norms), CCL with
reliability/availability weights, stage-specific freezing (requires_grad, optimizer exclusion, eval mode, parameter
unchanged checks), optimization diagnostics.
Tests: §39.5 AGE tests, §39.6 CCL items.
Experiments: E15 none, E16 AGE, E17 CCL, E18 AGE + CCL (factorial), E19 + distillation, E20 optional posterior
consistency.
RQ10, RQ11.
Gate: valid gradients and masked consistency under all availability conditions.

## M7: Optional temporal enhancements (spec 06 §11–12, 13 §32.1)
Deliverables: time-domain statistics (8 per channel), FFT features in Hz with justified bands (8 per channel),
cross-channel correlation and RMS ratio, statistics adapter to 16, causal history features (difference, rolling mean
w ∈ {3,5}, EWMA), timestamp/exposure encodings (none, raw/log, Fourier R = 4, Time2Vec), Time-aware MoE (E = 4,
k = 2; ablation E = 6, k = 3) with differentiable balance loss and diagnostics.
Tests: §39.4 MoE tests; leakage tests for every feature (causal, masked under temporal dropout).
Experiments: E04 + statistics, E05 + FFT, E06 + causal history, E07 + Time-MoE.
RQ3, RQ4.
Gate: validated leakage-free implementation and controlled development ablations.

## M8: Advanced robustness and fine-tuning (spec 11 §27, 07 §13.2 and §14.3, 12 §29 Stage 4, 13 §32.5)
Requires the user's invariant change (REPO_RECONCILIATION conflict 3).
Deliverables: full-to-partial distillation (detached teacher, optional EMA teacher), optional state consistency,
selective unfreezing one encoder at a time with the §29 Stage 4 learning-rate table, Qwen LoRA (r = 4).
Tests: §39.6 distillation items; frozen-parameter checks; no degradation of masking, causality and checkpoint
invariants.
Experiments: E29 frozen, E30 temporal unfreeze, E31 DINOv2 last block, E32 Qwen LoRA, E33 best combination.
RQ12.
Gate: no degradation of critical masking, causality or checkpoint invariants.

## M9: Final research evaluation (spec 13 §33–36, 15 §41–45)
Deliverables: nested grouped evaluation of the selected configuration(s) (outer test read once per selected
configuration, never for selection), optional leave-one-tool-out, per-tool predictions, modality robustness matrix,
corruption and outage benchmark, HMM diagnostics, calibration, component ablations, the 20 required figures,
parameter counts and costs, reproducible report with exact commands, assumptions and limitations, final
recommendation, every RQ linked to its controlled experiment.
Tests: §39.9 end-to-end tests.
RQ16 and the answers to RQ1–RQ15.

---

## Experiment register (spec §32; keep A0/A1/A1r/A2 definitions unchanged; new ids never overwrite)
| Id | Comparison | Milestone | RQ |
|---|---|---|---|
| E01–E03 | Mantis; PatchTST; + cross-channel | M2 | RQ1, RQ2 |
| E04–E07 | + statistics; + FFT; + causal history; + Time-MoE | M7 | RQ3, RQ4 |
| E08–E14 | F0; F1; F2; + reliability/freshness; + modality dropout; + both; F3 | M3, M4 | RQ6–RQ8 |
| E15–E20 | none; AGE; CCL; AGE + CCL; + distillation; posterior consistency | M6, M8 | RQ10–RQ12 |
| E21–E28 | no HMM; existing HMM; robust CT-HMM; tempered evidence; mixture; first passage; 1 vs 3 regimes; physical consistency | M5 | RQ13–RQ15 |
| E29–E33 | frozen; temporal unfreeze; DINOv2 last block; Qwen LoRA; best combination | M8 | RQ12, RQ5 context |
RQ5 (do images and text help beyond time series; text = simulated maintenance logs, so RQ5 is answered for images
on real data and for text only as a pipeline/robustness test) and RQ9 (structured outage training) are answered from the M3/M4
comparisons and the §33 matrix; RQ16 from the M9 unseen-tool evaluation.

## Status log
- 2026-12-06 M1: audit `evaluated` (docs/vlt-hmm/AUDIT.md, run IT-010-smoke-d765cbd-1206-170512); dataset manifest `evaluated`; HMM architecture verified; grouped splits verified (WP01 release); WP09 baseline reproduced (IT-000, IT-002 replay bit-identical); §39.1 integrity items `tested` (existing tests + job checks); §7.5 text audit done. Gate: PASSED (no unresolved critical integrity issue). Next: M1b.
- 2026-12-06 M1b: generator `tested` (wp10.text.logs, maintlog-1; §46.6 tests pass, runs IT-011/IT-012); logs for 10 tools × K-full/K-noforce/K-null (535 entries each); Qwen pooled embeddings `implemented` (IT-013); §46.5 diagnostics `evaluated` (IT-014: K-noforce text-only 1000 s vs constant 993 s, elapsed 1063 s, exposure ridge 947 s; final-inspection AUC 0.58 vs exposure 0.90; R² K→force < 0). Sample: docs/vlt-hmm/LOG_SAMPLE.md. Gate: PASSED. Deferred to M3, where a model first consumes K: Qwen state vectors for the 4 semantic queries (§14.2), segment-level replay inside the training replay (helper `logs.text(drop=...)` exists), freeze coverage of wp10 and the K-shuffled control.
- 2026-12-06 M2: T1 multivariate PatchTST `implemented`, `tested` (§39.2 shape, mask, padding, NaN, bitwise prefix-invariance tests), `trained`, `evaluated` (IT-015–IT-018; valid proxy IT-018-proxy-f5d807e-1206-210902): A1t1 1029.3 s, A1t1nc 1047.5 s vs A1 (frozen Mantis) 1004.9 s on inner OOF (MDE 105.6 s). RQ1: no improvement; RQ2 (cross-channel): −18 s, within noise, not supported. Mantis stays the default temporal encoder. Next: T0x (Mantis + cross-channel attention).
