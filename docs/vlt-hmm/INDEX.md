# VLT-HMM program: index for Claude Code

The master specification is in `spec/` (files 00–15 verbatim, split by topic, nothing removed) plus two binding
addenda decided on 2026-12-06: **16 (§46, synthetic maintenance logs as the text modality)** and **17 (§47,
harmonization with the existing WP09 implementation)**. Where an addendum and an earlier section disagree, the
addendum wins; each addendum item names what it overrides. This index tells you which
file to read for which task. Read `REPO_RECONCILIATION.md` before any spec file: it records where the spec's
assumptions differ from the repository and which questions the user must answer first.

## Reading rules
- Start of the program: read every spec file once (00 to 17; 17 right after 00), then `REPO_RECONCILIATION.md` and `MILESTONES.md`.
- Each later task: re-read the spec files listed for that milestone in `MILESTONES.md` before writing code, and
  `14-software-config-tests.md` §39 for the tests the milestone must pass.
- The spec is authoritative for intent, numbers and rules. The repository and the actual data win on facts (spec §2,
  §44). A discrepancy is documented in `REPO_RECONCILIATION.md` (append-only section "Findings") and, if it changes
  the plan, raised with the user (`ledger.py ask add`).

## File map
| File | Spec sections | Read when |
|---|---|---|
| spec/00-role-and-objective.md | Title, §1 role and 10 objectives | always first |
| spec/01-repository-and-data-audit.md | §2 mandatory audit, working assumptions | Milestone 1 |
| spec/02-relationship-to-vlt.md | §3 reproduced VLT mechanisms (TA-MoE, branches, time-centric fusion, AGE, CCL, multi-stage) and mandatory deviations | before any VLT component; when writing docs (reproduced vs new) |
| spec/03-notation-and-time-scales.md | §4 notation and dimensions, §5 two temporal scales | before writing any module interface |
| spec/04-splits-and-leakage.md | §6 dev split, nested grouped CV, LOTO, leakage safeguards | Milestone 1; every training script |
| spec/05-preprocessing-and-batches.md | §7 normalization, masks, causal as-of alignment, fresh vs historical, text leakage, static metadata; §8 batch fields, packing | Milestones 1, 2, 4 |
| spec/06-temporal-encoders-moe-features.md | §9 T0/T1/T2 contract, §10 multivariate PatchTST (patching, embeddings, attention, cross-channel, pooling), §11 Time-aware MoE, §12 causal statistical/FFT/cross-channel/history/time features | Milestones 2, 7 |
| spec/07-vision-text-adapters-conditions.md | §13 DINOv2, §14 Qwen text, §15 adapters and token budget, §16 FiLM conditioning | Milestones 3, 8 |
| spec/08-missing-modality-and-robustness.md | §17 missing tokens, quality, freshness, reliability; §18 feature/token/modality dropout, subset sampling, outages, all-absent | Milestone 4 |
| spec/09-fusion-f2-f3.md | §19 F2 (modality attention + time-centric attention + fallback query), F3, diagnostics | Milestone 3 |
| spec/10-hmm-and-probabilistic-rul.md | §20 states and CT generator, §21 observation model, §22 causal filtering, §23 neural mixture, prediction-only, first passage | Milestone 5 |
| spec/11-heads-age-ccl-distillation-objective.md | §24 auxiliary heads, §25 AGE, §26 CCL, §27 distillation, §28 full objective and weights | Milestones 6, 8 |
| spec/12-training-stages-loop-overfitting.md | §29 stages 0, 1, 1A, 2, 3A, 3B, 4 and freezing rules; §30 loop pseudocode; §31 overfitting prevention, parameter budget | every training milestone |
| spec/13-experiments-evaluation-metrics-figures.md | §32 experiments E01–E33, §33 missing-modality evaluation, §34 corruption benchmark, §35 metrics and statistics, §36 figures | Milestones 2–9 (each experiment), 9 |
| spec/14-software-config-tests.md | §37 suggested layout, §38 reference configuration, §39 mandatory tests | every milestone |
| spec/15-milestones-deliverables-questions-rules.md | §40 milestone order and gates, §41 deliverables, §42 RQ1–RQ16, §43 first complete model, §44 non-negotiable rules, §45 success criterion | always (rules), Milestone 9 |
| spec/16-addendum-synthetic-maintenance-logs.md | §46 synthetic maintenance logs: segments and tags, leakage rules, generation, replay semantics, controls K-full/K-noforce/K-v/K-shuffled/K-null, tests, registration | before anything touching text (M1b, M3, M4) |
| spec/17-addendum-harmonization.md | §47 package/config/records, splits and early stopping, stages mapped to WP09 phases, K_S = 4·K_O + 1, encoders/tokens, robustness curriculum vs fixed suites, observation model and unknown conditions, metrics, invariant amendment, improvements | always, right after 00 |
| ../../reference/maintenance_logs.py (+ tests) | tested reference generator for §46 | M1b |

## Clarifications of the spec text (do not change the spec; apply these readings; §47 formalizes items 2, 4, 5)
1. §11.2 writes the router input as `[u_n; v_stats; n_cond]`: `n_cond` is the condition embedding `h_cond` (16-d).
2. §4 lists K_S = 13 "initially": that is the three-regime case (A2). The repository's A0/A1/A1r use one regime
   (K_S = 5). Keep both; E27 compares them.
3. §14 illustrates Qwen3-0.6B (a language model). The repository uses Qwen3-Embedding-0.6B (hidden size 1024,
   sentence-embedding pooling). Read hidden size, pooling and token outputs from the pinned checkpoint config.
4. §6.1's 7/1/2 debugging split is for debugging only. The locked WP01 release already defines 5 outer folds of
   2 test tools and 4 inner rotations: use those for every reported number (§6.2).
5. §37 is a suggested layout. The repository is organized by work packages (wp01–wp09). Put VLT-HMM code in a new
   package (proposed `wp10/`) with the same responsibilities, and reuse existing modules instead of duplicating them.
6. "Stage 1A" is optional self-supervised pretraining on training tools only (§29).
7. Loss weights appear twice: §28.6 (proposed initial values, `L_distill` 0.05) and §38 (reference configuration,
   `modality_distillation: 0.00`). §38 is the starting configuration; §28.6 is the value to test when distillation
   is enabled (E19).
