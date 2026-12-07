# Repository reconciliation (spec assumptions vs taanakoum/HMM-model at commit f399397, protocol v6)

Verified from the repository files on 2026-12-06 (configs/wp09.json, configs/encoders.json, PIPELINE.md,
wp03/model.py). Everything here must be re-verified in the Milestone 1 audit against the actual data on Ruche.
Append new findings at the end; never rewrite earlier entries.

## Verified facts
| Spec assumption (§2) | Repository | Status |
|---|---|---|
| Ten physical tools, NONASTREDA | Nonastreda tools T1–T10; MATWI is a second dataset, never pooled | consistent (count of observations, ~512, to verify) |
| Multivariate force | 3 force axes; Mantis-8M tokens 3 × 4 × 256 plus 60 causal force descriptors | consistent; check Mantis's channel handling (§9 T0) |
| Mantis-8M temporal encoder | paris-noah/Mantis-8M at a pinned revision, frozen, features cached by `wp09.extract` | consistent |
| DINOv2 visual encoder | facebook/dinov2-small (hidden 384), frozen; cached as 9 tokens × 384 per photo | spec wants CLS + 4×4 pooled grid = 17 tokens: needs new extraction |
| Qwen3 text encoder | Qwen/Qwen3-Embedding-0.6B (hidden 1024), frozen; cached as one pooled 1024 vector | spec wants token-level states (4 semantic queries, §14.2): needs new extraction from the same checkpoint |
| Common dimension 64 | 64-d adapter tokens: force 16, image 9, text 1 | consistent dimension, different token budgets (spec: 16 / 17 / 4) |
| F0 / F1 fusion | F0 gate, F1 bottleneck cross-attention (interaction needs 2 fresh sources) | consistent; preserve both (E08, E09) |
| 4 degradation stages, 3 regimes, 1 absorbing state | `FactorialHMM`: 4 forward-only stages + absorbing failure; regimes = 1 for A0/A1/A1r, 3 for A2 | partially: K_S = 13 only in A2 |
| Continuous-time factorial HMM | float64 log-domain filtering on true cutting-time intervals | consistent |
| Neural + first-passage RUL | lognormal mixture head + first-passage forecast (`wp06.model`) | consistent |
| A0, A1, A2 experiments | A0, A1, A1r (embedding references), A2, A1c (MATWI only) | more than assumed; preserve all |
| Grouped nested CV | locked release: 5 outer folds × 2 test tools, 4 inner rotations, monitor tool by sha256 order | consistent with §6.2 |
| HMM observation input z^F (64-d) | whitened 16-d PCA observation map fitted on fit tools, plus causal history of latest summaries | differs: §21.1 observation net on [z^F; h_cond] is a new variant |
| Training stages | WP09 phases: fusion (50) → hmm (100) → expert (50) → joint (30) epochs, AdamW, clip 1, 2 tools/update, monitor early stopping (patience 10) | differs from §29 stages 1–4; keep WP09 as the baseline (Stage 0) |
| Modality dropout / outages | `wp05.replay.training_view`: deterministic permanent/block/packet outages, ramped over 5 epochs; evaluation suites of 16 (inner) and 88 (refit) views | partially: §18.4 subset distribution and §18.5 outage lengths are new; existing evaluation suites stay fixed |
| Metrics | equal-tool MAE (primary), RMSE = sqrt(mean tool MSE), coverage, NLL, controls (constant, elapsed life, ridge), outage views, paired tool bootstraps (`wp09.score`, protected) | add CRPS, observation-weighted RMSE, R², corruption benchmark in a NEW evaluation module; never edit wp09/score.py |

## Conflicts and their resolution (decided 2026-12-06; details in spec 16 §46 and spec 17 §47)
| # | Conflict | Resolution | Remaining action |
|---|---|---|---|
| 1 | Nonastreda report text is derived from the force window (violates §3.7) | Text modality K = synthetic maintenance logs, partly independent of force, every sentence source-tagged; force-derived sentences withdrawn with force; controls K-noforce, K-shuffled, K-null; labelled simulated (§46) | implement and audit the generator (M1b); DECISIONS.md entry |
| 2 | No operating conditions on Nonastreda | Keep the explicit unknown-condition representation; FiLM identity-initialized; router uses the unknown embedding; condition effects expected null on Nonastreda and evaluated on MATWI later (§47.7) | none |
| 3 | Frozen-encoder invariant vs PatchTST / Stage 4 / LoRA | Frozen pinned encoders stay default and baseline; PatchTST trained per fit on fit tools; fine-tuning and LoRA only as M8 ablations (§47.9) | **user edits `project.invariants` in rca.config.json with the §47.9 text** |
| 4 | Pooled image/text caches | Keep pooled caches as baselines; re-extract DINOv2 CLS + 4×4 (17 tokens) and Qwen token states from the same pinned checkpoints for VLT variants (§47.5) | extraction runs on Ruche (extraction-sensitive) |
| 5 | Evaluation code is protected | New metrics and benchmarks in `wp10/evaluation`; existing suites map onto the §33 matrix; scoring untouched (§47.6, §47.8) | DECISIONS.md entry before first use |
| 6 | Compute of nested multi-stage training | Proxy screening per experiment block, full nested protocol only for block winners (§47.10.7) | user confirms GPU budget in rca.config.json |
| 7 | RCA tooling knows only WP09 | WP10 writes the WP09 fit-record contract, so metrics, compare, leakage probe and monitor work unchanged; a `wp10.train` entry point mirrors `wp09.train` (§47.1) | **user adds `wp10/**` to guarded globs and allows a stage.py mode for wp10 (tools/rca is protected)** |
| 8 | K_S = 13 assumed | K_S = 4·K_O + 1 with K_O ∈ {1, 3}; all dimensions from config (§47.4) | none |
| 9 | §29 stages vs WP09 phases; early stopping on inner validation | Stages mapped onto phases (temporal, fusion, hmm, expert+joint, finetune); early stopping on the monitor tool, inner validation reserved for OOF and selection (§47.2–47.3) | none |

## Findings (append-only, dated)

### 2026-12-06 — Milestone 1 audit (IT-010, run IT-010-smoke-d765cbd-1206-170512; details in AUDIT.md)
- Observations: 512 raw records (MAT rows); 313 pass-end events (234 with force, 79 copied/quarantined) and 303 inspection photos after the endpoint rule. The spec's "about 512" counts raw records, not lifecycle events.
- Force: 3 axes; units and sampling rate are not stored in the data (no time vector). 1000 Hz is a code assumption; at that rate passes last about 98 s (T9 about 83 s, T10 about 123 s).
- Mantis-8M encodes each axis independently (`wp04/encoders.py:149`), so T0x (§47.5 cross-channel attention on the Mantis embeddings) applies.
- Images: only `tool/` photos are used; `chip/` and `work/` (512 each in the full download) are never read. Resolutions are 1550×500, 3100×1000 and 1550×550. All photos carry EXIF DateTime, which the pipeline does not use.
- Conflict 1 confirmed by the job: all report phrases (9 distinct) are recomputed exactly from the force log-RMS descriptor. Leak-free under §7.5 but not independent. Resolution unchanged (§46).
- Conditions: none known for any tool (conflict 2 unchanged).
- Targets: time to the first `dulled` photo label in cutting seconds; all 10 endpoints exact. `labels_reg.csv` (wear measurements) is unused and stays forbidden as input.
- Compute jobs use `$WORKDIR/p14_data` (release inputs only); the full download is in `$WORKDIR/rul_data` (`slurm/env.sh:20-22`).
- Conflicts 3, 6, 7 answered by the user (Q-009, Q-011, Q-010: option A each). rca.config.json is hook-protected, so the user applies them with `notes/vlt_apply_user_decisions.py`.
- WP09 baseline reproduced: IT-000 full run (115 fits) plus a bit-identical IT-002 replay.
