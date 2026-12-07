# Code map notes (agent-maintained; merged into CODEMAP.md by tools/rca/codemap.py)

One `## <module.dotted.name>` section per module: role, inputs/outputs, config keys, invariants, pitfalls, RCA classes.
Facts only, with line numbers valid at the bootstrap commit (re-check after edits). "(docstring-level)" = role taken from
the module docstring and CODEMAP, body not audited. Update the sections of every module you change.

## _overview
Meaning of the pipeline: PIPELINE.md. Protocol: configs/wp09.json (read at import as `P` by wp09.train L30-31,
wp09.jobs, wp09.score, wp09.recompute, wp09.fewshot, wp09.paths, wp09.pack_data; hashed by wp09.freeze). Current scope:
`run_datasets=["nonastreda"]`, `seal_test=false`, seed 0, archs A0/A1/A1r/A2 (+A1c MATWI only), 5 outer folds x (4 inner + refit).

Data flow for one fit (module chain):
1. wp01 (locked release, never edited): acquire -> build -> lifecycle (events, tails, RUL targets, `endpoint_s`), splits
   (outer 5 folds by sha256 order `order[i::5]`; inner 4 rotations over the 8 training tools: validation=2 tools).
   artifacts/wp01/releases/<sha>/{ds}/folds.json, {clock}/inputs.json, targets.json (labels: `landmarks`, `tails`).
2. Descriptors: wp02.data.cache_dataset/load_series -> `Series` (ids, operation, tau, absolute[n,3,8], joint[n,12],
   image, context[6]); wp02.features.physical_features (8 per axis + 12 joint = 36 absolute) and the causal
   prefix-relative replay (-> 60 values). Extracted for ALL tools of both folds label-free by wp09.extract/paths.
3. Frozen encoders (wp04.encoders; configs/wp04.json, encoders.json pins): Mantis-8M force tokens (3 axes x 4 bins x 256,
   trailing 8.192 s), DINOv2-S image tokens (9 x 384), Qwen3-Embedding text (1 x 1024; text = per-axis force-RMS band
   sentence from wp06.multimodal_features.report_text, i.e. NOT an independent sensor). Caches under artifacts/wp09-*
   (wp09.paths rebinds the locked loaders). Measured quality (5 fractions/modality; wp05.quality, wp07_repair.features).
4. Events: wp07_repair.inputs.events_for -> wp06.train_multimodal_history.multimodal_events: pass-end events carry
   force (+report), inspection events carry the photo with query=False (forecasts are issued at pass ends only).
5. Causal replay + outage views: wp05.replay.replay/training_view/View; SUBSETS F,I,T,FI,FT,IT,FIT; wp05.pilot.suites
   (16 small / 88 large views) and criterion (monitor score); wp05.batch.pack builds tensors (+ wp02.features.replay for
   the prefix-relative descriptors, rebuilt inside each view).
6. Adapters: wp04.adapters.CoordinateScale (fold-local, fit tools only) + TokenAdapters (64-d tokens: force 16, image 9,
   text 1); A1r adds relative tokens (wp09.reference).
7. Fusion: wp05.fusion.Fusion F0 (softmax gate) / F1 (+4-query bottleneck cross-attention, rarely fires on Nonastreda);
   outputs h (64-d), causal history chi, status context, direct lognormal head, aux heads.
8. Observation map: wp05.observation.fit_map (whitened 16-d weighted PCA of fresh h over the 16 small-suite views of the
   fit tools) / project.
9. Factorial CT-HMM: wp03.model.FactorialHMM (4 forward-only stages x K_O regimes + absorbing failure; K_O=1 for
   A0/A1/A1r, 3 for A2), wp03.core (log-domain float64 filtering over true cutting-time gaps, endpoint tail factors).
10. Heads: wp06.model.Integrated (trunk 139->64 + 4 lognormal expert heads over the filtered stage posterior = neural
    mixture; first passage = Σγ·solve(-T,1) from the generator with conditions held fixed); objective (hmm: obs NLL +
    exact endpoint + 1e-4 reg; expert: mixture NLL + 0.1 Huber; joint = sum); quantiles; passage_summary.
11. Training: wp09.train.fit_and_forecast phases fusion(50) -> hmm(100) -> expert(50) -> joint(30 ceiling), AdamW per phase
    with 5% warmup + cosine over the CEILING, clip 1, 2 tools/update, patience-10 early stopping on one monitor tool's
    outage-suite criterion with best-state restore (inner roles); refit = median of the 4 inner best epochs per phase.
    Orchestration wp09.jobs (plan, run_element, LPT packing, one process per fit); slurm/*.sbatch; fits skipped when
    their result carries the current freeze (wp09.freeze hashes ALL code + protocol + caches).
12. Calibration/selection: wp09.train.calibration (interval scale + 5-min warning thresholds from the 4 inner OOF
    natural-view forecasts), wp09.score.inner_selection (lowest equal-tool inner OOF MAE per fold), bag (wp09.ensemble).
13. Scoring (PROTECTED): wp09.score / wp09.recompute; run health: wp09.diagnose; re-evaluation without refit: wp09.reforecast.
14. RCA tooling: tools/rca (ledger, stage, monitor, compare, metrics, guard_tests, leakage_probe, codemap, publish, prune).

Packages: wp01 data release; wp02 descriptors/series/controls (ridge probes used as controls); wp03 CTMC core; wp04 encoders +
adapters; wp05 replay/fusion/observation/pilot suites; wp06 integrated model + development-era scripts (only
wp06.model is on the WP09 path); wp07 + wp07_repair development evaluation (on the WP09 path: wp07_repair.inputs,
.warning; wp07_repair.train is the ancestor of wp09.train); wp09 final protocol.

Disagreements between code and PIPELINE.md (checked against the code; PIPELINE otherwise matches, incl. 16/88 views, K_O,
ceilings, LRs, clip, weight decay, calibration grid, 384 A1r parameters):
 D1. PIPELINE §3.4 says each phase stops on "the monitor tool scored on 16 outage views" as if one criterion. Code:
     the criterion differs by phase (wp09.train.monitor_score L421-439): fusion = direct-head MAE, hmm = obs+endpoint
     NLL `objective(...)[1]` (NOT an RUL error), expert/joint = mean-forecast MAE. Averaged by wp05.pilot.criterion.
 D2. PIPELINE §3.4 loss table omits: fusion phase aux unimodal loss weight 0.2 (wp05.fusion.losses L364), hmm-phase
     regulariser 1e-4*mean(log sigma^2) (wp06.model.objective L277), expert Huber weight 0.1.
 D3. PIPELINE §3.4 "best epoch's weights are restored" — for expert and joint the restore is among that phase's own
     epochs only (best initialised to +inf, train.py L453, L484-485): the joint phase can never revert to the end-of-expert
     state even if joint training hurts the monitor.
 D4. PIPELINE §3.4 "same learning-rate schedule" for refit: cosine spans ceiling*steps_per_epoch (train.py L450, L154),
     so a phase that ends at epoch e<ceiling never anneals; the refit has 4 updates/epoch (8 tools) vs 3 in inner fits
     (acknowledged in PIPELINE §6, but the non-annealing is not).
 D5. PIPELINE §3.5 "averaged over tools" interval coverage and "warning thresholds on inner OOF": thresholds use only
     OOF tools that contain both classes (y<=300 and y>300) (train.py L695); scale search is capped at 3.0 and then
     silently uses 3.0 (`interval_scale_capped` flag, L698).
 D6. PIPELINE §2 says conditions (speed/feed/depth/material) form a 16-d context; for Nonastreda they are all
     unknown (wp02.data.contexts L64 -> NaN,NaN,NaN,0,0,1), so the HMM rate nets receive a constant context: rates depend
     on the stage embedding only (wp03.model generator L141-172). Documented in PIPELINE but its §3.3 "rates depend on
     the 16-d operating context" is vacuous for this run.
 D7. PIPELINE §3.3 F1 "interaction"; code conditions the F1 block on `b["interaction"] & fresh>=2` (fusion L232) and
     replay requires 2 distinct roots (replay L186): matches; but PIPELINE §7.1 "fires only in delay views" is a
     consequence of event structure, not enforced by code (unverified here).
 D8. PIPELINE §7.2 parameter counts were not recomputed (no model construction on the login node): unverified.
 D9. configs/wp09.json `phase_ceilings.hmm=100` + `hmm_lr_deviation` (HMM lr 1e-3 vs contract 1e-4): protocol deviation
     recorded in config and PIPELINE §7; code reads it from P["learning_rates"]["hmm"] (train.py L565).

## scripts.wp09_gate
(docstring-level) Mechanical WP09 entry gate (reads no targets/scores); reads configs/wp09-freeze.json and the release.json.
Relates to: INFRASTRUCTURE.

## slurm
Scripts (no python modules): `slurm/env.sh` (conda p14 env, P14_DATA fallback to RUL-Fuse copy, HF offline on compute nodes),
`run_all.sh` (dependency chain unittest -> extract -> freeze -> plan -> array -> collect), `wp09.sbatch` (cpu_med, 8 cpus,
3 h), `wp09_gpu.sbatch` (gpua100, 1 GPU, 8 CPUs, 4 h, P14_DEVICE=cuda, WORKERS=8 fits per GPU, P14_THREADS=1),
`submit_wp09.sh` (resubmit missing), `collect_wp09.sh` (completeness + diagnose + ensemble check), `cpu.sbatch`
(cpu_short, 1 h), `gpu_check.sbatch` (gpu_test 30 min), `status.sh` (read-only), scripts/pack_for_ruche.ps1 (laptop packing).
Pitfalls: 4 h wall limit with 8 fits/GPU: a hard cap on run length (fits resume only for finished roles); inner and refit of
one config must use the same device (train.py L659-661); `--export=NONE` jobs need env.sh. RCA runs go through
tools/rca/rca_fits.sbatch via stage.py only. Classes: INFRASTRUCTURE.

## wp01
(docstring-level) Package marker: versioned lifecycle preparation (locked release). Do not edit.

## wp01.acquire
(docstring-level) Verifies acquisition sources by checksum, indexes native records (Nonastreda MAT, MATWI CSV) independent of
labels; helpers `sha` L45, `write_json` L21 used by almost every module (artifact identity). Inputs: raw data root
($P14_DATA). Outputs artifacts/wp01/acquisitions. Invariant: release immutable. Pitfall: the sha checks are the only guard
against silent raw-data change (INFRASTRUCTURE, DATA_LIMITS).

## wp01.build
Builds content-addressed release: `prepare_events` L44 (inputs vs targets on distinct routes), `physical_context` L62
(MATWI sets.csv speed/feed/depth/material; unknown -> None; Nonastreda has none), `build` L85. Outputs per-dataset
folds.json, {clock}/inputs.json, targets.json. Invariant: label-independent folds, supervision isolated from inputs.
Pitfall: Nonastreda context is entirely unknown, so no operating condition can condition the HMM. Classes: DATA_LIMITS, SPLIT_CV.

## wp01.lifecycle
`assemble` L60: converts integer-ns exposure to seconds once, RUL = endpoint_ns - tau, `rul_valid` only for pass-end events
with rul > 0; writes the `tail` record (endpoint_s, endpoint_gap_s = endpoint - last prior event). `assign_sources` L139
quarantines cross-unit copies; `nonastreda` L162 (gap-aware active-time clock; 134 copied recordings keep exposure but no
force), `matwi` L289 (end of recording = proxy endpoint). Invariants: causal order, no event after endpoint. Pitfalls: copied
files give endpoint error up to 35 s (PIPELINE §6); the endpoint event itself (first dulled inspection) sits at tau=endpoint.
Classes: DATA_LIMITS, PIPELINE_BUG (clock).

## wp01.spectra
(docstring-level) Predeclared physical-band audit using each split's source recordings. Used only at build. Classes: DATA_LIMITS.

## wp01.splits
`partitions` L6 (sha256-salted order, `order[i::count]`) and `splits` L14: 5 outer folds, 4 inner rotations (train/validation)
inside each fold's training tools. Nonastreda: 8 train / 2 test; inner validation = 2 tools, so 4 rotations cover all 8 tools
once. Invariant: tool-level, label-independent. Pitfall: with 10 tools every metric rests on 10 lifetimes; strided assignment
fixes which tools pair up in a fold (no repeats/seeds). Classes: SPLIT_CV, DATA_LIMITS.

## wp02
(docstring-level) Package marker: CPU physical-feature and grouped probe pilot.

## wp02.controls
(docstring-level) Synthetic offset/no-shift/changing-slope controls using the production probe. Tests: tests.test_wp02. Classes: PREPROCESSING.

## wp02.data
`Release` L24 (reads artifacts/wp01 CURRENT release), `Series` L39 (per-tool arrays), `contexts` L64 (speed/feed/depth NaN when
unknown + CK45/RVS304/unknown flags), `cache_dataset` L71, `load_series` L158 (cache npz verified by sha in
wp09.train.load_outer L117). Config: configs/wp02.json. Output: wp09-descriptors/<ds>/<tool>.npz. Invariant: label-free.
Pitfall: `roi_summary` default crop (0,.3h,w,.85h) hard-coded for images without ROI. Classes: PREPROCESSING.

## wp02.features
`physical_features` L6: per axis arcsinh(mean), log rms, log sd, log p95, crest, skew, excess kurtosis (arcsinh), derivative
RMS/sd, plus 3 correlations, 3 log RMS ratios, 3 spectral entropies, 3 >=150 Hz fractions (Welch, 0-500 Hz band); needs >=32
samples, does not bridge gaps. `fallback_reference` L70 (tool-balanced weighted median of early ops over FIT tools only), `replay` L91
(per-event reference = median of the tool's EARLIER readings at operations <= 4, fallback until one exists; value =
[current, current - base] per axis + joint; mode flags fallback/prefix/frozen). Invariant: current event never in its own
reference. Pitfall: reference mode `2 if op>4` flag vs `history` tied to ops<=4 only. Classes: PREPROCESSING, ENCODING.
Tests: tests.test_wp02.PhysicalTests.

## wp02.probes
`design` L10 (arms context_only/usage_*/force_*), `Scaler.fit` L53 (equal-tool moments), `fit_probe` L90 (ridge, penalty
0.1; used by wp09.score.baselines as the three ridge controls `usage_context`, `usage_abs`, `usage_rel`), `support_bias` L131.
Controls only; they include elapsed tau/100 as a feature, so they can beat elapsed life only via descriptors. Classes: MODEL
(controls), DATA_LIMITS.

## wp02.run
(docstring-level, 600 lines) WP02 source-only pilot with candidate probe models and paired deltas; no outer-test entry point.
Not on the WP09 path. Classes: DATA_LIMITS.

## wp03
(docstring-level) Package marker: CTMC numerical core (seconds on public interfaces).

## wp03.core
`TIME_SCALE=100` L8 (internal unit = 100 s), `log_kernel` L29 (log-semiring matrix exponential by doubling, stiffness-aware),
`filter_sequence` L136 (log-domain forward filter in float64; padded intervals not evaluated; empty evidence must have unit
emission; an impossible observation raises), `smooth` L198, `tail_factor` L222 (exact endpoint density / interval mass /
right-censor survival), `endpoint_likelihood` L247. Invariants: forward-only generator + absorbing state checked by
`check_generator` L98. Pitfall: loops over events in python (speed); a raise on impossible observation stops the fit.
Tests: tests.test_wp03. Classes: MODEL, ARCHITECTURE.

## wp03.model
FactorialHMM (L95): states = 4 stages x K_O regimes (+ failure); `advance` buffer moves stage d -> d+1 at the same regime
(L108); regime switching only inside a stage (L109); rate nets (L116-127) initialised to mean-life rate `4*100/life_s` and
operating rate 0.05, softplus + 1e-6 floor (L161); `generator` L141; emission (L129): Gaussian with mu, sigma=0.05+9.95*sigmoid
(L182) from [stage emb, regime emb, 191-d context packet]; prior 0.97 on stage 0 (L134). `CoreConfig` L14 default 5
degradation states (=4 stages). `Packet.context` L69 builds the emission context from history chi_pre, conditions, status,
quality, ages, availability, fresh flags, object count. `forward` L184: log_b only at events with fresh evidence;
`reg = mean(log sigma^2)`.
Invariants: forward-only stages, absorbing failure (do not change without the user). Pitfalls: (a) for Nonastreda the
context conditions are constant, so rates are function of stage only; (b) emission mean may depend on `chi_pre` (previous-event
history summaries incl. earlier z) so the emission can be predicted without the latent state (shortcut; observation
likelihood then rewards the context path, not stage separation); (c) sigma floor 0.05 on whitened coordinates.
Classes: MODEL, ARCHITECTURE, FUSION.

## wp03.passage
(docstring-level) Exact first passage for scheduled conditions in seconds (`first_passage` L79, `scheduled_forecast` L42,
`_tail_mean` L19). Used by tests only; the WP09 path uses wp06.model.passage_mean (linear solve with constant generator) and
`passage_summary`. Classes: MODEL.

## wp03.pilot
(docstring-level) Synthetic CPU-only learning controls for the CTMC (`simulate` L23, `fit` L159); config configs/wp03.json.
Not on the WP09 path. Classes: MODEL.

## wp04
(docstring-level) Package marker: frozen sensor encoders and their feature contracts.

## wp04.adapters
`CoordinateScale` L7 (mean/sd from fit-scope tools only, tool-balanced; `fit` L22; sd clamp 1e-4 at L47; `forward` L50
returns 0 where unknown; fit_scope saved in extra state; audited by tools/rca/leakage_probe.py), `TokenAdapters` L65: force
256->Linear->LayerNorm(64) + type/axis/bin embeddings (12 tokens) + 3 axis-descriptor tokens (35->64 from 16 values/axis incl.
reference) + 1 cross token (24->64), then a TransformerEncoderLayer `mix`; image 384->64 (+spatial emb, residual FFN), text
1024->64 (+ residual FFN). Missing tokens masked, never attended.
Invariants: scaling fit on fit tools only; missing content has no influence (tests.unit.test_missing_modality_fusion).
Pitfalls: absolute tokens are not clipped (a feature with training sd near the 1e-4 floor gives huge z on a new tool; only
A1r clips its relative tokens at +-10); text projection has 1024*64 weights for ~150 training events (overfit risk). Classes:
ADAPTATION, ENCODING, OVERFITTING, PREPROCESSING. Tests: tests.test_wp04.EncoderContracts.test_tool_balanced_fold_scales_and_masks.

## wp04.cache
(docstring-level) Atomic content-addressed cache for unfitted encoder outputs (`store` L63/`load` L91; `key` L11). Classes: INFRASTRUCTURE.

## wp04.encoders
Frozen loaders (`snapshot` L19, `load_encoder` L51, `Frozen` L40 forces eval), `force_chunks` L101 (as-of grid aligned to
the LAST sample, window 8.192 s, 512-sample chunks, 4 time bins; chunks with any NaN are dropped; no rate conversion),
`force_tokens` L158 (mean Mantis embedding per axis x bin; count), `image_transform`/`image_tokens`/`spatial_pool`
(CLS + 2x4 grid), `text_tokens` L239 (last-valid hidden). Config configs/wp04.json (revisions pinned). Invariants: frozen,
causal (stop index = as-of sample). Pitfalls: Mantis operates on 512-sample chunks of raw force with no per-chunk
normalisation (offset/gain differences between tools pass through); ordinary bins are by chunk age, empty bins are masked.
Classes: ENCODING, PREPROCESSING.

## wp04.run
(docstring-level) Source-only CPU acceptance of the three encoders; `identity` L107 (cache identity). Reads configs/wp04.json,
quality.yaml. Imported by wp09.paths (rebinding). Classes: ENCODING.

## wp05
(docstring-level) Package marker: missing-aware fusion, causal replay.

## wp05.audit
(docstring-level) Reconstruct sampler decisions and independently score frozen pilot predictions. Not on WP09 path.

## wp05.batch
`pack(views, fallback)` L10: packs visible readings (SHAPES F (3,4,256), I (9,384), T (1,1024)), quality [.,.,3,5] NaN unknown,
physical [.,.,60] via `wp02.features.replay` per view (rebuilds tool-local references inside each view), `capture` times,
`axes`, `interaction`, `object_count`. Invariant: only visible acquisitions; references rebuilt per view. Classes: PREPROCESSING, FUSION.
Tests: tests.test_wp05.FusionInvariants.

## wp05.fusion
`Fusion` L22: per-modality attention pooling with 2 queries (L31), per-modality gate from [z, quality, known, age, seen,
fresh] (L35, L218), F0 = softmax gate over FRESH modalities (L226), F1 adds 4-query bottleneck cross-attention over fresh
tokens gated by log-sigmoid bias, residual `blend` init -3 (L57, L250), causal history `latest` L14 (latest capture per
modality; old photo is `seen`, not fresh), status/age/quality embedding context (L211-217). Heads: `direct` (139 -> 2, lognormal;
includes `clock = log1p(t/100)` L260-262 and `regime` vector), 3 `aux` unimodal heads; `readout_history` (input of wp06 trunk) also
contains clock. `distribution` L336: sd = 0.05+1.95*sigmoid, mean = 100*exp(mu+sd^2/2). `losses` L342: lognormal NLL +
0.1 Huber on mean/100, + 0.2 aux NLL on seen modalities; per-tool mean, then mean over tools.
Invariants: no endpoints in forward; absent content has no influence; stale history is not fresh evidence. Pitfalls: elapsed
time is an input of the direct head and of the trunk, so models can learn elapsed-life-like behaviour; fusion trained only in the
fusion phase (frozen afterwards, wp06.model L69) with ~5 tools; F1 cross path inactive when <2 distinct sources (Nonastreda).
Classes: FUSION, ARCHITECTURE, OVERFITTING. Tests: tests.unit.test_missing_modality_fusion, tests.test_wp05.

## wp05.observation
`fit_map(groups, units, width=16)` L12: weighted PCA (SVD) of fresh fusion outputs h (64-d) pooled over the fit tools and
their outage views, weights equalise tools and views (L33); rank guard only `eigen[-1] > 1e-6*eigen[0]` (L40-44); sign-fixed.
`project` L57: (h-mu) @ V / sqrt(eigenvalue), float64 (whitened). Called in wp09.train L545 after the fusion phase.
Invariants: fit on fit tools only (groups keys must equal units). Pitfalls: whitening divides by sample eigenvalues from ~150
events: weak trailing components are amplified for unseen tools; the map is frozen while the HMM trains. Classes: FUSION,
PREPROCESSING, OVERFITTING.

## wp05.pilot
`suites(large)` L107: per policy (feed, physical): natural, 7 permanent subsets; large adds empty, 32 fixed blocks (onset 5/15,
length 1/3/5/10, hidden F/I/T/FIT) and 3 delays: 16 small / 88 large views. `criterion` L218: 0.5*mean(natural over 2 policies)
+ 0.5*mean(14 subset scores). `prepare` L131, `evaluate` L144, `fit` L226 are pilot-only. Evaluation-defining: never edit
(tools/rca/guard_tests.py). Pitfall: the early-stopping score gives half its weight to single-modality subset views, so it
rewards robustness over the natural view. Classes: TRAINING_SETUP, SPLIT_CV.

## wp05.quality
(docstring-level) Measured defect fractions per modality (`force_quality` L7, `image_quality` L33, `report_quality` L61); NaN =
unknown, never imputed. configs/quality.yaml. Classes: PREPROCESSING.

## wp05.replay
`training_view` L77: deterministic curriculum from sha256(key=[seed, outer digest, fit digest, epoch, tool]); policy feed/physical
50/50; eta=min(1,(epoch+1)/5); mode probabilities natural 1-0.6*eta, permanent 0.3*eta, block 0.2*eta, packet 0.1*eta (hard-coded);
permanent subsets never FIT. `replay` L104: delays by logical operations, deliver before the destination query,
reports withdrawn when their force parent is hidden (L156-170), `interaction` = >=2 contents AND >=2 distinct roots (L186).
SUBSETS L9. Invariants: causal, deterministic. Pitfalls: training never samples delay or fixed-block views that evaluation uses;
only 40% natural views from epoch 4 on (train/test view mismatch); Sampler state restore for resumable streams.
Classes: TRAINING_SETUP, FUSION, PIPELINE_BUG (causality). Tests: tests.test_wp05.OutageReplay.

## wp06.audit
(docstring-level) Independent probability arithmetic on selected outputs; pilot-era.

## wp06.audit_multimodal_history
(docstring-level) Paired score aggregation on common development landmarks; development-era.

## wp06.forecast_development
(docstring-level) Replay a development prefix with the fit that excluded the tool; development-era.

## wp06.forecast_multimodal_history
(docstring-level) Forecast one real pass with the multimodal checkpoint fitted without its tool; development-era.

## wp06.forecast_real_force
(docstring-level) Evaluate a real-trained force checkpoint on a chronological prefix; development-era.

## wp06.lifetime_readout
(docstring-level) Conditional remaining-time readout (`fit` L64, `calibrated_fit` L111, `LifetimeReadout` L14); used by
wp07/wp07_repair.warning only (development-era), not by WP09 training. Classes: CALIBRATION.

## wp06.model
`Integrated` L46: fusion (frozen, eval) + `map` (PCA) + FactorialHMM(regimes) + trunk Linear(139,64)+GELU+Dropout(.1) (double)
+ 4 expert heads Linear(64,2) (one per stage). `_encode` L86 (fusion -> Packet -> projected z), `predict` L115: heads read
[readout_history, regime embedding]; mu, sd=0.05+1.95*sigmoid; neural `mean` = 100*Σγ exp(mu+sd^2/2) (L139); `passage_mean` =
100*Σγ·solve(-T,1) with future conditions held fixed (L136-151). `step` L163 streams one event (not used by WP09 training;
A1r unsupported there). `quantiles` L17 (50-step bisection of the mixture CDF). `objective` L221: hmm = obs NLL per event +
exact endpoint likelihood + 1e-4*reg; expert = mixture NLL + 0.1 Huber on mean/100 (per tool mean, then mean over tools); joint =
hmm+expert; returns (loss, obs+endpoint). `passage_summary` L281 (scipy expm/brentq, per-event, CPU, run in tests/step only).
Invariants: two forecasts (mixture + first passage); endpoint exact. Pitfalls: `Integrated.__init__` without
source_components loads status/WP05 artifacts (dev path); in `train()` fusion is forced eval, so fusion dropout is off in the
hmm/expert/joint phases; trunk input is the same history vector for all stages. Classes: MODEL, ARCHITECTURE, UNDERFITTING.
Tests: tests.test_wp06.

## wp06.multimodal_features
(docstring-level) Acquire image and report embeddings on CPU; `report_text` L28 renders the sentence "Measured trailing-window
force RMS: Fx from 10 to below 100 N, ..." (decade bands of per-axis RMS), `canonical` L46 (fold-0 train tools; rebound by
wp09.paths to all tools). The text modality therefore carries only coarse force RMS decades. Config
configs/real-multimodal-history.json. Classes: ENCODING, DATA_LIMITS.

## wp06.native
(docstring-level) Native-format integration fixture with local stand-in encoders; tests/dev only.

## wp06.real_development
(docstring-level) Frozen WP06 diagnostic on outer-fold-zero development tools; exposes `CACHE`, `force_events` L23 (rebound by wp09.paths). Development-era.

## wp06.repair_development
(docstring-level) Paired source-development test excluding whole physical tools; configs/real-development-repair.json. Development-era.

## wp06.restart
(docstring-level) Reconstruct interrupted optimizer runs in a clean CPU process. Development-era.

## wp06.run
(docstring-level) CPU integration pilot (`bundle`, `main`); config configs/wp06.json; exposes ROOT used widely. Development-era.

## wp06.summarize_multimodal_seeds
(docstring-level) Summarise two paired seeds. Development-era.

## wp06.train_multimodal_history
`multimodal_events(ds, series, manifest, through_event)` builds the replay events: pass-end events with force readings
(query True) and inspection events with the photo reading (`query=False`, L106); `canonical`/OUT rebound by wp09.paths.
Rest is development-era training (`ThreeWindowModel`, `main`). Invariants: events carry no label. Pitfall: forecasts exist
only at pass ends; photo information reaches queries through the causal history. Classes: PREPROCESSING, FUSION.

## wp06.train_real_force
(docstring-level) Real force-only CPU pilot with matched grouped evaluation (`RealForce` L51, `run_fold` L114, `load_dataset` L86
used by wp07_repair.train); development-era; config configs/real-force-training.json.

## wp07
Package has no module on the WP09 path. (docstring-level) wp07.audit (development data identities, nesting, late-life errors),
wp07.nested (source-development nested selection and calibration check; configs/wp07.json), wp07.verify (dependency lock
check; configs/wp07-dependency-lock.json). Classes: SPLIT_CV, CALIBRATION (history only).

## wp07.audit
(docstring-level) Audit of development data identities, nesting, weights, late-life errors, interval scoring. Development-era.

## wp07.nested
(docstring-level) Fixed nested selection + calibration check (`weighted_q` L23, `score` L38, `elapsed_predictions` L56). Development-era.

## wp07.verify
(docstring-level) Fails if registered evidence dependencies changed. Development-era.

## wp07_repair.evaluate
(docstring-level) Audit/summary of locked warning comparisons. Development-era.

## wp07_repair.features
Mantis force tokens + measured quality extractor (85 lines, begins with a U+FEFF BOM so tools/rca/codemap.py reports
`PARSE ERROR`; the file is hash-locked (manifest `extractor` sha, wp07_repair/inputs.py) so do NOT strip the BOM). Run by
wp09.extract stage `mantis` with rebound paths. Only cross-recording statistic read: `median_step_ns` per recording for fs.
Classes: ENCODING, INFRASTRUCTURE.

## wp07_repair.forecast
(docstring-level) Held-development prefix forecast with calibrated diagnostic probabilities. Development-era.

## wp07_repair.geometry
(docstring-level) Reconstruct actual chunk coverage from authenticated native files. Development-era.

## wp07_repair.guard
`verify` L10: development code/package lock (configs/wp07-repair-code-lock.json). Pitfall: locks hashed files of the repair
pipeline; editing a locked module breaks `verify` (INFRASTRUCTURE).

## wp07_repair.inputs
`Conditions` L15 (fit-tool mean/sd of speed/feed/depth, `fitted` mask, material embedding 4 -> Linear(10,16)+GELU;
wp09.train.device_conditions L70 is the device-aware subclass), `events_for` L45: combines multimodal events with Mantis/quality
artifacts, verifies the manifest hashes. Invariants: label-free; unknown conditions give z=0, known=0. Pitfall: for
Nonastreda the 16-d condition vector is a function of a constant input (only the embedding of "unknown"), i.e. a learned
bias. Classes: PREPROCESSING, ENCODING. Tests: tests.unit.test_wp09_fewshot.Diagnostics.test_device_conditions_equal_reference_on_cpu.

## wp07_repair.train
(docstring-level, 385 lines) Ancestor of wp09.train: `run` L70 (matched A0/A1/A2 fits; inner uses validation, next rotation as
calibration group), `optimizer` L34, `check_saved` L339. Not executed by WP09; wp09.train L1-6 documents the three registered changes.

## wp07_repair.warning
`risk300` L20 (CTMC P(fail within 300 s) = 1 - Σγ·exp(T*3)), `neural_risk300` L27, `rates` L37, `threshold` L53 (maximises
tool-balanced recall subject to tool-balanced FPR <= 0.10 on pooled OOF rows). Used by wp09.train (forecast risks, calibration)
and wp09.score. Classes: CALIBRATION.

## wp09
(docstring-level) Package marker: WP09 final protocol (all-tool label-free features, outer-fold training, locked scoring).

## wp09.diagnose
Post-run health report (inventory, warnings by kind via `kind_of` L38, convergence, gradients, overfitting, forecasts, fusion,
bag vs refit, hardest tools); writes artifacts/wp09/score/diagnostics.{json,md}; always exits 0 (not a gate). Reads fit JSONs of the
current freeze. Classes: INFRASTRUCTURE, OVERFITTING (reporting).

## wp09.ensemble
Equal-weight bag of the 4 inner fits + refit (`mixture` L66, `ensemble` L88, `inner_members` L108 rebuilds saved .pt on the
refit's device, `main` L123 check/--write). Config P["ensemble"]. Mean/passage/risk averaged, quantiles of pooled mixture, no
calibration or thresholds. Invariants: members must agree on query events. Pitfall: bag members include inner fits trained on
different 5-tool subsets; refit weights come from a longer fixed-epoch run. Classes: MODEL, OVERFITTING (variance reduction).
Tests: tests.unit.test_wp09_ideas.Bag, test_wp09_e2e.

## wp09.extract
Label-free extraction run once per run: stages descriptors -> multimodal (DINOv2+Qwen) -> mantis, each in its own subprocess
(`main` L66); writes artifacts/wp09-features.json with manifest hashes and code hashes. Reads no targets. Pitfall: extraction
covers ALL tools (including outer-test tools) with fixed statistics-free transforms; check that no cross-tool statistic enters
(only `median_step_ns` per recording seen). Classes: ENCODING, PREPROCESSING, INFRASTRUCTURE.

## wp09.fewshot
Zero/few-shot studies (cross-material MATWI, Nonastreda learning curve n=2/4/7; per-tool adaptation summaries). `run` L118 calls
wp09.train.fit_and_forecast with role "study" (A1, seed 0, fold -1); `load` L98 reads labels of fit and monitor tools only;
`adaptation_summary` L159, `study_summary` L190, `score` L212. Invariants: target tool never trained on; sealed. Pitfall: study
fits use their own splits (nested monitor fixed). Classes: DATA_LIMITS, SPLIT_CV. Tests: tests.unit.test_wp09_fewshot.Studies.

## wp09.freeze
`collect` L18 hashes EVERY .py of the packages + listed configs + release.json + all feature caches/manifests; `main` L50 writes
configs/wp09-freeze.json. Any change to pipeline code or config invalidates all fits (results carry `freeze_sha256`; check_freeze,
jobs.finished, score reject mixed freezes). Pitfall for RCA: each accepted change needs a re-freeze and full rerun; a stale
freeze makes wp09.train refuse. Classes: INFRASTRUCTURE.

## wp09.jobs
Planning (`configs` L53, `plan` L86 LPT packing with cost model `ARCH_FACTOR`, `REFIT_FACTOR`, `CONTENTION=1.3`, `pilot` L197), execution
(`run_element` L155: queue ordered by PRIORITY (A1 first), 4 inner fits per config then refit as soon as they finish, study
fits last; one subprocess per fit, `run_fit` L131) and `status` L216, `missing` L124. Env P14_DEVICE, P14_THREADS.
Pitfall: a failed inner fit blocks its refit; wall-clock estimates from pilot.json only valid for the same device. Classes: INFRASTRUCTURE.
Tests: tests.unit.test_wp09.Packing, ReviewFixes.

## wp09.pack_data
(docstring-level) Packs exactly the raw files the release references for upload. Classes: INFRASTRUCTURE.

## wp09.paths
`raw_root` L20, `hub_snapshot` L28 (checksum-verified pinned encoder snapshot), `run_datasets` L51 (P["run_datasets"]),
`AllToolRelease` L69 (fold-0 scope = all tools, extraction only), `canonical_all` L80, `descriptor_cache` L87 (exactly one
nonastreda manifest), `use_all_tool_caches` L95 (monkey-patches wp06/wp07_repair module globals: mf.OUT, tmh.OUT, ri.MM/OUT,
mf.canonical, mf.CACHE; call once per process). Pitfall: global rebinding order matters; extraction=True also rebinds encoder
snapshots. Classes: INFRASTRUCTURE, PIPELINE_BUG (wrong cache). Tests: tests.unit.test_wp09_paths.

## wp09.prefetch
(docstring-level) Download the 3 pinned encoders on the LOGIN node only; refuses compute nodes. configs/encoders.json. Classes: INFRASTRUCTURE.

## wp09.recompute
PROTECTED. Independent pure-Python recomputation of headline test metrics (MAE, MSE, near-end MAE, NLL in seconds, coverage,
calibrated coverage, interval score, selected arm via `selection` L55); must agree with wp09.score to 1e-9. Never edit.

## wp09.reference
A1r (config `embedding_reference`): `prefix_reference` L69, `fallback` L96 (tool-balanced median of per-tool early references
over FIT tools), `pack_ref` L110, `RefAdapters` L121 (+1 relative token per absolute token: W clip(scale(x)-scale(ref), +-10
sd), kind/status embeddings, +384 params), `RefFusion` L182, `make_fusion` L204, `pack_for` L208. Q=4 operations, CLIP=10.
Invariants: current event never in own reference; references rebuilt inside every outage view; hidden modality never enters it.
Pitfalls: events at operations <= 4 use the fit-tool fallback (relative token = deviation from the training median, not zero);
force-token count grows 16 -> 28, image 9 -> 18, text 1 -> 2; streaming unsupported. Classes: ADAPTATION, ENCODING, FUSION.
Tests: tests.unit.test_wp09_ideas.Reference/RelativeTokens.

## wp09.reforecast
`rebuild` L28 (Integrated from saved .pt: weights + PCA map + condition module + fit-scope fallback), `forecast` L41, `main` L59
(`--check` compares to stored natural-view forecasts). No refit. Classes: INFRASTRUCTURE. Tests: test_wp09_e2e.

## wp09.score
PROTECTED. `unlocked` L24 (no unlock needed when seal_test=false), `nll` L35 (mixture log density in seconds), `tool_metrics` L42
(MAE neural/passage, RMSE, MSE, near-end MAE (<=600 s), coverage raw and calibrated with symmetric log scaling around the median,
interval score alpha .10, warning recall/FPR), `root_mean_tool_mse` L66, `baselines` L92 (constant = mean RUL of outer-train tools,
elapsed_life = max(0, mean train life - tau), 3 ridge probes; all fitted on fold training tools), `g2` L114 (target-exposed
diagnostic), `inner_selection` L151 (seed-averaged equal-tool inner OOF MAE; selected arch per fold), `score` L170. Equal-tool
per dataset, never pooled. Pitfalls: selection and calibration use the same inner OOF labels; the selection only compares
natural-view mean-MAE. Classes: CALIBRATION, SPLIT_CV. Tests: tests.unit.test_wp09.Scoring.

## wp09.train
Entry `python -B -m wp09.train <ds> <fold> <arch> <seed> <role>`; `check_freeze` L98 refuses unless the freeze matches.
`load_outer` L110: series of all fold tools; targets/tails of OUTER-TRAINING tools only (exact endpoints required). `roles_split`
L132: inner r -> validation = release inner[r].validation, monitor = min over remaining training tools by sha256('wp09-monitor|..')
(one tool), fit = rest; refit -> fit all training tools, predict test tools, `sealed = seal_test`. `optimizer` L143 (AdamW per module
LR; wd 0.01 only for ndim>=2 params whose name has no "norm"/"rate"; warmup 5% of steps; cosine over the CEILING), `update` L159 (clip
norm 1, error_if_nonfinite, records pre-clip norms), `check_forecast` L183, `fit_diagnostics` L210, `fit_and_forecast` L307:
fusion.fit_scales on fit tools (L519), bias init of direct head/heads = event-weighted mean log(y/100) (L522-553),
`run_phase` L449 (early stopping L479-487: `j < best-1e-12`, patience 10; best-state deep copy and restore L495; best_epoch =
argmin+1; WARN thresholds L509-516), `monitor_score` L421 (see D1), observation map fit on the 16 small-suite views of fit tools after
the fusion phase (L532-545), life = mean fit-tool endpoint (L547), phases hmm/expert/joint (L555-566; hmm lr 1e-3), forecasts
for prediction tools under 16 (inner) or 88 (refit/study) views (L627-631), full risk/gamma/mu/sd only for the natural view, labels
attached as `y` when not sealed (L583), `adapt` L588 (bias / 30-step finetune / label_endpoint from labels <=k, target-exposed).
`refit_epochs` L666 (median half-up of inner best epochs per phase), `calibration` L674 (interval scale grid .50-3.00 step .05
from 4 inner OOF natural views, thresholds), `bag` L702, `acquire` L733 (exclusive lock, stale 6 h), `_run_locked` L792 (atomic
JSON + .pt; bag after the refit is on disk).
Config keys: phase_ceilings fusion 50/hmm 100/expert 50/joint 30; patience 10; warmup_fraction 0.05; learning_rates fusion 3e-4,
condition 3e-4, hmm 1e-3, trunk 3e-4, heads 3e-4; tools_per_update 2; seeds [0]; seal_test false; ensemble.enabled true.
Invariants: training labels = fit+monitor tools only (out_labels adds prediction-tool labels only for reporting); fit/monitor/predict
scopes disjoint (L334); events at/after the endpoint dropped for training views (L350).
Pitfalls: (1) monitor = a single tool, so best epochs (and the refit median) are noisy; (2) cosine spans the ceiling: phases ending
early never anneal (D4); (3) joint/expert restore only within the phase (D3); (4) calibration scale from 8 OOF tools, capped 3.0, applied to a
different (refit) model, same labels also drive selection; (5) unsealed: test labels are loaded in the refit process (L800) and
adaptation reads them (target-exposed): proven not to affect forecasts (tests) but RCA must never select on them; (6) fusion bias init
is event-weighted, hmm prior/rates initialised from fit-tool mean life; (7) embedding `batch` cache keys on trace identity: any
change to packing must keep `tkey` complete; (8) one seed, torch.manual_seed only. RCA classes: TRAINING_SETUP, SPLIT_CV,
OVERFITTING, UNDERFITTING, HYPERPARAMETERS, CALIBRATION, PIPELINE_BUG. Tests: tests.unit.test_wp09, test_wp09_e2e, test_wp09_fewshot,
test_wp09_diagnostics.

## tests.test_real_readout
Tests wp06.lifetime_readout (conditioned distribution in seconds, calibration group exclusion). Classes: CALIBRATION.

## tests.test_wp01
Lifecycle arithmetic: independent gap/copy/endpoint, future durations cannot change gap, global quarantine, actual-time ticks and
interior faults, MATWI order/age/end boundary, split permutation and nested holdout. Guards DATA_LIMITS/SPLIT_CV invariants.

## tests.test_wp02
Physical descriptors (constant/short masks, known tones and alias negative control, no bridging across gaps, first-four reference prior-only,
missing-field modes); scopes (equal-tool moments, support-access spy, non-mutation). Guards PREPROCESSING causality.

## tests.test_wp03
HMM numerics: diagonal gradient in log series, rare multijump density, reversible load, trap precludes finite mean, enumerated
filtered/smoothed/endpoint paths, endpoint units/censoring/stiffness, interval evidence/padding, gradcheck of rates/emissions/filter/mean,
first-passage Erlang schedule, registered grids and no self-conditioning. Guards MODEL invariants.

## tests.test_wp04
Encoder contracts: prefix clock/gaps/hidden channels, spatial order and last-valid, tool-balanced fold scales and masks, atomic cache and
incompatible metadata. Guards ENCODING/ADAPTATION.

## tests.test_wp05
Replay (empty query does not advance RNG, separately delivered report keeps image delay, native quality/unavailable raw feed, report variants/dedup,
delays/blocks/keyed resume) and fusion invariants (source-balanced whitening and rank guard, zero time and prior context, padded NaNs/small subsets/gradients,
outage keeps history and rebuilds reference). Guards FUSION/causality.

## tests.test_wp06
Integrated model: moments and quantiles, online single emission equals batch order, mixed endpoint and censored loss, future packet cannot change earlier
gradients. Guards MODEL/causality.

## tests.unit.synthetic_wp09
Helper: tiny synthetic tools in exact WP09 trainer formats (`tool` L15, `cohort` L58); used by e2e/fewshot/ideas tests. No assertions.

## tests.unit.test_missing_modality_fusion
Adversarial missing-modality checks through TokenAdapters -> Fusion F0/F1: all subsets absent content has no influence, no gradient into absent content,
stale history not fresh, interaction off below 2 fresh modalities, partially masked tokens excluded from pooling, padding events supply no evidence,
hidden force axis no influence. Guards modality robustness (FUSION).

## tests.unit.test_wp09
Scopes (outer folds partition, roles, all-tool release changes scope only), packing/LPT, refit waits for inner fits, failed fit blocks refit, calibration reaches nominal
coverage, scoring lock/unlock/unsealed, RMSE definition, mixture NLL vs scipy, hand-value tool metrics, freeze detection, per-fit locks, resume, immutable plans, encoder
pins/prefetch, recompute completeness. Guards INFRASTRUCTURE/SPLIT_CV/CALIBRATION.
RCA IT-001: RucheEncoders point HF_HUB_CACHE and HF_HOME at the fake cache (`_env`; slurm/env.sh exports HF_HUB_CACHE, which
paths.hub_snapshot prefers); per-fit lock tests fix `train.slurm_task` explicitly (other task -> refused; same task -> reclaimed = requeue).

## tests.unit.test_wp09_diagnostics
check_forecast fails loudly on invalid forecasts; warnings counted by kind. Guards PIPELINE_BUG detection.

## tests.unit.test_wp09_e2e
End-to-end synthetic lifecycle (5 roles write JSON+.pt atomically, refit median epochs + inner calibration, 88-view refit suite with reported labels, 16-view inner suite,
resume skipping, reforecast reproduces forecasts, inner selection, bag equals member average and failure handling, recompute agrees with score, diagnostics record), A1r variant,
GPU reproducibility/device parity. Guards the training loop contract.

## tests.unit.test_wp09_fewshot
RUL-Fuse audit items (missing-force event supplies no evidence, old photo not fresh, refit never selects a checkpoint), unsealed protocol (report labels cannot change forecasts,
training-tool labels refused), gradient-norm records, device conditions equal reference, A1c dropout (deterministic, unknown-context equivalence, MATWI only), adaptation
(labels <= k only, exact boundary, one label reveals lifetime, identical scored points), studies (nested, disjoint, sealed), planning coverage.

## tests.unit.test_wp09_ideas
A1r references (median of earlier readings, current event excluded, freeze after op 4, hidden modality excluded, fallback tool-balanced), relative tokens (constant offset
cancels exactly, bounded, present only where modality present, gradients, 384 params), bag (one-member identity, moments, Jensen NLL, query agreement), registration.

## tests.unit.test_wp09_paths
Every rebinding of wp09.paths.use_all_tool_caches points at WP09 caches; canonical_all covers every tool in order.

## tests.unit.test_slurm_scripts
Static checks (no SLURM needed): each SLURM job script declares exactly one memory kind (per-cpu vs total), and every submit call in the shell launchers and the RCA
stager passes a memory option matching the script directive. Guards INFRASTRUCTURE (job submission failures).

## tools.rca
Loop tooling (calibrate, codemap, compare, guard_tests, leakage_probe, ledger, metrics, monitor, prune, publish, rca_common, run_fits, search, stage; harvest_job.sh,
rca_fits.sbatch). Not pipeline code. See the codebase-map, ruche-runs, integrity-guard skills. Classes: INFRASTRUCTURE.

## wp09.trend
**RCA IT-005.** `trend_features(tau, absolute, visible)` builds 30 causal force-history features per event: smoothed level (EWMA, half-life 5), slope over the last 5 readings, short-minus-long EWMA gap and a change-point z-score, each on 6 key descriptors (log RMS and log q95 per axis); plus log1p readings, log1p energy proxy, max log RMS so far, window fill, window span and a short-window flag. Row i uses only visible readings j <= i. Under an outage view the caller passes that view's visibility mask. Pure numpy, no labels. Test: tests/unit/test_trend_features.py. In IT-005 it is diagnostic only: no model reads it.

## wp09.trend_probe
**RCA IT-005 discriminator**, called from wp09.diagnose when notes/data/it005_reference_inner.json exists. It runs two tests on the 20 inner splits of IT-002-replay:
- a tool-balanced ridge (penalty 0.1, Scaler on the fit tools) with feature sets R (usage_abs design), RT (R + trend), T (trend) and C (cumulative subset), scored on the validation tools;
- a leave-one-tool-out ridge of the reference model's out-of-fold residuals on each set.

It writes artifacts/wp09/score/trend_probe.json and never touches outer-test tools.
**RCA IT-006 (wp09.trend_probe):** adds a penalty sweep (`SWEEP` 0.1/1/10/100) and the set RC (R + cumulative subset). The sweep writes `ridge_sweep_mae_s` and `residual_sweep_corrected_mae_s`.

## wp09.encoder_probe
**RCA IT-008 (Q-006, user: probe first).** Frozen-encoder probe called from wp09.diagnose. Inputs: the per-axis mean of the valid Mantis embeddings (artifacts/wp09-mantis/features/<ds>-<tool>.npz, 3 x 256), reduced by PCA (8 or 32 components) fitted on the fit tools only. It uses the same 20 inner splits as wp09.trend_probe and a tool-balanced ridge with a penalty sweep. Feature sets: R (control design), D (36 descriptors), M (Mantis) and RM; targets RUL and life fraction. Writes artifacts/wp09/score/encoder_probe.json. Encoders untouched. Test: tests/unit/test_encoder_probe.py.

## wp10.audit
VLT-HMM Milestone 1 (RCA IT-010): read-only dataset audit of Nonastreda. Called at the end of wp09.diagnose (harvest
job), never fails the run. Reads raw folders (chip/tool/work, MAT, CSV headers and vocabularies), the locked release
(source index, inputs, folds, physical context, target field names and endpoint kinds) and the label-free descriptor
cache; writes artifacts/wp10/audit/manifest.json. Writes no label or target value (outer-test tools are in the
release); fits nothing; no model reads its output. Feeds docs/vlt-hmm/AUDIT.md.

## wp10
VLT-HMM work package (docs/vlt-hmm). Milestone 1 holds only the audit; model components come from M2 on.

## wp10.text.logs
VLT-HMM text modality K (spec §46, RCA IT-011): stdlib-only template generator of synthetic maintenance logs. Input
events restricted to ALLOWED_FIELDS (kind, exposure, operation, force present/copied, causal per-axis RMS); forbidden
fields raise. Deterministic, prefix-invariant, tool-anonymous, every sentence tagged process/maint/data/force.
Variants full/noforce/null share timing (same random draws). The early-life force reference excludes the current
event (as wp02.features.replay). `text(entry, drop)` withdraws segments for replay. Fits nothing: fold-independent.

## wp10.text.build
Adapter for Nonastreda: release inputs.json + WP09 descriptor cache (log RMS) -> artifacts/wp10-logs/nonastreda/
<variant>/<tool>.jsonl, meta.json, sample.md (50 entries). Never reads targets, labels, folds or scoring (tested).
Run from wp09.diagnose. Logs are extraction-sensitive inputs once a model reads them (M3).

## wp10.text.embed
Pooled Qwen3-Embedding-0.6B vectors (same pinned checkpoint and last-valid L2 pooling as the WP09 report vector) of
every distinct whole-entry log text, K-full and K-noforce; artifacts/wp10-logs/nonastreda/embeddings-<variant>.npz.
Run from wp09.diagnose on CPU after wp10.text.build (RCA IT-013).

## wp10.text.diagnostics
§46.5 leakage diagnostics on the 20 inner fits of the proxy reference (outer-test tools never enter): text-only RUL
(PCA-8 of the causal as-of latest entry vector, tool-balanced ridge) vs elapsed life, exposure ridge and constant;
independence R2 of K -> current log RMS; final-inspection AUC with K vs exposure. Output
artifacts/wp10/text_diagnostics.json. Diagnostic only.

## wp10.temporal.windows
Raw causal force windows for trained temporal encoders (RCA IT-015): the last 8192 samples of each trimmed pass, as
the wp02 descriptors use, keyed by the release wave hash (= force reading key), front-padded with a length. Loaded once
per process from the MAT and the release native index. Nonastreda only.

## wp10.temporal.encoders
T1 PatchTST (P 512, S 256, 31 patches, d 128, 3 blocks, 4 heads, optional cross-channel layer, 4-bin pooling to the
Mantis interface (3,4,256)); T0x MantisCross (zero-initialized residual cross-axis attention on Mantis embeddings);
`temporal_fusion(Fusion, options)` subclass that replaces x["F"]/mask["F"] with encoder outputs inside forward, fits
the channel normalization on fit tools in fit_scales and sets the force CoordinateScale to identity; `pack_raw` adds
b["raw"]/b["raw_len"]. Selected by configs/wp09.json architecture options {"temporal": ...}; wp09.reference.make_fusion
and pack_for dispatch, so training, reforecast, leakage probe and bag all use it. Encoder trains in the fusion phase.

## wp03.model (RCA IT-020 addition)
`FactorialHMM.temper` (plain float, default 1.0 = registered untempered model) multiplies every fresh log-emission in
`forward` (fixed-reliability form of VLT spec §21.3). It therefore scales the evidence in the filter and in the HMM
`obs` objective. Set it via `wp06.model.Integrated(temper=)`; wp09/train.py and wp09/reforecast.py pass the
architecture option `evidence_temper` (vlt_architectures A1w16 = 1/16, A1w4 = 1/4), so rebuilt fits and the leakage
probe use the same value. It is not a buffer, so old state dicts still load. Tests: tests/unit/test_evidence_temper.py.

## wp09.train diagnostic roles (RCA IT-021)
`DIAGNOSTIC_ROLES` (cap0-3, curve{r}n{2,3,4}) are accepted by the CLI only. They are not in `ROLES`, so the
registered plan, wp09.jobs, the e2e tests and wp09.diagnose role counts are unchanged.
- `cap{r}` trains on all 8 outer-training tools at the phase ceilings with no monitor and predicts nothing. Its
  in-sample per-tool MAE is `diagnostics.generalization.train_tools`.
- `curve{r}n{m}` keeps inner split r's monitor and validation tools with only the first m fit tools (sha256 order),
  so it is out-of-fold.
- The overlap guard in fit_and_forecast is untouched. Tests: tests/unit/test_diagnostic_roles.py.

## wp05.fusion F2 arm (RCA IT-022, VLT-HMM M3)
Arms "F2" and "F2r" (spec §19).
- **Path A:** `e = w^T tanh(W z + U r_meta)`, with r_meta = quality (5), known (5), age, seen and fresh. F2r adds
  log sigmoid(gate) as a reliability term. `masked_softmax` runs over fresh modalities.
- **Path B (`_f2_path`):**
  - One query: the pooled force content if force is fresh, else `f2_fallback + W_f z_alpha`.
  - It attends over the adapter content of fresh modalities plus, as conditioning only, the latest earlier summary of
    each seen but not fresh modality (with an age embedding).
  - Count bias −log N_valid per modality; F2r adds a reliability bias.
  - Processed in fixed chunks of `F2_CHUNK` active events for batch invariance (the causality probe).
- **Output:** h = LN(MLP([z_alpha; z_TC])), zero when nothing is fresh. Earlier evidence never creates an emission.
- **Diagnostics:** f2_alpha, f2_fallback_used, f2_valid_counts.
- **Archs:** vlt_architectures F2w16 and F2rw16 (with evidence_temper 1/16). F0 and F1 are unchanged.
- **Tests:** tests/unit/test_f2_fusion.py.

## wp09.stack_probe (RCA IT-025)
A diagnostic only, run from wp09.diagnose. For each reference extract notes/data/it025_*_inner.json (label-free:
fit/query scopes and natural-view mean/median point forecasts of saved inner fits from IT-000 A0, IT-002 A1, IT-022
F2w16 and IT-023 F2w16), it fits the ridge control design (wp09.trend_probe features "R", tool-balanced, penalties 0.1
and 1.0) on the fit tools only. It then scores w*model + (1-w)*ridge on the query tools for w in {0, .25, .5, .75, 1};
w = 0.5 is the pre-declared decision value. Labels are read inside the job through wp09.score.labels_for. Output:
artifacts/wp09/score/stack_probe.json. Tests: tests/unit/test_stack_probe.py.

## wp09.stack (RCA IT-026)
Stacked point forecast. The architecture option `stack_ridge: w` (vlt_architectures F2w16s, w = 0.5) blends the neural
mixture's expected value with the registered ridge control (wp02.probes.fit_probe, usage_abs, penalty 0.1). The ridge
is fitted in closed form after training on the fit's fit tools only (training labels). The ridge input is causal (the
event's own reading and clock) and view-aware: force columns count as unknown when the view does not deliver the
event's force reading (trace readings). Forecast records keep `neural_mean` and `ridge`; the fit result stores
`stack` params. Applied in wp09.train forecast and fit_diagnostics (both sides of the generalization ratio),
wp09.reforecast (rebuild, so also the causality probe) and wp09.ensemble members. Registered architectures never stack.
Pitfall (IT-027 crash, fixed in IT-028): the params hold NaN by design (usage_abs fallback, unknown-context scaler
entries), and wp01.acquire.write_json uses allow_nan=False. `params()` stores NaN as null and `from_params()` turns it
back into NaN. Any new field in a fit result must be strict JSON.
Nested lists keep each array's shape (IT-029). `apply()` returns (point, ridge): every caller must unpack it
(IT-029 fixed wp09.ensemble, which had wrapped the pair into the member mean and broken the bag of stacked refits).
The stack lives in `core.__dict__["stack"]`, set by wp09.train.fit_and_forecast (IT-030: the live refit is a bag member)
and by reforecast.rebuild. The ensemble reads it there.
Tests: tests/unit/test_stack.py (strict-JSON round trip) and tests/unit/test_wp09_e2e.py LifecycleF2w16s (all 5 roles
through run_task, rebuild, bag).
