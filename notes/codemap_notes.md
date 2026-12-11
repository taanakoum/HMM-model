# Code map notes (agent-maintained; merged into CODEMAP.md by tools/rca/codemap.py)

Write one `## <module.dotted.name>` section per module: role, inputs/outputs, invariants, pitfalls, RCA classes,
lesson skills. Keep facts only; update the sections of every module you change.

Format note: tools/rca/codemap.py reads headings with `^##\s+([\w.]+)\s*$`, so a heading containing `/` is NOT a
section start and would be swallowed by the previous section. Shell scripts therefore use `## slurm.<file>` here.
Sections cover wp01..wp09, wp07_repair, slurm, scripts.wp09_gate and tests. Not annotated: rca_analysis.tool_lab.*
(lab study, one summary section only), reference.*, tools.rca.* (RCA tooling; see its own skills).

## _overview
Data flow for one WP09 fit (PIPELINE.md §3; protocol `configs/wp09.json`, version `wp09-final-v7-nonastreda-wear110-labels-unsealed-gpu-hmmlr-bag-ref`).

1. Release and label set. Locked WP01 release (`artifacts/wp01`, protected): events (`inputs.json`), targets, outer/inner folds
   (5 outer folds, 8 train / 2 test tools on Nonastreda; 4 inner rotations each). `wp09.paths` patches `wp02.data.Release.read` so that
   `configs/wp09.json` `release_overlay` serves SHA-pinned replacements for `inputs.json` and `targets.json` of Nonastreda only:
   `labelsets/nonastreda-wear-v1/overlay/*` = wear-threshold labels (endpoint = first passage of expert-graded flank wear through
   110 um on the gap-aware clock, target `time_to_wear_threshold`, 357 labelled pass ends, tails carry `threshold_um`) and inputs
   extended past the old closure (1,024 events = 512 pass_end + 512 inspection against the release's 616). Release events must stay
   byte-identical; targets must have one landmark per input event. Folds, scoring code and the release files are untouched.
   There is NO `label_set` key in the current config; the mechanism is `release_overlay`.
2. Extraction (`wp09.extract`, CPU, label-free, all tools; stages descriptors -> multimodal -> maintenance -> mantis, each in its own
   subprocess): 60-value physical descriptor bank (wp02.features), DINOv2-S photo tokens 9x384, Qwen3-Embedding report vectors 1,024,
   Mantis-8M force tokens 3x4x256 + quality fractions (wp05.quality). Text = maintenance-log entry since IT-006 (`wp09.maintenance_log`;
   `maintenance_log.enabled=true`, `style="numbers"`): reviewed force sentence + pass count/cumulative cutting time + the PREVIOUS pass's
   chip and workpiece photo statistics relative to the tool's first 4 operations; photos released by their own inspection event.
   Encoders are frozen and pinned (`configs/encoders.json`, `wp09.paths.hub_snapshot`).
3. Event construction: `wp07_repair.inputs.events_for` (+ `wp06.train_multimodal_history.multimodal_events`) builds per-tool `Event`s with
   `Reading`/`Report` payloads from the caches that `wp09.paths.use_all_tool_caches` rebinds. Operating conditions are all "unknown" on Nonastreda.
4. Causal replay (`wp05.replay.replay`, `training_view`; views = `View(policy in feed/physical, mode, subset in F,I,T,FI,FT,IT,FIT)`),
   packing (`wp05.batch.pack`; A1r/A1rw: `wp09.reference.pack_ref`). Training views are deterministic random outage curricula per
   (seed, outer, fit-set, epoch, tool). Inner fits forecast `wp05.pilot.suites(False)` (16 views), refits `suites(large=True)` (88 views).
5. Model (`wp06.model.Integrated`): TokenAdapters (wp04.adapters, fold-local `CoordinateScale` fitted on fit tools) -> Fusion F0/F1 (wp05.fusion;
   `RefFusion` for A1r/A1rw) -> whitened 16-d PCA observation map (`wp05.observation.fit_map`, fit tools x all 16 views) -> FactorialHMM
   (wp03.model: 4 forward-only transient stages + absorbing failure, K_O = 1 for A0/A1/A1r/A1rw, 3 for A2; float64 log-domain CTMC) ->
   RUL trunk + 4 expert heads (neural lognormal mixture) and CTMC first passage (`passage`).
6. Training (`wp09.train.fit_and_forecast`): phases fusion(50) -> hmm(100) -> expert(50) -> joint(30 epochs ceilings), AdamW (lr 3e-4; hmm 1e-3),
   5% warmup + cosine over the ceiling, clip 1, 2 tools/update, patience 10 on the monitor tool's outage-suite criterion
   (`wp05.pilot.criterion`), best-state restore. Fusion is frozen after its phase (Integrated sets `fusion.requires_grad_(False)`); joint trains hmm+trunk+heads.
   Inner role r (4): validation tools from release folds -> out-of-fold forecasts; monitor = first remaining tool in sha256 order; fit = rest.
   Refit: all 8 outer-training tools, each phase fixed at the median (half up) inner best epoch, forecasts the 2 test tools; calibration
   (smallest interval scale in 0.50..3.00 step 0.05 with >=90% equal-tool inner-OOF coverage; capped at 3.0) and warning thresholds come from inner OOF;
   equal-weight bag of the 4 inner fits + refit (`wp09.ensemble`, reported as `<arch>+bag`).
   Unsealed run (`seal_test=false`): test labels are attached after training for reporting (`report_labels_for`) and per-tool adaptation diagnostics.
7. Arms (`configs/wp09.json` architectures): A0 F0/K1, A1 F1/K1, A1r F1/K1 + embedding_reference, A2 F1/K3, A1c F1/K1 + condition_dropout 0.3 (MATWI only), A1rwT/A1rwTC (IT-002, rejected: terms 0.2/0.3 [+ carry]), A1rwC (IT-003: A1rw + carry_forward), A1rwCL (IT-003: A1rwC + clock_consistency 0.02, late_overestimation 0.03),
   A1rw = A1r + `wear_auxiliary` 0.2 + `wear_sensor`. Nonastreda runs A0, A1, A1r, A2, A1rw (25 configurations x 5 fits) + 15 learning-curve study fits
   (`run_datasets=["nonastreda"]`).
   - A1rw wear head (IT-002): linear head on the fusion state `h`, Huber on raw measured wear/100 of FIT tools' readings (`wp09.paths.wear_readings`,
     `wear_auxiliary.readings`, SHA-pinned `labelsets/nonastreda-wear-v1/wear.json`), fusion phase only, weight 0.2. Never an input; the head is not saved in the .pt.
   - Wear sensor (IT-004/IT-007): `wp09.wear_sensor` = pinned DINOv2-S + rank-8 LoRA (q/v projections), tool-balanced Huber on wear/100, separate model.
     `wp09.train.maybe_run_sensor` runs it INSIDE every A1rw fit (same dataset/fold/role scopes) after the forecasts are final; skipped on CPU unless
     `P14_SENSOR_CPU=1`; failure only warns. Outputs `artifacts/wp09/wear_sensor/<ds>/fold<k>/<role>.json` (not under `fits/`, no freeze tag). Hyper-parameters
     are hard-coded in `wear_sensor.CFG` (not in the config).
     RCA IT-004 (2026-12-09): `CFG['increment']` = 1.0 adds a within-tool increment Huber term (each fit photo paired with a random
     photo of the same tool via `partners`; predicted vs measured wear difference); `run_role` passes `groups` (tool index per photo).
8. Separately reported settings, never pooled with the label-free model: `wp09.inspection` (Bayesian random-drift Wiener degradation, inverse-Gaussian first
   passage to `threshold_um`; modes `measured` = inspection-informed and `sensor` = sensor-informed; readings released by the inspection event strictly
   before each pass end) and the studies in `wp09.fewshot` (target-exposed adaptation, cross-material and learning-curve few-shot).
9. Reporting: `wp09.life_thirds` (equal-tool MAE overall and by life third tau/endpoint for neural, first passage, elapsed control; inspection and sensor
   settings; inner OOF by default, `--outer` reads refits), `wp09.diagnose` (run health), `wp09.score`/`wp09.recompute` (protected scoring / independent recompute).
10. Orchestration: `wp09.jobs` (plan, elements, resume) -> `slurm/run_all.sh` (extract -> freeze+tests -> train array -> collect) / `slurm/submit_wp09.sh`;
    `slurm/collect_wp09.sh` runs integrity checks, `wp09.inspection run/summary`, `wp09.wear_sensor forecasts`, `wp09.life_thirds`, packs results.
    `wp09.freeze` hashes every .py of wp01..wp07,wp07_repair,wp09, the listed configs, the release, the overlay files and all caches; `wp09.train.check_freeze` refuses to run on any change.
Cross-cutting facts: encoders frozen on CPU extraction; HMM float64; fold-local scaling/PCA fitted on fit tools only; every fit writes JSON + .pt atomically; CPU and GPU fits are not bit-identical (never mix devices in a run).

## wp01
Package marker (versioned lifecycle preparation). Protected release lives in `artifacts/wp01/**` (never edit). RCA classes: DATA_LIMITS, SPLIT_CV.

## wp01.acquire
Role: verify acquisition sources, index native records label-independently; provides `sha`, `write_json`, `wave_hash` used by almost every module (hash pinning everywhere).
Inputs/outputs: raw Nonastreda files and MATWI MAT/CSV (`read_non`, `read_mat_set`); `artifacts/wp01/acquisitions`.
Invariants: every file checked against the manifest SHA-256; `sha()` is the integrity primitive of freeze, overlay, caches.
Pitfalls: protected release inputs; CLI only for the owner's rebuild. RCA classes: DATA_LIMITS, INFRASTRUCTURE.

## wp01.build
Role: builds the content-addressed release (`prepare_events`, `physical_context`, `build`): immutable inputs/targets, tail supervision routed apart from inputs, outer and inner folds.
Invariants: events carry no labels; physical-unit folds only (tool-level locked). Pitfalls: contexts only for unambiguous set-level settings (Nonastreda all unknown).
Tests: tests.test_wp01. RCA classes: SPLIT_CV, DATA_LIMITS.

## wp01.lifecycle
Role: `Event`/`ForecastTarget`, `assemble` (integer exposure to seconds once), `assign_sources` (cross-unit objects quarantined; same-unit copies released at the latest occurrence), `nonastreda` (gap-aware clock `non-gap-v1`), `matwi` (nanosecond clock `matwi-inclusive-ns-v1`).
Invariants: causal chronology of pass-end and inspection events; supervision separated from inputs. Pitfalls: 134 copied Nonastreda recordings keep exposure but have no force (no HMM evidence, no gate weight; test in test_wp09_fewshot RulFuseAudit).
Tests: tests.test_wp01. RCA classes: PREPROCESSING, DATA_LIMITS.

## wp01.spectra
Role: spectral band audit per split from source recordings only (`audit_bands`). Pitfall: predeclared band; no labels. RCA classes: PREPROCESSING.

## wp01.splits
Role: label-independent outer/inner partitions (`partitions`, `splits(dataset, tools)`), salt-hashed. Invariant: every tool tested exactly once; checked again in `wp09.paths.all_units`. RCA classes: SPLIT_CV.
Tests: tests.test_wp01 (`test_split_permutation_and_nested_holdout`), tests.unit.test_wp09 Scopes.

## wp02
Package marker (physical features and grouped probes). RCA classes: PREPROCESSING.

## wp02.controls
Role: synthetic offset/no-shift/changing-slope controls through the production probe (`run_controls`). Test: tests.test_wp02. RCA classes: PREPROCESSING, UNDERFITTING.

## wp02.data
Role: `Release` (reads `artifacts/wp01/releases/<id>/...`, patched by wp09.paths for overlays), `cache_dataset` (descriptor `.npz` series from raw force), `load_series`, `CLOCK={"nonastreda":"non-gap-v1","matwi":"matwi-inclusive-ns-v1"}`, `ROOT`, `OUT=artifacts/wp02`.
Inputs/outputs: `configs/wp02.json`; `<ds>/<tool>.npz` + `manifest.json` with per-tool sha256 (WP09 redirects OUT to `artifacts/wp09-descriptors`). Series.ids = non-inspection event ids in order.
Invariants: label-free observations. Pitfalls: `wp09.train.load_outer` aborts when the cache event ids differ from the inputs in force (overlay vs release): re-extract. RCA classes: PREPROCESSING, DATA_LIMITS.

## wp02.features
Role: `physical_features` (60-value bank: 8 absolute features per axis, prefix-relative features, 12 cross-axis/spectral), `fallback_reference` (tool-balanced weighted median), `replay` (causal prefix reference from the first 4 operations, earlier operations only).
Invariants: NaN = unknown scalar; no gap bridging; float64. Pitfalls: reference rebuilt per outage view in `wp05.batch.pack`. Tests: tests.test_wp02, test_wp09_ideas. RCA classes: PREPROCESSING, ENCODING.

## wp02.probes
Role: tool-balanced ridge probes (`fit_probe`, `Scaler`, `design`), `support_bias` scalar adaptation, `metrics`. Used by `wp09.score.baselines` as the three ridge controls (usage_context, usage_abs, usage_rel; penalty 0.1, predictions max(0, 100*y)).
Pitfalls: controls fit on the fold's outer-training tools with true labels. RCA classes: UNDERFITTING (control comparison), SPLIT_CV.

## wp02.run
Role: registered WP02 source-only pilot (`run`, `run_dataset`, `candidate_models`, `tidy_metrics`, `paired_delta`); no outer-test scoring entry point. Audit trail `support_packet` reads precisely listed labels. Tests: tests.test_wp02 (support access spy). RCA classes: SPLIT_CV, MODEL.

## wp03
Package marker for the CT-HMM core (seconds on public time interfaces). Invariant core: changing structure needs the user (ask-the-user skill).

## wp03.core
Role: log-domain CTMC kernels (`log_kernel`, `filter_sequence`, `smooth`, `tail_factor`, `endpoint_likelihood`, `interval_with_observations`, `check_generator`, `check_prior`).
Invariants: float64, structural zeros keep zero gradient, padded intervals never evaluated; endpoint kinds exact/interval/censored. Pitfalls: stiff generators; rare reachable traps. Tests: tests.test_wp03 (gradcheck, enumerated paths, endpoint units). RCA classes: MODEL, TRAINING_SETUP.

## wp03.model
FactorialHMM: 4 forward-only transient stages (+ absorbing failure) x K_O regimes (1 for A0/A1/A1r/A1rw, 3 for A2; `CoreConfig`); rates conditioned on the 16-d context; float64 log-domain filtering on true cutting-time intervals; softplus rate floors (+1e-6); emission scale bounded `0.05 + 9.95*sigmoid`. Stage advance `d -> d+1` (same regime), last stage -> failure, regime switches only within a stage, failure row zero; initial prior learnable (`initial_logits`, init 0.97 on stage 0). Degradation rate initialised from `training_mean_life_s` (mean fit-tool endpoint).
Invariant core (changing structure needs the user). Tests: tests.unit.test_wp03_forward_only (random parameters; Q and exp(Q dt)), tests.test_wp03. RCA classes: MODEL, ARCHITECTURE, UNDERFITTING.

## wp03.passage
Role: first passage under scheduled conditions (`first_passage`, `scheduled_forecast`, `_tail_mean` with graph classification before linear solves). Pitfall: unreachable closed classes give infinite mean. Tests: tests.test_wp03. RCA classes: MODEL.

## wp03.pilot
Role: bounded synthetic CPU pilot of the factorial CTMC (`simulate`, `fit`, `objective`); `configs/wp03.json`; artifacts `artifacts/wp03/*`. Not used in WP09 fits. RCA classes: MODEL.

## wp04
Package marker (frozen encoders and local feature contracts). Invariant: frozen pinned encoders.

## wp04.adapters
`CoordinateScale` stores mean/sd/known fitted on `fit_scope` tools only (tool-balanced: per-tool moments then pooled; scope recorded in extra state and audited by tools/rca/leakage_probe.py; `forward` raises if unfitted). `TokenAdapters` projects force (256-d, 12 bin tokens + 3 axis-descriptor + 1 cross-feature = 16 tokens), image (384 -> 9 tokens), text (1024 -> 1 token) to 64-d, with type/axis/bin/spatial embeddings and a transformer mixing layer; missing tokens are masked (never reach attention); scales also for the 60-value physical bank.
Pitfalls: `sd` clamped at 1e-4; scaling must be refit per fit (`Fusion.fit_scales`, fit tools only, events before the endpoint). Tests: tests.test_wp04, tests.unit.test_missing_modality_fusion. RCA classes: ENCODING, ADAPTATION, PREPROCESSING.

## wp04.cache
Atomic content-addressed cache of unfitted encoder outputs (`key`, `store`, `load`, `check_arrays`, `digest`). Invariant: incompatible metadata rejected. Tests: tests.test_wp04. RCA classes: INFRASTRUCTURE.

## wp04.encoders
Frozen encoder loading and tokenisation on CPU: `load_encoder(kind)` (via `snapshot`, rebound to `wp09.paths.hub_snapshot` on Ruche), `force_chunks` (trailing window, as-of sample index), `force_tokens` (3 axes x 4 bins x 256), `image_transform` (centre square, 224 px), `image_tokens` (CLS + 2x4 pooled patches), `text_tokens` (max 256 tokens), `force_report`. Config `configs/wp04.json`, `configs/encoders.json`.
Pitfalls: `Frozen.train()` keeps eval; also reused by `wp09.wear_sensor` (image_transform) and `wp09.maintenance_log` (text). Tests: tests.test_wp04. RCA classes: ENCODING.

## wp04.run
Role: bounded label-free CPU acceptance of the three encoders (`fixtures`, `identity`, `main`); `configs/quality.yaml`, `configs/wp04.json`; artifacts `artifacts/wp04`. WP09 rebinds `wr.RAW`. RCA classes: ENCODING, INFRASTRUCTURE.

## wp05
Package marker (missing-aware fusion and causal replay).

## wp05.audit
Role: independent reconstruction of sampler decisions and scoring of frozen WP05 predictions (CLI). Dev only. RCA classes: INFRASTRUCTURE.

## wp05.batch
`pack(views, fallback)` -> padded tensors per event: `x`/`mask` per modality F/I/T (`SHAPES`), `valid`, `query`, `interaction`, `times`, `capture`, `quality` (3x5), `physical` (60), `reference`, `axes`; physical references rebuilt inside each view via `wp02.features.replay`. Pitfalls: packing is pure in (traces, fb) and is cached by `wp09.train.batch` (LRU 16 for random training views, kept for deterministic ones). Tests: tests.test_wp05, tests.unit.test_missing_modality_fusion. RCA classes: PREPROCESSING, FUSION.

## wp05.fusion
`Fusion(arm)` F0 (softmax gate over fresh modalities) / F1 (4 bottleneck queries cross-attend to fresh tokens; interaction only when >=2 fresh modalities from different physical sources); causal history (latest summary per modality, age, observed-ever flag) conditions each new evidence vector; direct and 3 auxiliary lognormal heads (`distribution`, `losses`: direct NLL + 0.1 Huber + 0.2 x auxiliary NLL). `fit_scales` fits all CoordinateScales on fit tools. Output `h` is the 64-d fusion state reused by the observation map and the A1rw wear head.
Invariants: old photo is never fresh evidence; padded events supply no evidence; no endpoint enters forward. Pitfalls: on Nonastreda force+report share one source and the photo is its own inspection event, so F1 cross-attention fires only in delay views (A0 vs A1 differ little by construction). Tests: tests.test_wp05, tests.unit.test_missing_modality_fusion, tests.unit.test_wp05_fusion_carry. RCA classes: FUSION, ARCHITECTURE, OVERFITTING.
IT-002 switch `Fusion.carry` (config `fusion_carry_forward`, default false = registered; set via `wp09.reference.make_fusion(arm, options, carry)`, recorded in each fit result and honoured by `wp09.reforecast.rebuild`): gate and F1 use fresh content or else the latest delivered content (`post`, age in the gate), F1 fires on >=2 distinct present modalities; output `cross` = events where F1 actually ran (counted by wp09.train diagnostics as f1_interaction_events).
RCA IT-004 (2026-12-09): `independent_text` (F1 fires on any >= 2 fresh modalities, without the replay root flag that ties the maintenance-log text to its force reading) and `carry_decay` (carried embeddings get gate-logit penalty age_s / tau, tau = exp(decay_log_tau) + 60 s, initial 1800 s; the F1 cross-attention bias is logsigmoid of the same gate, so the decay reaches it). Both off by default; set by `wp09.reference.make_fusion` from arm options; `decay_log_tau` exists only on carry_decay fusions.

## wp05.observation
`fit_map(groups, units, width=16)`: whitened PCA of fusion output `h` on fresh events of the FIT tools across all outage views, tool/view-balanced weights, SVD, sign-fixed basis; raises on insufficient rank. `project` maps `h` of fresh events. Invariants: fit scope = declared fit tools (checked). Pitfalls: fusion must be in eval mode and finished; map is saved in the .pt (`observation_map`). Tests: tests.test_wp05. RCA classes: FUSION, ENCODING, PREPROCESSING.

## wp05.pilot
`suites` (16 inner views; 88 with large=True) and `criterion` (early-stopping score: half natural, half subsets) are evaluation-defining: never edit (guard_tests). Also synthetic WP05 pilot (`fit`, `evaluate`, `real_replay`); reads `configs/outages.yaml`, `configs/wp05.json`.
Pitfalls: `wp09.train.monitor_score` calls `criterion` with the monitor tool's per-view scores (fusion: direct mean MAE; hmm: observation+endpoint objective; expert/joint: MAE of mean). RCA classes: TRAINING_SETUP, SPLIT_CV, FUSION.

## wp05.quality
Measured defect fractions per `configs/quality.yaml` (`force_quality`, `image_quality`, `report_quality`); NaN = unknown, flagged not imputed. Pitfalls: Nonastreda timestamp-gap quality unknown; MATWI rails unknown. Tests: tests.test_wp05. RCA classes: PREPROCESSING, ENCODING.

## wp05.replay
Causal delivery of readings (`replay`, `Reading`, `Report`, `Event`, `View`, `Sampler`, `Packet`); `training_view(seed, outer, inner, epoch, tool)` draws the deterministic outage curriculum (policy feed/physical; natural / permanent / block / packet, probabilities ramping over the first 5 epochs to 0.4/0.3/0.2/0.1); SUBSETS = F, I, T, FI, FT, IT, FIT (evaluation-defining, protected by guard_tests); reports withdrawn when their force source is hidden; interaction requires two fresh sources from different physical sources (rare on Nonastreda). Delays count logical operations.
Invariants: nothing from the future; identifiers stay outside model inputs. Pitfalls: view key includes sha of outer-train and fit units (`digest`). Tests: tests.test_wp05 OutageReplay. RCA classes: TRAINING_SETUP, FUSION, DATA_LIMITS.

## wp06
Not a package (no `__init__.py`): the wp06 modules are namespace members. Contents: the integrated model (`model`) plus development pilots.

## wp06.audit
Independent probability arithmetic and fixture checks on selected outputs (CLI, dev). RCA classes: INFRASTRUCTURE.

## wp06.audit_multimodal_history
Paired score aggregation on real development landmarks (dev; tool as sampling unit). RCA classes: SPLIT_CV.

## wp06.forecast_development
Replays a development prefix with the fit that excluded the tool (dev only). RCA classes: SPLIT_CV.

## wp06.forecast_multimodal_history
One real pass forecast from the multimodal development checkpoint (dev). RCA classes: INFRASTRUCTURE.

## wp06.forecast_real_force
Evaluates a real-force development checkpoint on a chronological prefix without loading targets (dev). RCA classes: INFRASTRUCTURE.

## wp06.lifetime_readout
`LifetimeReadout`: conditional remaining-time readout (elapsed + neural mean) for frozen WP06 development forecasts, `fit`/`calibrated_fit`/`predict`. Used by wp07 nested selection and `wp07_repair.warning`; not in WP09 fits. RCA classes: CALIBRATION_UNCERTAINTY.

## wp06.model
`Integrated(mean_lifetime, fallback, arm, regimes, source_components=(fusion, basis))`: fusion frozen and eval (`requires_grad_(False)`), `hmm` = FactorialHMM, `trunk` (Linear 139->64, GELU, dropout 0.1, float64), 4 `heads` (lognormal mixture params per state), `forward_sequence`, online `step`/`start_tool`/`close_tool`. `objective(out, remaining, mask, gap, phase)`: hmm = observation NLL + exact endpoint likelihood + 1e-4 x regulariser; expert = mixture NLL + 0.1 Huber; joint = hmm + expert. `quantiles`, `passage_summary`. Mean lifetime for rate init = mean fit-tool endpoint (`life` in wp09.train).
Invariants: targets enter the loss only after causal inference; endpoint kinds exact/interval/censored. Pitfalls: `Integrated(source_components=None)` loads pinned WP05 artifacts (not used by WP09). Tests: tests.test_wp06. RCA classes: MODEL, ARCHITECTURE, CALIBRATION_UNCERTAINTY.

IT-002 fused run: `objective(..., consistency=0, late=0, late_s=600)` adds `extra_terms` to the expert loss (expert and joint phases): consistency x Huber(change in point error between consecutive labelled events) = Huber(yhat_t - yhat_{t-1} + dtau) and late x Huber(max(0, yhat - y)) for y <= late_s. Arms A1rwT/A1rwTC set them via options clock_consistency/late_overestimation (wp09.train step); A1rwTC also carry_forward (wp05.fusion.Fusion.carry).
RCA IT-004: `Integrated(..., extra=k)` widens the trunk input by k zero-initialised columns; optional `wear_state` (wp09.wear_state.WearState, set after construction). With it, `_encode` returns 9 items (+ h, times, active) and `predict` adds `wear_state.to_cond(desc)` to the interval conditions and the packet conditions (rate-dependent HMM transitions, also in the forecast generator) and concatenates the descriptors to the trunk history. Streaming `step` refuses a wear_state model (needs whole causal sequences).

## wp06.multimodal_features
Development extraction of image and report embeddings (`report_text(log_rms)`: force sentence of per-axis RMS ranges, `canonical`, `main`); `configs/real-multimodal-history.json`, OUT `artifacts/real-multimodal-history` (rebound to `artifacts/wp09-multimodal` by wp09.paths). `report_text` is the "reviewed force sentence" that `wp09.maintenance_log.rewrite_reports` must reproduce before replacing reports. RCA classes: ENCODING, PREPROCESSING.

## wp06.native
CPU native-format integration fixture with deterministic stand-in encoders (`native`, `converted`, `run`). Test infrastructure. RCA classes: INFRASTRUCTURE.

## wp06.real_development
Frozen WP06 diagnostic on outer-fold-zero development tools only (`force_events`, `main`); CACHE rebound by wp09.paths. Pitfall: outer fold 0 development tools were already studied (PIPELINE §6). RCA classes: SPLIT_CV, DATA_LIMITS.

## wp06.repair_development
Paired source-development test excluding whole physical tools (`forecasts`, `metrics`); `configs/real-development-repair.json`. Dev. RCA classes: SPLIT_CV.

## wp06.restart
Reconstructs interrupted optimizer runs in a clean CPU process (dev). RCA classes: INFRASTRUCTURE.

## wp06.run
CPU integration pilot (`bundle`, `main`); `configs/wp06.json`; artifacts `artifacts/wp06`, `artifacts/wp05/F1*.pt`. Dev. RCA classes: TRAINING_SETUP.

## wp06.summarize_multimodal_seeds
Summarises two paired development seeds, tool as sampling unit (dev). RCA classes: SPLIT_CV.

## wp06.train_multimodal_history
Development fits with trailing-median force history and optional inspection/report tokens; `multimodal_events(ds, series, manifest, through_event)` is what `wp07_repair.inputs.events_for` builds on (its OUT/canonical are rebound by wp09.paths). `ThreeWindowModel`, `history3`. RCA classes: ENCODING, PREPROCESSING.

## wp06.train_real_force
Real force-only development pilot (`RealForce`, `run_fold`, `lag_features`, `packets`); `configs/real-force-training.json`. Dev; imported by wp07 modules. RCA classes: TRAINING_SETUP.

## wp07
Not a package (no `__init__.py`). Source-development evaluation modules (audit, nested selection, verify); not part of WP09 fits but code is frozen by wp09.freeze.

## wp07.audit
Audits development data identities, nesting, weights, late-life errors, interval scoring (CLI). RCA classes: SPLIT_CV, CALIBRATION_UNCERTAINTY.

## wp07.nested
Fixed source-development nested selection and calibration check (`weighted_q`, `elapsed_predictions`, `score`); `configs/wp07.json`; artifacts `artifacts/wp07`. RCA classes: SPLIT_CV, CALIBRATION_UNCERTAINTY.

## wp07.verify
Fails if registered evidence dependencies changed (`check_dependencies`; `configs/wp07-dependency-lock.json`). RCA classes: INFRASTRUCTURE.

## wp07_repair
Not a package (no `__init__.py`). Repair source-development modules; `inputs` and `warning` are consumed by WP09.

## wp07_repair.evaluate
Audit and summary of locked source-development warning comparisons (`independent_cut`, `score`, `paired`, `summarize`). Dev. RCA classes: CALIBRATION_UNCERTAINTY.

## wp07_repair.features
Builds measured quality + frozen Mantis force inputs (`main`, extractor `OUT`, `MM`, `canonical`, `snapshot`); the file starts with a UTF-8 BOM, so codemap.py reports `PARSE ERROR invalid non-printable character U+FEFF` for it (import works; the file is hash-pinned by the freeze and `wp07_repair.inputs.events_for` checks `manifest["extractor"] == sha(wp07_repair/features.py)`). Never re-encode it without re-extracting (manifest hash). WP09 rebinds `rf.MM`, `rf.canonical`, `rf.OUT`, `rf.CLOCK`, `rf.snapshot`. RCA classes: ENCODING, INFRASTRUCTURE.

## wp07_repair.forecast
Reproduces a held-development prefix and calibrated diagnostic probabilities (`forecast`); `configs/wp07-repair-prefix.json`. Dev. RCA classes: INFRASTRUCTURE.

## wp07_repair.geometry
Reconstructs actual chunk coverage from authenticated native files (dev audit). RCA classes: ENCODING.

## wp07_repair.guard
`verify()` checks the development run identity against `configs/wp07-repair-code-lock.json`. RCA classes: INFRASTRUCTURE.

## wp07_repair.inputs
`Conditions(nn.Module)` (16-d context from 3 standardised settings + known flags + material embedding; Nonastreda all unknown), `events_for(ds, s, through_event)` -> {tool: [Event]} with real Mantis tokens, measured quality, reports; verifies manifest (`extractor`, `upstream`, `release`) and sha of every force/quality `.npz`; asserts report parents/captures. `wp09.train.device_conditions` subclasses `Conditions`.
Pitfalls: raises "Incompatible real-feature manifest" after any change of `wp07_repair/features.py`, the multimodal manifest (e.g. maintenance re-embedding after mantis extraction order) or the release id. RCA classes: ENCODING, PREPROCESSING, ADAPTATION.

## wp07_repair.train
Source-only matched repair fits for A0/A1/A2 (`run`, `optimizer`, `update`, `check_saved`); `configs/wp07-repair-*.json`. Dev; its trainer is the ancestor of `wp09.train`. RCA classes: TRAINING_SETUP.

## wp07_repair.warning
Five-minute CTMC warning policy (`risk300`, `neural_risk300`, `threshold`, `issue`, `rates`); `OUT=artifacts/wp07-repair` is rebound to the Mantis caches by wp09.paths. `wp09.train.calibration` and `forecast` call `risk300`/`neural_risk300`/`threshold` (horizon 300 s, `warning_horizon_s`). RCA classes: CALIBRATION_UNCERTAINTY.

## wp09
Package marker: WP09 final protocol (all-tool label-free features, sealed or unsealed outer-fold training, locked scoring). Protected inside it: `score.py`, `recompute.py`.

## wp09.diagnose
Post-run health report (`report`, `markdown`, `kind_of`): inventory, warnings by kind, convergence (ceiling hits), gradients, overfitting (generalization ratio), forecasts, fusion (F1 interaction, gate weights, A1r reference coverage), bag vs refit, hardest tools. Reads current-freeze fit and study results; writes `artifacts/wp09/score/diagnostics.{json,md}`; always exit 0 (not a gate). Tests: tests.unit.test_wp09_diagnostics, test_wp09_e2e. Pitfalls: does not report A1rw wear head or sensor results (stored in result keys `wear_auxiliary`, `wear_sensor`). RCA classes: OVERFITTING, UNDERFITTING, TRAINING_SETUP.

## wp09.ensemble
Idea 1: equal-weight mixture of the 4 inner fits + refit (`member_outputs`, `mixture`, `ensemble`, `inner_members`); `<arch>+bag`; mean/first-passage/risk averaged, quantiles of the pooled mixture; uncalibrated, no thresholds. `main --write` recomputes all 88 views on the local CPU (GPU-trained weights agree to about 1e-4 relative). `wp09.train._run_locked` runs it after the refit is on disk; a failure is recorded in `result["ensemble"]["error"]`, never discards the refit. Tests: tests.unit.test_wp09_ideas Bag, tests.unit.test_wp09_e2e. RCA classes: OVERFITTING, CALIBRATION_UNCERTAINTY.

## wp09.extract
Label-free all-tool extraction. `STAGES = descriptors, multimodal, maintenance, mantis`; `main` runs each missing stage in its own subprocess (`--stage`); `done(name)` for `maintenance` compares only `maintenance_log.version == "maintenance-log-v1"` in the multimodal manifest (changed `style` or code does not trigger re-embedding even though the manifest records both); `maintenance` must precede `mantis` (text-quality features read the reports). Writes `artifacts/wp09-features.json`. Config: `maintenance_log.enabled`, `run_datasets`.
Pitfalls: any re-extraction changes the freeze; descriptor cache must match the overlay inputs; CPU only. RCA classes: ENCODING, PREPROCESSING, INFRASTRUCTURE.

## wp09.fewshot
Studies (`configs/wp09.json` studies, adaptation): MATWI cross-material (shots 0-3; not run: `run_datasets=["nonastreda"]`) and Nonastreda learning curve (sizes 2, 4, 7; 15 study fits, arch A1, seed 0, fixed monitor, nested fit sets). `load(ds, sp)` reads targets of fit and monitor tools only; `run`, `adaptation_summary` (identical points, operation >= 13), `study_summary`, `score` (needs `configs/wp09-unlock.json` only when sealed). Target-exposed adaptation (bias / finetune 30 steps lr 3e-4 / label_endpoint, shots 3,5,10, embargo 2) lives in `wp09.train.fit_and_forecast.adapt`. Tests: tests.unit.test_wp09_fewshot. RCA classes: DATA_LIMITS, ADAPTATION, SPLIT_CV.

## wp09.freeze
Writes `configs/wp09-freeze.json`: sha256 of every `.py` under wp01, wp02, wp03, wp04, wp05, wp06, wp07, wp07_repair, wp09; the 11 listed configs; release CURRENT.json + release.json; the `release_overlay` files (`paths.LABEL_OVERLAY`); all descriptor `.npz`, multimodal and Mantis caches. `main` verifies each artifact before writing. Not frozen: tests, slurm, tools, rca_analysis; `wear.json` and `labelsets/.../targets.json` are covered only through their SHA inside the frozen `configs/wp09.json`.
Pitfalls: any code or config edit invalidates all fits (`check_freeze`); results of another freeze are rejected by refit, score and jobs.finished. RCA classes: INFRASTRUCTURE.

## wp09.inspection
Separately reported inspection-informed first passage (IT-003) and, with `predict_readings`, the sensor-informed mode (IT-004). `fit_prior` (c-grid 0.5..2.0 time transform, per-tool OLS lines, population prior, reading noise, diffusion), `posterior`, `rul_quantiles` (inverse Gaussian, 400 draws, 10-90% interval), `forecast_tool` (a reading is released by the inspection event after its pass end, used only at strictly later pass ends), `threshold(targets)` (needs single `threshold_um`), `run`, `tool_metrics`, `summary(mode, outer)`. Output `artifacts/wp09/inspection/<mode>/<ds>/fold<k>/<role>.json`.
Invariants: priors from the role's training tools only (readings up to their endpoint); predicted tools contribute only their own past readings; `y` stored for refits only if `seal_test=false`. Pitfalls: reads full `targets.json` (including test-tool labels) to attach `y`; `summary --outer` is not guarded in code (milestone rule is procedural); output not tagged by freeze. Tests: tests.unit.test_wp09_inspection. RCA classes: DATA_LIMITS, MODEL.

## wp09.jobs
Planning/execution: `configs()` = run_datasets x folds x architectures (A1c only MATWI) x seeds = 45 Nonastreda configurations (9 arms since IT-003); `plan` (LPT packing, `ARCH_FACTOR` A1rw 1.2 = A1r + wear head, `REFIT_FACTOR` 1.4, `CONTENTION` 1.3, immutable named plans), `missing` (`--only-missing`), `run_fit`, `run_element` (resume: skips fits finished under the current freeze), `pilot`, `status`. Env `P14_DEVICE`, `P14_THREADS`, `SLURM_ARRAY_TASK_ID`. `PRIORITY` A1, A1r, A1rw, A2, A0, A1c.
Pitfalls: cost model does not include the in-fit LoRA sensor (GPU time of A1rw inner/refit fits) while `slurm/wp09_gpu.sbatch` has `--time=04:00:00` with 8 fits per A100. Tests: tests.unit.test_wp09 Packing, test_wp09_fewshot Planning (25 configurations incl. A1rw). RCA classes: INFRASTRUCTURE.

## wp09.life_thirds
Life-third report (IT-005): `thirds_of(rec, life)` (neural `mean`, `passage`, elapsed control `max(life - tau, 0)`; third = tau/(tau+y)), `collect(outer)` (inner*.json by default, refit.json with `--outer`), `equal_tool`, `report`, `markdown`; also reads inspection results. Output in `artifacts/wp09/score`. Pitfalls: `--outer` reads outer-test results (milestone only, not enforced in code); uses `r["life_s"]` of each fit as elapsed control. Tests: tests.unit.test_wp09_life_thirds. RCA classes: UNDERFITTING, DATA_LIMITS.

## wp09.maintenance_log
Maintenance-log report text (IT-006). `photo_stats` (7 stats: chip brightness/dark fraction/saturation/edges, work texture/grey SD/brightness; NaN when missing), `describe` (numbers) / `describe_words`, `tool_logs(events, force_text, photos, style)` (entry at pass end i: reviewed force sentence + "Maintenance log: pass n, cumulative cutting time t s." + previous released pass's statistics relative to the median of released photos at operations <= 4; "No chip or workpiece photo logged yet." before the first release; only passes with a force sentence get a log), `tool_photos` (Nonastreda only; photo sha verified against raw MANIFEST), `rewrite_reports` (asserts reports equal reviewed force sentences, aborts on `FORBIDDEN` words wear/um/rul/remaining/endpoint/dull/failure/label, <=256 tokens, re-embeds with pinned Qwen, repins manifest with `maintenance_log={version, style, code_sha256}`). `VERSION="maintenance-log-v1"`, config `maintenance_log.enabled=true`, `style="numbers"`.
Invariants: photo released by its own inspection event; no identifier/wear/label text. Pitfalls: pass count and cumulative tau are in the text (exposure information the model already has); MATWI has no chip/work photos. Tests: tests.unit.test_wp09_maintenance_log. RCA classes: ENCODING, DATA_LIMITS, PREPROCESSING.

## wp09.pack_data
Packs exactly the raw files the release (and overlay) references for upload to Ruche (`referenced`, `main`). Pitfall: with the overlay the later passes are included. RCA classes: INFRASTRUCTURE.

## wp09.paths
Redirects reviewed extractors/event builders to all-tool caches (`use_all_tool_caches(extraction)`, `descriptor_cache`, `canonical_all`, `AllToolRelease`, `all_units` asserts folds partition tools and each tool is tested once, `raw_root` = `$P14_DATA`, `hub_snapshot(kind)` checksum-verified encoders, `run_datasets`, `manifest`). Overlay: `release_overlay()` + `_read_with_overlay` replace `Release.read` at import (every wp09 entry point imports this module); inputs overlay must contain every release event byte-identically and the same tools; targets overlay must have one landmark per (overlaid) input event and the release's tools; both SHA-256 pinned. `wear_readings(ds)` returns all tools' raw readings (callers must restrict to fit tools). Config keys: `release_overlay.nonastreda.{inputs.json,targets.json}` (sha c8579ae4..., c22b510d...), `wear_auxiliary.readings.nonastreda` (sha 70dbccaf...), `run_datasets`.
Pitfalls: module-level monkey patching; `wp09.paths` must be imported before any Release read in a new entry point; LABEL_OVERLAY name kept for freeze/tests. Tests: tests.unit.test_wp09_paths. RCA classes: INFRASTRUCTURE, DATA_LIMITS, SPLIT_CV.
RCA IT-004 (owner Q-009, protocol v8): the release overlay may also serve `<ds>/folds.json` (key without clock). `check_folds` verifies every release tool is tested once, train/test partition each fold, 4 inner rotations inside the training tools. Nonastreda uses `labelsets/nonastreda-loto-v1/folds.json` (leave-one-tool-out, built by rca_analysis/build_loto_folds.py); MATWI keeps the release folds.

## wp09.prefetch
Downloads the three pinned encoders into `$HF_HOME` (Ruche LOGIN node only; refuses compute nodes via SLURM_JOB_ID); `configs/encoders.json`. Tests: tests.unit.test_wp09. RCA classes: INFRASTRUCTURE.

## wp09.recompute
PROTECTED. Independent pure-Python recomputation of completeness, MAE, RMSE, near-end MAE, NLL, raw/calibrated coverage, interval score and the selected arm; must agree with score within 1e-9. Uses its own `selection(ds)`. Tests: tests.unit.test_wp09_e2e. RCA classes: CALIBRATION_UNCERTAINTY.

## wp09.reference
A1r: per-token causal early-life references (operations <= Q=4, strictly before event t, frozen after op 4, tool-balanced fit-tool fallback `fallback`), `prefix_reference`, `pack_ref`, `RefAdapters` (relative token `W clip(scale(x) - scale(ref), +-10 sd)` + kind/status embeddings; +384 parameters), `RefFusion`, `make_fusion(arm, options)` (A1r and A1rw: `options["embedding_reference"]`), `pack_for`. Must be rebuilt inside every outage view; `RefFusion` is not streamable. Tests: tests.unit.test_wp09_ideas, LifecycleA1r in test_wp09_e2e. RCA classes: ENCODING, ADAPTATION, FUSION.

## wp09.reforecast
Rebuilds a finished fit from its `.pt` (weights, observation_map, conditions) on CPU and forecasts again without re-fitting (`rebuild`, `forecast`, `views`). Pitfall: wear head and sensor are not part of the .pt (not needed for forecasts). Tests: tests.unit.test_wp09_e2e. RCA classes: INFRASTRUCTURE.
RCA IT-004: `rebuild` recreates the wear-state module (extra trunk inputs, WearState with the saved head shape) for `wear_state` arms before loading the weights; tools/rca/leakage_probe.py depends on it.

## wp09.score
PROTECTED. inner scope: equal-tool inner OOF MAE of the neural mean per (ds, fold, arch) over ALL registered architectures (incl. A1rw), and the selected architecture (lowest, seed-averaged). test scope (unsealed run, no unlock): per-tool metrics, controls (constant, elapsed life, three ridge probes fitted on the fold's outer-training tools), paired bootstraps (pairs A1-A0, A2-A1, A2-A0, A1c-A1, A1r-A1, and `<arch>+bag` vs `<arch>`; no A1rw-A1r pair), outage views, worst view, section 19 G2 target-exposed diagnostic. RMSE = sqrt(mean tool MSE). Requires a complete refit set (`len(configs())`) and one freeze. `P["near_end_s"]=600`, `warning_horizon_s=300`.
Pitfalls: only current-freeze inner rows are used for selection; collect scans `P["architectures"]`. Tests: tests.unit.test_wp09, test_wp09_e2e, test_wp09_ideas. RCA classes: CALIBRATION_UNCERTAINTY, SPLIT_CV.

## wp09.train
Entry `python -B -m wp09.train <ds> <fold> <arch> <seed> <role>`; refuses to run unless the freeze matches (`check_freeze`). `load_outer` reads targets of OUTER-TRAINING tools only (raises when the descriptor cache event ids differ from the inputs in force, or any endpoint is not exact). `roles_split`: inner r -> validation group from the release, monitor = first remaining tool in sha256('wp09-monitor|ds|k|r|tool') order, fit = the rest; refit -> all training tools, predicts test tools. `fit_and_forecast`: phases with per-phase AdamW (+5% warmup, cosine over the ceiling), clip norm 1, `tools_per_update=2`, patience 10 on the monitor's outage-suite criterion, best-state restore; training and monitor traces drop events at/after the tool's endpoint (`get(..., train=True)`: `time < endpoint_s`); `WARN` thresholds (vanishing_grad 1e-8, overfit_rise 0.2, generalization_ratio 2.0, flat_forecast 0.02, collapse 0.99); `fit_diagnostics`; per-tool adaptation diagnostic (unsealed; inner validation tools and refit test tools); `check_forecast` fails loudly on invalid forecasts. A1rw: wear head on `h` (fusion phase, Huber, weight 0.2, fit-tool readings only, `wear_auxiliary` info in the result) and `maybe_run_sensor` after the forecasts (IT-007). `refit_epochs` = median (half up) inner best epochs (refit has 8 tools = 4 updates/epoch vs 3 in inner fits). `calibration` = smallest interval scale with 90% equal-tool inner OOF coverage (capped at 3.0, flagged) and CTMC/neural warning thresholds. Results are written atomically with `.pt` weights; per-fit lock; `inner_results` rejects other freezes and other devices. `UNKNOWN_CONTEXT` for condition dropout (A1c). Env: `P14_DEVICE`, `P14_THREADS`, `P14_SENSOR_CPU`.
Pitfalls: CPU vs GPU fits differ numerically; `label_scope` stored = all outer-training tools (also for inner fits, where it includes validation tools: not the training scope, use `fit_scope`/`monitor_scope`); the refit stores `y` of test tools when `seal_test=false`; sensor result files are shared across runs.
Tests: tests.unit.test_wp09, test_wp09_e2e, test_wp09_fewshot, test_wp09_wear_aux, test_wp09_sensor_in_fit. RCA classes: TRAINING_SETUP, SPLIT_CV, OVERFITTING, UNDERFITTING, HYPERPARAMETERS, CALIBRATION_UNCERTAINTY, ADAPTATION.
RCA IT-004 options (arm A1rwW): `wear_increment` (fusion phase: Huber of predicted vs measured wear increments between consecutive labelled readings of a tool), `wear_state` (WearState on the core, fleet prior rate = mean measured slope of the FIT tools, trained in hmm/expert/joint at the trunk lr), `stage_wear` (hmm and joint phases: cross-entropy of the filtered stage marginal against the wear band of the FIT tools' readings; band edges = quartiles of readings below 110 um). All need wear_auxiliary > 0.

## wp09.life_filter
RCA IT-005 (owner options 1+2, 2026-12-09): learned recursive life filter L_t = L_{t-1} + g_t (tau_t + raw mean_t - L_{t-1}), L_0 = fleet mean life of the FIT tools, RUL = max(L_t - tau_t, 1 s); gain from fresh flags, stage probabilities, log cv, log1p(dt), wear-state descriptors (init 0.3). `Integrated.predict` shifts every mixture component's mu by log(filtered/raw), so the neural mixture is kept; output `life_gain`. Trained in expert and joint phases (trunk lr). Arm A1rwWF = A1rwW + life_filter. Jitter decomposition behind it: head-input changes 73% vs stage switching 27% of squared forecast change (A1rw inner). Tests: tests/unit/test_wp09_life_filter.py.
Pitfall (IT-006): padding events have times 0, so dt = diff(times) is large and negative there; the filter clamps dt >= 0, builds its gain features from detached, finite values, zeroes features and gain at invalid events and uses the raw mean only where valid, because torch.where passes NaN back from the unselected branch (IT-005 A1rwWF: non-finite gradient at the first expert step). Regression test: test_padded_batch_has_finite_gradients.

## wp09.wear_state
RCA IT-004 (owner direction 2026-12-09): causal wear-state descriptors from the frozen fusion-phase wear head: exponentially forgetting least-squares level and rate shrunk toward the fleet prior rate (learned tau, kappa), time to 110 um, learned cumulative damage integral (starts as elapsed time). Feeds HMM transition conditions (zero-init `to_cond`) and the RUL trunk. Tests: tests/unit/test_wp09_wear_state.py.

## wp09.wear_sensor
LoRA-fine-tuned DINOv2 flank-wear sensor (IT-004/IT-007), a SEPARATE model: `LoRALinear` (exact at init, B=0), `add_lora` (attention query/value by name across transformers layouts; 24 wrapped), `Sensor` (head on [CLS, mean patch]), `photos(ds)` (inspection-event photos with sha), `train_sensor` (tool-balanced Huber on wear/100, jitter 8 px, early stop on monitor MAE, patience 5, max 30 epochs, `CFG`: rank 8, alpha 16, lr LoRA 1e-4 / head 1e-3, wd 0.01, batch 16, seed 0), `role_scopes` (same scopes as wp09.train.roles_split), `run_role` (writes `artifacts/wp09/wear_sensor/<ds>/fold<k>/<role>.json` with estimates for every tool and inner validation errors), `refit_epochs` (median best epoch from the `inner*.json` files found on disk), `sensor_forecasts` (reading noise widened by sensor monitor MAE x sqrt(pi/2); refit uses the mean inner monitor MAE), `forecasts_from_outputs` (collect step: globs every `fold*/*.json`).
Invariants: trains on FIT tools' photos only; validation/test tools only predicted. Pitfalls: outputs are not keyed by freeze or architecture, `slurm/run_all.sh` moves only `artifacts/wp09/fits` aside, so stale sensor files from an earlier run can feed `refit_epochs` and the collect step; the hyper-parameters are not in `configs/wp09.json` (text only). Tests: tests.unit.test_wp09_wear_sensor, test_wp09_sensor_in_fit. RCA classes: ENCODING, ADAPTATION, DATA_LIMITS, INFRASTRUCTURE.

## scripts.wp09_gate
Mechanical WP09 entry-gate check (contract 9.1, 12, 14, 20 stage J); reads `configs/wp09-freeze.json`, release.json, status files; reads no targets or scores. RCA classes: INFRASTRUCTURE.

## slurm.collect_wp09.sh
Collect step (cpu_short): `wp09.jobs status`, `wp09.diagnose` (never fatal), inline integrity check (freeze, sealed flag, no labels in sealed output, label_scope vs query_scope on refits, bag complete with 5 members, A1r has `embedding_reference` — NOT checked for A1rw, single device), then non-fatal `wp09.inspection run/summary`, `wp09.wear_sensor forecasts`, `wp09.inspection summary --mode sensor`, `wp09.life_thirds`; tars fits, jobs, logs, freeze, caches, score, inspection, wear_sensor. Exit status = integrity result. RCA classes: INFRASTRUCTURE, SPLIT_CV.

## slurm.cpu.sbatch
Generic CPU job (cpu_short, 4 CPUs, memory 16G per job (not per CPU; callers override it, e.g. extract 32G), 1 h; `--export=NONE`) running its command after `source slurm/env.sh`; used for extract, prepare (freeze + `unittest discover tests/unit` and `tests`), collect. RCA classes: INFRASTRUCTURE.

## slurm.env.sh
Loads module anaconda + conda env `p14`; sets `P14_DATA`, `HF_HOME`/`HF_HUB_CACHE`, offline flags in jobs, thread env (`P14_THREADS` default 2). RCA classes: INFRASTRUCTURE.

## slurm.gpu_check.sbatch
gpu_test partition, 30 min: CUDA matmul check and `tests.unit.test_wp09_e2e.Gpu` (reproducibility, CPU = GPU forecasts). Training waits for it. RCA classes: INFRASTRUCTURE.

## slurm.run_all.sh
Whole-run dependency chain: extract (cpu_med, 2 h) -> [gpu_check] -> prepare (freeze, all unit tests) -> training array (gpua100, `--workers 8 --elements 4`, `%4`; cpu mode `--per-config`, `%30`) -> collect (afterany). Removes the old freeze and moves `artifacts/wp09/fits` aside; does not move `artifacts/wp09/wear_sensor` or `artifacts/wp09/inspection`. No separate sensor job since IT-007. Refuses to submit when p14-* jobs are queued. RCA classes: INFRASTRUCTURE.

## slurm.status.sh
Read-only overview (squeue, `wp09.jobs status`, failed fits, log errors). RCA classes: INFRASTRUCTURE.

## slurm.submit_wp09.sh
Resubmits only the training array + collect with `--only-missing` after checking the freeze; clears stale `.lock` files; same device mode as the first run. RCA classes: INFRASTRUCTURE.

## slurm.wear_sensor.sbatch
Standalone GPU job (gpua100, 6 h) `wp09.wear_sensor run` + `wp09.inspection summary --mode sensor`. No longer submitted by run_all.sh since IT-007 (kept for reruns; would retrain sensors outside the fits). RCA classes: INFRASTRUCTURE.

## slurm.wp09.sbatch
One CPU array element (cpu_med, 8 CPUs, 3 h): `wp09.jobs run --plan <plan> --element $SLURM_ARRAY_TASK_ID --workers cpus/2`. Resumable. RCA classes: INFRASTRUCTURE.

## slurm.wp09_gpu.sbatch
One GPU array element (gpua100, 8 CPUs, 4 h): `P14_DEVICE=cuda`, `P14_THREADS=1`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, 8 fits per A100, GPU sanity check names a bad node. A1rw fits additionally train the LoRA sensor on the same GPU. RCA classes: INFRASTRUCTURE, TRAINING_SETUP.

## tests
Package marker. Run: `python -B -m unittest discover -s tests/unit` and `-s tests` (the prepare job runs both after the freeze).
Pitfall (IT-007): tests run inside SLURM jobs whose environment comes from `slurm/env.sh` (HF_HOME, HF_HUB_CACHE, SLURM_JOB_ID/ARRAY_TASK_ID). A test that fakes the HF cache must clear HF_HUB_CACHE (hub_snapshot reads it first), and a test of `wp09.train.acquire` must pin `train.slurm_task` (one task reclaims its own lock as a requeue).

## tests.test_real_readout
`wp06.lifetime_readout` units in seconds and calibration group exclusion. RCA classes: CALIBRATION_UNCERTAINTY.

## tests.test_wp01
Lifecycle arithmetic (gap/copy/endpoint), future-duration independence, global quarantine, interior-fault rejection, MATWI age/end boundary, split permutation and nested holdout. RCA classes: SPLIT_CV, DATA_LIMITS.

## tests.test_wp02
Physical descriptors (constant, tones, alias control, no gap bridging, first-4 prior-only), equal-tool moments/fallback, support-access spy. RCA classes: PREPROCESSING.

## tests.test_wp03
HMM numerics: gradient, rare multi-jump, enumerated filtered/smoothed/endpoint paths, endpoint units/censoring, interval evidence, gradcheck, first-passage Erlang schedule. RCA classes: MODEL.

## tests.test_wp04
Encoder contracts: prefix clock/gaps/hidden channels, spatial pooling/last_valid, tool-balanced fold scales and masks, atomic cache. RCA classes: ENCODING.

## tests.test_wp05
OutageReplay (RNG, delayed reports, quality, delays/blocks/resume) and FusionInvariants (source-balanced whitening, zero-time, padded NaNs, outage keeps history and rebuilds reference). RCA classes: FUSION.

## tests.test_wp06
Integrated model: moments/quantiles, online single emission, mixed endpoint/censored loss, future packet cannot change earlier gradients. RCA classes: MODEL.

## tests.unit.synthetic_wp09
Helper: tiny synthetic tools in exact WP09 trainer formats (`tool`, `cohort(n_tools, matwi_like, n_pass)`: fold, series, tails, labels, events). Not a test. RCA classes: INFRASTRUCTURE.

## tests.unit.test_missing_modality_fusion
Adversarial missing-modality checks through TokenAdapters -> Fusion F0/F1: absent content has no influence/gradient, stale history not fresh, F1 interaction off below two fresh modalities, masked tokens excluded, padding supplies no evidence, hidden force axis. RCA classes: FUSION, ADAPTATION.

## tests.unit.test_wp03_forward_only
IT-005: Q rates never point to an earlier stage and exp(Q dt) puts no mass on earlier stages for random parameters/conditions (mutation check documented in DECISIONS.md). RCA classes: MODEL, ARCHITECTURE.

## tests.unit.test_wp09
Scopes (folds partition, roles, all-tool release), Packing (LPT, per-config plan, refit waits, failed fit blocks refit), Calibration (interval scale reaches nominal), Scoring (lock, unlock names freeze, unsealed scoring, RMSE definition, NLL vs scipy, hand metrics), Freeze, ReviewFixes (locks, freeze isolation, resume, immutable plans), RucheEncoders (hub snapshot, prefetch). RCA classes: SPLIT_CV, CALIBRATION_UNCERTAINTY, INFRASTRUCTURE.

## tests.unit.test_slurm_memory
IT-000 (RCA loop): every batch script that a submitter (tools/rca/stage.py, slurm/run_all.sh, slurm/submit_wp09.sh) calls with a per-job memory option must declare memory per job, not per CPU or per GPU (the scheduler refuses both). RCA classes: INFRASTRUCTURE.

## tests.unit.test_wp09_diagnostics
`check_forecast` raises on non-finite/non-positive/crossed quantiles/weights; warning kinds counted together. RCA classes: INFRASTRUCTURE.

## tests.unit.test_wp09_e2e
End-to-end synthetic lifecycle: each role writes JSON + .pt, refit at median inner epochs, 88 views on refit and 16 on inner, resume skips, reforecast reproduces, bag equals members' average, score reports bag, recompute agrees, diagnostics recorded; LifecycleA1r; GPU reproducibility and CPU=GPU (skipped without CUDA). Note `test_report_labels_cannot_change_any_forecast` lives in test_wp09_fewshot and is torch-version sensitive (DECISIONS IT-002). RCA classes: TRAINING_SETUP, INFRASTRUCTURE.

## tests.unit.test_wp09_fewshot
RulFuseAudit (missing force gives no HMM evidence, old photo not fresh, refit never selects a checkpoint), Unsealed (labels cannot change forecasts), gradient diagnostics, condition dropout (A1c deterministic, MATWI only), Adaptation (only labels up to operation k; label_endpoint reveals lifetime), Studies (nested splits, target never seen), Planning (25 Nonastreda configurations incl. A1rw plus 15 study fits). RCA classes: SPLIT_CV, ADAPTATION, DATA_LIMITS.

## tests.unit.test_wp09_ideas
Reference rule (median of first-4-op earlier readings, current event excluded, frozen after op 4, hidden modality excluded, tool-balanced fallback), RelativeTokens (offset cancels exactly, clip +-10, 384 parameters), Bag (moments, Jensen, member agreement), Registration of A1r and bag. RCA classes: ENCODING, ADAPTATION, OVERFITTING.

## tests.unit.test_wp09_inspection
IT-003: forecast uses only readings before the pass end, released by inspection, first pass end uses prior only, known-answer noise-free linear wear, prior from training tools only, life-third metrics. RCA classes: DATA_LIMITS.

## tests.unit.test_wp09_life_thirds
IT-005: thirds by fraction of life, missing labels skipped, inner only by default, equal-tool averaging. RCA classes: DATA_LIMITS.

## tests.unit.test_wp09_maintenance_log
IT-006: entry uses only photos released before its pass end, no identifier/label/wear word, force grammar kept, only passes with force get a log, photo-free fallback, determinism, extraction stage (reports must equal reviewed sentences; mismatch aborts). RCA classes: ENCODING, PREPROCESSING.

## tests.unit.test_wp09_paths
Rebinding by `use_all_tool_caches` (`test_training_rebinding` needs Ruche feature caches), canonical_all order, LabelOverlay (class docstring still says `label_set`; overlay only inputs/targets, row alignment, release events byte-identical, changed file rejected, labels = endpoint - time on pass ends). RCA classes: INFRASTRUCTURE, SPLIT_CV, DATA_LIMITS.

## tests.unit.test_wp09_sensor_in_fit
IT-007: sensor only when the architecture asks, skipped on CPU unless enabled, inner trains with early stopping and refit uses median inner epoch, failure never fails the fit, `refit_epochs` median, A1rw registered with the sensor. RCA classes: ADAPTATION, INFRASTRUCTURE.

## tests.unit.test_wp09_wear_aux
IT-002: head uses fit tools' readings only, monitor and prediction readings never read (direct access audit), fit readings shape the fit, head beats the mean, control arm has no wear target. CPU fits are not bit-reproducible across calls (weights cannot be compared). RCA classes: ADAPTATION, OVERFITTING.

## tests.unit.test_wp09_wear_sensor
IT-004 mechanics on a tiny ViT stand-in: LoRA exact at init, only adapters train, injection finds q/v in both layouts, fails loudly without targets, sensor keeps only adapters and head. RCA classes: ENCODING.

## rca_analysis
Lab study package for the wear-threshold labels (`rca_analysis/tool_lab`); not imported by the WP09 pipeline; not frozen. `labelsets/nonastreda-wear-v1/VERIFY.json` and `rca_analysis/tool_lab/LABEL_REGISTRATION.md` describe its outputs.

## rca_analysis.tool_lab
Label construction and lab experiments (`labels_build`, `labels_alt`, `labels_eval`, `wear`, `smoothing`, `chip_work`, `dino_wear`, `log_text`, ...). Uses outer-fold-0 inner rotations only. Source of the wear-threshold label set, the maintenance-log evidence and the sensor idea; not part of any fit. RCA classes: DATA_LIMITS.

## rca_analysis.baseline_report
Builds docs/baseline/BASELINE_REPORT.md and baseline_inner_metrics.json from a harvested run's rca_metrics.json and
inner fit files (life thirds, wear-sensor validation). Outer-test numbers are copied from the M-001 record, never read
from test files. Login-node safe (JSON only).

## tests.unit.test_wp05_fusion_carry
IT-002 checks for `Fusion.carry`: off by default (also through make_fusion), a past photo is weighed with later force and F1 fires, carry is causal, never-delivered (outage) content has no influence/gradient, force+text in one event fire F1 without the independent-root flag. Reuses the batch helpers of tests.unit.test_missing_modality_fusion.

## rca_analysis.a1rw_data
Loader of the baseline run per-event forecasts (inner OOF over inner0..3, outer refit), elapsed control from each fit life_s, per-tool metric helpers. Documentation only (docs/a1rw); no pipeline effect.

## rca_analysis.a1rw_posthoc
CPU-only post-hoc corrections of A1rw (affine, elapsed blend, RUL-clock filter M3/M9, Kalman M7/M8), fitted per outer fold on inner OOF, chosen by nested inner LOTO; conformal interval scales from inner data. Writes docs/a1rw/posthoc.json.

## rca_analysis.a1rw_report
Full A1rw evaluation (point, percentage, tolerance, stage, per-tool, cluster bootstrap, intervals, quantile calibration, masking, inspection variants, operational policy, internals) and SVG figures into docs/a1rw.

## rca_analysis.a1rw_writeup
Renders docs/a1rw/A1RW_EVALUATION.md from metrics.json and posthoc.json.

## rca_analysis.svgplot
Dependency-free SVG line and bar charts (matplotlib is unavailable on Ruche).

## tests.unit.test_wp06_objective_terms
IT-002 fused run: wp06.model.extra_terms (clock-consistency Huber on consecutive error differences of labelled events; asymmetric late-overestimation Huber for y <= late_s) and its exact addition to objective (expert/joint phases only; zero weights = registered objective).

## rca_analysis.hmm_wear_poc
Labels-only proof of concept (2026-12-09, owner request): would anchoring CT-HMM stages to wear progress help RUL? Converts relative wear (w-w0)/(w_end-w0) (oracle: own final wear) and absolute wear (fleet mean final wear) to RUL by ratio (tau/p) and fleet-linear ((1-p)*fleet life) maps; compares with elapsed and A1rw outer on the same events. Writes docs/a1rw/hmm_wear_poc.json. No training, no compute beyond numpy.

## rca_analysis.final_compare / final_writeup / run_final_inner.sh / run_final_outer.sh / final_env.sh
IT-003 final evaluation. final_env.sh maps each arm fold to its proxy run (P14_FIT_SOURCES). run_final_inner.sh (lead): INNER_ONLY post hoc per arm (never opens refit files) + final_compare inner (selection table: candidate+M3 must beat A1rw+M3 inner MAE). run_final_outer.sh (OWNER-RUN, outer-test peek): full a1rw_posthoc + a1rw_report per arm into docs/final/<arm>/, final_compare all (paired tool bootstrap, per-tool, figures docs/final/fig), final_writeup -> docs/final/FINAL_MODEL.md. a1rw_posthoc/a1rw_report/a1rw_data are parameterised by REPORT_ARM, REPORT_OUT, P14_FIT_SOURCES, INNER_ONLY.
