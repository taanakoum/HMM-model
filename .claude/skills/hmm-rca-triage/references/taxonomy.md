# Root-cause classes for Project 14 (symptom -> discriminating test -> where -> typical fixes)

Use the class ids in `ledger.py open --class` / `hypo add --class`.

## PIPELINE_BUG (check first)
- Symptoms: invalid-number stops, flat forecasts, HMM stuck/backward, a tool far worse than all others, OOF MAE
  worse than constant, sudden change between runs with no intended cause, crosscheck MISMATCH.
- Tests: causality probe (rca_leakage.json); `wp09.reforecast --check`; per-tool label sanity (tau + y constant per
  tool = endpoint); event ordering by exposure; replay outputs of one tool under natural view; synthetic fixture with
  known truth.
- Where: wp05/replay.py (replay, training_view, View), wp07_repair/inputs.py (events_for), wp09/train.py
  (load_outer, roles_split, fit_and_forecast: get/batch/forecast), wp02/data.py (load_series, CLOCK).

## DATA_PREPROCESSING
- Symptoms: errors concentrated on tools with copied recordings / missing force; descriptor outliers; scaling
  blow-ups (A1r clip hits); differences between gap-aware and recorded clocks.
- Tests: per-tool error vs fraction of missing force; descriptor ranges per tool; adapter scale statistics fitted on
  fit tools only (CoordinateScale) vs the query tool; drop-one-tool influence.
- Where: wp02/features.py (60-value bank, prefix reference), wp04/adapters.py (CoordinateScale, TokenAdapters),
  wp09/extract.py, wp06/multimodal_features.py, configs/quality.yaml. Extraction-sensitive: changing these re-runs
  extraction (stage.py handles it) and needs a DECISIONS entry.

## ENCODING
- Symptoms: one modality's tokens dominate or never matter; A1r vs A1 differences; image tokens identifying tools
  (camera pose/lighting) rather than wear.
- Tests: per-modality ablation views (physical/subset/F, I, T, FI...); token variance between vs within tools;
  A1r reference status shares (fallback/partial/frozen); nearest-neighbour tool identification from early tokens.
- Where: wp04/encoders.py (frozen; never retrain), wp04/adapters.py, wp09/reference.py (A1r), wp07_repair/inputs.py
  (Conditions / condition embedding).

## SPLIT_CV
- Symptoms: large inner best-epoch spread; refit worse than inner fits; monitor rise after best; inner OOF and
  outer test disagree at milestones; calibration scale capped.
- Tests: best-epoch spread per phase; monitor curve noise vs improvement; recompute OOF with each rotation dropped;
  compare refit epochs rule alternatives on saved curves (no training).
- Where: wp09/train.py (roles_split, refit_epochs, calibration), wp05/pilot.py (criterion: EVALUATION-DEFINING,
  read-only), configs/wp09.json (patience, phase_ceilings). Never touch folds (release is locked).

## UNDERFITTING
- Symptoms: training-tool MAE close to prediction-tool MAE and both above elapsed; hit_ceiling high; losses still
  falling; tiny gradients (vanishing); flat forecasts.
- Tests: train-tool MAE vs elapsed on training tools (diagnostics.generalization.train_tools); longer ceiling on
  smoke; learning-rate step on smoke.
- Fix directions: ceilings, learning rates, phase schedule, capacity of heads/trunk (not encoders).

## OVERFITTING
- Symptoms: generalization_ratio well above 1.5 to 2; monitor rise after best; train-tool MAE far below elapsed while
  prediction-tool MAE is above it; learning curve still falling at 7 tools.
- Tests: ratio by phase (which phase memorises?), effect of patience, dropout, weight decay, emission-scale
  regulariser, outage curriculum strength, tools_per_update.
- Fix directions: stronger regularisation, earlier stopping, smaller heads, more augmentation (outage views), tool
  reference features (A1r) against tool-identity shortcuts.

## TRAINING_SETUP
- Symptoms: clipped_share near 1 in a phase (clipping at norm 1 turns AdamW into normalized steps: the lr then sets
  the step size), joint phase undoing the hmm/expert phases, phases that never early stop, divergence across seeds.
- Tests: per-phase loss/monitor curves from history; per-module grad norms; freeze/unfreeze schedule variants on
  smoke; seed variance from calibration.
- Where: wp09/train.py (optimizer, update, phase loop around TRAINED_IN), wp06/model.py (objective).

## HYPERPARAMETERS
- Use automl-search over rca_search_space.json; never tune on outer test; confirm the winner on fresh seeds.

## ARCHITECTURE (keep the CT-HMM core, two forecasts, frozen encoders)
- Symptoms: stage_time_corr low or negative; mean_top_state_prob near 1 with no advance (collapse); first-passage
  much worse than neural or than elapsed; regimes (A2) unused; observation map PCA unstable across rotations.
- Tests: HMM-only diagnostics on saved fits; emission likelihood per stage; number of stages (registered 4) as a
  question for the user before changing; observation-map dimension.
- Where: wp03/model.py (FactorialHMM, CoreConfig), wp06/model.py (Integrated, objective, passage_summary),
  wp05/observation.py.

## FUSION
- Symptoms: gate weight collapsed onto one modality; fresh share of a modality near 0; text (a restatement of force)
  dominating; image-only view much worse than natural; F1 interaction rate near 0 (expected on Nonastreda).
- Tests: view_mae per subset; gate_weight_when_competing; drop text (T) view; staleness/age effects (delay views).
- Where: wp05/fusion.py (Fusion, latest, gather_time), wp05/replay.py (interaction, freshness), wp09/reference.py.

## ADAPTATION (between-tool offsets / identifiability)
- Symptoms: target-exposed bias adaptation (inner validation) removes most error; per-tool bias sign constant over
  life; A1r helps; errors correlate with tool-constant traits.
- Tests: adaptation diagnostics (k=3/5/10, bias vs finetune vs label_endpoint) from inner fits; per-tool bias
  stability. Never deploy target-exposed fixes as strict results.

## CALIBRATION_UNCERTAINTY
- Symptoms: coverage90 far from 0.9 per tool; interval scale capped at 3.0; NLL poor while MAE fine.
- Where: wp09/train.py (calibration), wp06/model.py (quantiles). Calibration uses inner OOF only.

## EVALUATION (read-only)
- If you believe a metric is wrong, do not patch it: `ledger.py ask add` and stop that line.

## DATA_LIMITED
- Symptoms: learning curve still dropping at n=7; improvements not consistent across tools; noise floor (seed sd)
  comparable to effects. Conclusion may be "no model change can fix this at 10 tools": record it with evidence and
  ask the user about direction (more data, MATWI, priors).

## INFRASTRUCTURE
- Symptoms: BAD GPU NODE, OOM, time limits, freeze mismatch, mixed devices, GPU model mismatch between runs, cache
  checksum errors. Tests: monitor.py error kinds, gpu-name files, sacct states. Fix in tools/sbatch options, not in
  the model.
