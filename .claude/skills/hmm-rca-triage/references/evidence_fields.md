# Evidence fields

## Per fit (artifacts/wp09/fits/<ds>/fold<k>/<arch>/seed<s>/<role>.json; inner roles only outside milestones)
- `history[phase]`: `best_epoch`, `epochs_run`, `monitor` (per-epoch monitor criterion), `grad_norm` (per module +
  `total`, pre-clip), `clipped_fraction`, train losses. Phases: fusion (50), hmm (100), expert (50), joint (30).
- `diagnostics.generalization`: `train_tools`/`predict_tools` {mae_s, elapsed_mae_s, tools}, `generalization_ratio`.
- `diagnostics.hmm[tool]`: `stage_first`, `stage_last`, `stage_time_corr`, `mean_top_state_prob`.
- `diagnostics.fusion`: `active_events`, `multi_fresh_events`, `f1_interaction_events`, `fresh_share{force,image,text}`,
  `gate_weight_when_competing{...}`; `diagnostics.reference` (A1r): fallback/partial/frozen shares.
- `predictions[tool][view]`: events, mean, passage, lo, median, hi, gamma/mu/sd, y (labels attached after training),
  tau_s. Inner views: physical|feed x natural + 7 subsets (F, I, T, FI, FT, IT, FIT naming per wp05.pilot SUBSETS).
- `warnings`: ceiling reached, monitor rise > 20%, vanishing gradient, generalization ratio > 2, flat forecast,
  collapsed/backward HMM, modality never present.
- `adaptation` (inner): target-exposed k-shot diagnostics. Never used for selection.
- `life_s`: mean lifetime of the fit tools (elapsed-life control = max(0, life_s - tau)).

## Per run (.rca/runs/<run>/metrics.json from tools/rca/metrics.py)
- `summary[arch]`: equal-tool means over inner validation tools; `skill_vs_elapsed` = 1 - MAE/elapsed MAE;
  `generalization_gap_s` = prediction-tool MAE - training-tool MAE; `objective_J` (see rul-metrics).
- `per_tool[arch][tool]`: same quantities per tool (paired comparisons use these).
- `health[arch]`: medians over fits (hit_ceiling is a share).
- `integrity`: leakage_violations, causality_probe, tests_job. `crosscheck`: agreement with wp09.score to 1e-9.
- `occurrences`: one row per (arch, fold, seed, role, tool) for fold/rotation analyses and calibration.

## Run bookkeeping (.rca/runs/<run>/meta.json, timeline.jsonl)
jobs, states, queue minutes, wall minutes, GPU-hours (sacct), errors (kind, log, line, context), progress
(done/total/failed, median fit seconds, ETA), overlay (proxy seeds/run_datasets, search keys), caches linked/extracted.
