# Where things are (start here, then CODEMAP.md / `codemap.py --who` for the current truth)

| Concern | Module / function | Notes |
|---|---|---|
| Protocol (all settings) | configs/wp09.json, loaded as `wp09.train.P` | evaluation keys are read-only (guard_tests) |
| Freeze | wp09/freeze.py (`collect`, `main`), `wp09.train.check_freeze` | code + configs + caches hashed; stage.py re-freezes each snapshot |
| Splits | `wp09.train.load_outer`, `roles_split` (monitor = sha256 order) | outer folds from the locked release |
| Events / replay | wp07_repair/inputs.py `events_for`; wp05/replay.py `replay`, `training_view`, `View` | causal; outage curriculum |
| Outage suites | wp05/pilot.py `suites`, `SUBSETS`, `criterion` | evaluation-defining: never edit |
| Adapters / scaling | wp04/adapters.py `CoordinateScale`, `TokenAdapters` | fold-local scaling on fit tools |
| Encoders | wp04/encoders.py (frozen), wp09/extract.py, wp09/prefetch.py | extraction-sensitive |
| Descriptors | wp02/features.py (60-value bank, `fallback_reference`), wp02/data.py (`load_series`, `CLOCK`) | |
| A1r references | wp09/reference.py (`make_fusion`, `pack_for`, RefFusion) | clip at +-10 sd |
| Fusion F0/F1 | wp05/fusion.py `Fusion`, `latest` | interaction needs 2 fresh sources |
| Observation map | wp05/observation.py; stored as `core.map` | whitened 16-d PCA on fit tools |
| HMM | wp03/model.py `FactorialHMM`, `CoreConfig` | float64, forward-only stages + absorbing failure |
| Integrated model, losses, heads | wp06/model.py `Integrated`, `objective`, `quantiles`, `passage_summary` | |
| Training loop | `wp09.train.fit_and_forecast` (phases, early stopping, warnings), `optimizer`, `update` | AdamW + warmup/cosine, clip 1 |
| Diagnostics per fit | `wp09.train.fit_diagnostics`, `WARN` | thresholds are sensitive |
| Refit epochs / calibration | `wp09.train.refit_epochs`, `calibration` | median of inner best epochs; inner OOF scale |
| Bag | wp09/ensemble.py, `wp09.train.bag` | secondary result |
| Few-shot / studies | wp09/fewshot.py | studies are label-bearing (gated) |
| Jobs / plan | wp09/jobs.py | full runs; proxies use tools/rca/run_fits.py |
| Scoring | wp09/score.py, wp09/recompute.py | PROTECTED |
| Run report | wp09/diagnose.py | sensitive |
| Reforecast saved fits | wp09/reforecast.py `rebuild`, `forecast` | zero-training diagnostics |
| Synthetic fixtures | tests/unit/synthetic_wp09.py | known-truth checks |
