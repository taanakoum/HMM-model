# Code map notes (agent-maintained; merged into CODEMAP.md by tools/rca/codemap.py)

Write one `## <module.dotted.name>` section per module: role, inputs/outputs, invariants, pitfalls, RCA classes,
lesson skills. Keep facts only; update the sections of every module you change.

## _overview
WP09 data flow for one fit (PIPELINE.md §3): locked release (wp01: folds, targets, inputs) -> descriptor series
(wp02.data.load_series, 60-value bank in wp02.features) + frozen encoder caches (wp09.extract: Mantis force tokens,
DINOv2 photo tokens, Qwen report vectors; paths redirected by wp09.paths) -> events per tool
(wp07_repair.inputs.events_for) -> causal replay with outage views (wp05.replay: replay, training_view, View; SUBSETS)
-> token adapters with fold-local scaling (wp04.adapters) [+ A1r references, wp09.reference] -> fusion F0/F1
(wp05.fusion) -> whitened 16-d observation map (wp05.observation; fitted on fit tools) -> factorial CT-HMM (wp03.model)
-> neural lognormal mixture + first passage (wp06.model.Integrated, objective, quantiles, passage_summary).
Training/eval orchestration: wp09.train (phases fusion/hmm/expert/joint with monitor early stopping, refit at median
inner best epochs, calibration from inner OOF, diagnostics, warnings, bag) -> wp09.jobs (plans, elements) ->
slurm/*.sbatch. Scoring: wp09.score / wp09.recompute (protected); run report: wp09.diagnose. RCA tooling: tools/rca.

## wp09.train
Entry `python -B -m wp09.train <ds> <fold> <arch> <seed> <role>`; refuses to run unless the freeze matches
(check_freeze). load_outer reads targets of OUTER-TRAINING tools only. roles_split: inner r -> validation group from
the release, monitor = first remaining tool in sha256 order, fit = the rest; refit -> all training tools, predicts
test tools. fit_and_forecast: phases with per-phase AdamW (+5% warmup, cosine over the ceiling), clip norm 1,
2 tools per update, early stopping on the monitor's outage-suite criterion (wp05.pilot.criterion, patience 10),
best-state restore; WARN thresholds; fit_diagnostics (generalization, fusion, hmm, reference). refit_epochs = median
inner best epochs (refit has 8 tools = 4 updates/epoch vs 3 in inner fits). calibration = smallest interval scale with
90% equal-tool inner OOF coverage. Results are written atomically with .pt weights. RCA classes: TRAINING_SETUP,
SPLIT_CV, OVERFITTING, UNDERFITTING, CALIBRATION_UNCERTAINTY.

## wp09.score
PROTECTED. inner scope: equal-tool inner OOF MAE per (ds, fold, arch) and the selected architecture. test scope
(unsealed run, no unlock): per-tool metrics, controls (constant, elapsed life, three ridge probes), paired bootstraps,
outage views, worst view, §19 G2 target-exposed diagnostic. RMSE = sqrt(mean tool MSE).

## wp05.replay
Causal delivery of readings; training_view draws the deterministic outage curriculum (permanent/block/packet,
ramping over the first epochs); SUBSETS = F, I, T, FI, FT, IT, FIT (evaluation-defining, protected by guard_tests);
reports withdrawn when their force source is hidden; interaction requires two fresh sources from different physical
sources (rare on Nonastreda).

## wp05.pilot
`suites` (16 inner views; 88 with large=True) and `criterion` (early-stopping score: half natural, half subsets)
are evaluation-defining: never edit (guard_tests).

## wp04.adapters
CoordinateScale stores mean/sd fitted on `fit_scope` tools (recorded; audited by tools/rca/leakage_probe.py);
TokenAdapters project force (16 tokens), image (9) and text (1) to 64-d tokens; missing tokens masked.

## wp03.model
FactorialHMM: 4 forward-only transient stages (+ absorbing failure) x K_O regimes (1 for A0/A1/A1r, 3 for A2);
rates conditioned on the 16-d context; float64 log-domain filtering on true cutting-time intervals; softplus rate
floors; bounded emission scales. Invariant core (changing structure needs the user).

## wp09.reference
A1r: per-token causal early-life references (operations <= 4, before t, frozen after op 4, fit-tool fallback),
relative tokens W(scale(x) - scale(ref)) clipped at +-10 training sd. Must be rebuilt inside every outage view.
