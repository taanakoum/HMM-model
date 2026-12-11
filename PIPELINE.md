# Project 14 final training pipeline (WP09)

> **Current run (2026-11-28):** Nonastreda only, all three modalities, results not sealed, training on GPU (`gpua100`, 8 fits per A100) or CPU. MATWI sections describe the registered later run. See §7.

This document explains what the Ruche run computes, for Nonastreda and for MATWI, and where the two differ. `RUCHE_RUNBOOK.md` gives the commands; this file gives the meaning. The protocol is `configs/wp09.json`. The contract is `Project14_Implementation_Prompt.md`.

## 1. What is being predicted

The model forecasts **remaining useful life (RUL) in cutting seconds** at the end of every completed cutting pass. Each forecast includes a point estimate, a 5–95% interval, a full predictive distribution, and a five-minute failure-warning probability.

| | Nonastreda | MATWI |
|---|---|---|
| Physical units (tools) | 10 tools, T1–T10 | 17 sets, Set01–Set17 (Set17 holds two inserts and is one unit) |
| Endpoint | First inspection labelled `dulled` (a physical wear state) | End of recorded cutting (a proxy; the wear at that point varies from 45 to 450 µm) |
| Target name | `time_to_observed_dulling` | `remaining_recorded_operation` |
| Exposure clock | Estimated active cutting time per pass from the force envelope, including estimated durations of missing interior runs ("gap-aware") | Exact sample-clock time of every recording (nanosecond timestamps) |
| Passes per tool | About 20–60 | About 50–213 |

The two datasets are never pooled. Every metric is reported separately for each.

**Label set in force (since 2026-12-07; `configs/wp09.json` `label_set`).** Nonastreda is trained and
scored on `labelsets/nonastreda-wear-v1`, not on the release's "first dulled image" endpoint. The model,
inputs, folds, features and scoring code are unchanged.
- **Endpoint:** the first passage of expert-graded flank wear through **110 µm**, on the same gap-aware
  cutting clock.
  - 110 µm is the median wear at which the dataset's experts declared "dulled".
  - The experts' "dulled" calls ranged from 65 to 347 µm, so the old endpoint was a noisy wear
    threshold.
- **Target name:** `time_to_wear_threshold`.
- **Smoothing:** a per-tool monotone power law, chosen by a registered label-only reliability
  criterion. An isotonic variant ships for sensitivity analysis.
- **Mechanism:** `wp09/paths.py` serves the SHA-pinned file in place of
  `nonastreda/non-gap-v1/targets.json`. It keeps the release's landmark rows, and `wp09/freeze.py`
  freezes the file. Removing the `label_set` key restores the release labels.
- **Inputs extended (IT-001).** The inputs continue past the old dulling declaration, with the passes
  the tools actually cut: 1,024 events against 616. Every release event is byte-identical.
  - Late-endpoint tools (T3, T5, T6, T8, T10) now have observations up to failure.
  - Events after the wear endpoint are neither trained on nor scored.
- **Details:** `labelsets/nonastreda-wear-v1/LABEL_CARD.md` and
  `rca_analysis/tool_lab/LABEL_REGISTRATION.md`.

**Added on the same branch (IT-002 to IT-005).**
- **Arm A1rw:** A1r plus a training-only wear target. The fusion state learns to predict the fit tools'
  measured flank wear, and no reading is ever an input.
- **Two separately reported settings, never pooled with the label-free model:**
  - *inspection-informed* first passage from the tool's own past wear readings (`wp09/inspection.py`);
  - *sensor-informed* first passage from a LoRA-fine-tuned DINOv2 wear sensor (`wp09/wear_sensor.py`).
    The sensor is a separate model; the main model's encoders stay frozen.
- **Accuracy by life third** for every arm and setting (`wp09/life_thirds.py`).
- **A property test** proving that CT-HMM stages only move forward and that failure is absorbing.
- **Overnight run and RCA loop:** `RUCHE_RUNBOOK.md` Part E.

## 2. Inputs at each event (all label-free, all causal)

A tool's life is a timeline of two event types, ordered by cutting exposure. A pass-end event happens when a cut finishes. An inspection event happens when a photo of the tool is taken after a pass.

| Input | How it is computed | Nonastreda | MATWI |
|---|---|---|---|
| **Force (Mantis-8M)** | Trailing 8.192 s of the completed recording at native rate, cut into 512-sample chunks. Frozen Mantis-8M gives 3 axes × 4 time bins × 256 values, plus masks for missing chunks | Fx, Fy, Fz from the MAT file, 1,000 Hz | Fx, Fy, Fz from the CSV (columns 2–4), about 1,610–1,650 Hz. The accelerometer and microphone are not model inputs |
| **Physical descriptors** | 60 values: 8 absolute features per axis (mean, RMS, SD, p95, crest, skew, excess kurtosis, derivative RMS), 8 prefix-relative features per axis (current minus a causal reference from the tool's first 4 operations), and 12 cross-axis/spectral features (correlations, RMS ratios, spectral entropy, ≥150 Hz power fraction, 0–500 Hz band). Known flags and reference-mode flags are included | Same definition | Same definition |
| **Inspection image (DINOv2-S)** | Frozen DINOv2-small at 224 px: 1 CLS token plus a 2×4 grid of pooled patches (9 × 384) | Central square of the tool camera frame, keeping the cutting edge | Smallest square around the producer's ROI crop for that set |
| **Report text (Qwen3-Embedding-0.6B)** | A sentence of per-axis RMS ranges from the *current* force window ("Fx from 10 to below 100 N, ..."), embedded to 1,024 values. It restates the force measurement, so it is not an independent sensor, and it disappears whenever its force source is hidden | Same | Same |
| **Measured quality** | 5 defect fractions per modality (`configs/quality.yaml`). Force: invalid, clipped, flat-line, missing-axis and timestamp-gap fractions. Image: contrast, dark, bright, ROI loss, resolution. Unknown values are flagged, not imputed | Timestamp-gap quality unknown (the MAT file has no timestamps) | Measured. Sensor rails are unknown, so clipping is flagged unknown |
| **Operating conditions** | Cutting speed, feed, depth (standardized on training tools), known flags and a material embedding → 16-d context | **All unknown** (no speed/feed/depth/material). Only the "unknown" flags and the unknown-material embedding enter | Known for every set except Set01's speed and feed. Two materials: CK45 and RVS304 |

The encoders are frozen. They run once in the extraction job on Ruche, and their outputs are cached and never fine-tuned.

## 3. One fit, step by step

A *configuration* is (dataset, outer fold *k*, architecture, seed 0). Each configuration produces 5 fits: 4 inner fits and 1 refit.

### 3.1 Splits (no tool ever on two sides)

- **Outer folds** (5 per dataset). Every tool is a test tool in exactly one fold.

  | | Nonastreda | MATWI |
  |---|---|---|
  | Training / test tools per fold | 8 / 2 in every fold | 13/4, 13/4, 14/3, 14/3, 14/3 |

- **Inner rotation *r*** (4 per fold) splits the fold's training tools into three groups:
  - a **validation group**, which is forecast to produce out-of-fold predictions;
  - one **monitor tool**, chosen deterministically, which is used only for early stopping;
  - the **fit tools**, which train the model.
- **Refit:** all training tools of the fold are fitted, and the fold's test tools are forecast without their labels being read.

### 3.2 Causal replay and outage curriculum

`wp05.replay` turns a tool's timeline into what a deployed system would have seen. Each acquisition is delivered once, nothing from the future is used, and a report is withdrawn when its force source is hidden. During training, every tool in every epoch gets a deterministic random *view*: natural availability, or permanent, block or packet outages of force, images or reports (`training_view(seed, fold, fit tools, epoch, tool)`). Outages become more frequent over the first 5 epochs, so the model learns to work with missing inputs instead of overfitting to the full set.

### 3.3 Model

1. **Adapters** (`wp04.adapters`). Training-fold scaling, then projection to 64-d tokens:
   - force: 16 tokens (12 time-bin tokens, 3 axis-descriptor tokens, 1 cross-feature token);
   - image: 9 tokens;
   - text: 1 token.

   Missing tokens are masked and never reach attention.
2. **Fusion** produces one 64-d evidence vector per event:
   - **F0** (A0): a softmax gate over the modalities that are fresh at this event.
   - **F1** (A1, A2): 4 bottleneck queries cross-attend to the fresh tokens. The interaction runs only when at least 2 fresh modalities come from 2 different physical sources.

   A causal history (the latest summary per modality, its age, and an observed-ever flag) conditions the reading of each new evidence vector. An old photo is never counted as new evidence.
3. **Observation map.** A whitened 16-d PCA of the fusion output, fitted on the fit tools across the outage views.
4. **Factorial continuous-time HMM** (`wp03`, float64):
   - 4 transient degradation states, forward-only, plus an absorbing failure state;
   - × operating regimes: **K_O = 1 for A0/A1** (degradation only, 5 states) and **K_O = 3 for A2** (factorial: 4 × 3 + 1 = 13 states);
   - transition rates depend on the 16-d operating context;
   - filtering uses the true cutting-time intervals.
5. **Two forecasts from the filtered state:**
   - a neural mixture of lognormal RUL distributions, one component per state;
   - an independent first-passage time to the failure state from the generator matrix.

   The five-minute warning risk comes from both.

### 3.4 Training phases (per fit)

| Phase | What trains | Loss | Ceiling (epochs) |
|---|---|---|---:|
| fusion | adapters, fusion, condition adapter | direct lognormal RUL + Huber on fit tools | 50 |
| hmm | HMM rates and emissions (heads frozen) | observation likelihood + exact endpoint likelihood | 100 |
| expert | RUL heads (HMM frozen) | mixture NLL + Huber | 50 |
| joint | HMM + heads together | all of the above | 30 |

Other settings: AdamW, 5% warm-up then cosine over each phase's ceiling, gradient clipping at 1, and 2 tools per update. Each tool's loss is weighted equally, so long-lived tools do not dominate.

**Early stopping (inner fits).** After every epoch the monitor tool is scored on 16 outage views: natural plus the 7 modality subsets, under both feed and physical-source policies. A phase stops after **10 epochs without improvement**, and the best epoch's weights are restored.

**Refit.** Each phase runs for the *median* of the four inner best epochs, with the same learning-rate schedule, on all training tools.

### 3.5 Calibration and selection (inner out-of-fold data only)

- **Interval calibration.** The scale *s* is the smallest value (in 0.05 steps) for which the scaled 5–95% interval covers ≥ 90% of inner out-of-fold observations, averaged over tools. It is applied to the refit model, which makes it approximate empirical calibration (contract §9.8). Raw and calibrated intervals are both reported.
- **Warning thresholds.** Set on the inner out-of-fold forecasts for both the HMM and neural five-minute risks.
- **Selected architecture.** For each (dataset, fold), the one with the lowest inner out-of-fold MAE among A0, A1, A1r and A2. Every architecture is reported as well.

### 3.6 Test forecasts

The refit forecasts each test tool under **88 views in total**: the natural view plus 87 outage views. The views cover:
- every modality subset;
- blocks of 1, 3, 5 or 10 operations hiding force, images, reports or everything, starting at operation 5 or 15;
- delivery delays of 1, 3 or 5 operations;
- all of the above under both policies.

**Equal-weight bag (secondary, registered before the run).** The refit job also forecasts the same tools and views with the fold's 4 inner fits. It stores the equal-weight mixture of all 5 predictive distributions as `ensemble`:
- the mean, first-passage mean and five-minute risk are the members' averages;
- the quantiles come from the pooled mixture;
- the intervals are uncalibrated, and there are no warning thresholds.

Scoring reports it as `<arch>+bag` next to the refit, which stays the primary result (`wp09/ensemble.py`).

Training never sees a test label. In the current unsealed run, the test labels are attached to the forecasts after training (`report_labels`; a test proves they cannot change any forecast or weight), and scoring needs no unlock. With `seal_test: true` the file holds predictions only and scoring waits for a reviewer unlock.

### 3.7 A1c: condition dropout (MATWI only)

MATWI's 17 sets have 15 distinct speed, feed, depth and material combinations, so the condition input can act as a tool identifier. A1c is A1 with each fit tool's conditions replaced by "unknown" with probability 0.3 per epoch, during training only. Forecasts always use the real conditions. A1c is a fourth candidate in the inner out-of-fold selection (5 extra configurations).

### 3.7b A1r: each tool measured against its own early life

Tools differ by constant offsets that have nothing to do with wear: insert batch, clamping, sensor mounting, lighting, camera pose. With 5–8 training tools the model cannot separate "reads high" from "worn".

Contract §17.2 already gives the 60 force descriptors a causal reference: the median of the tool's first 4 operations, using earlier operations only. A1r applies the same rule to the encoder embeddings: Mantis force tokens, DINOv2 photo tokens and the Qwen report vector (`wp09/reference.py`).
- **Reference at event t:** the per-token median of the tool's visible readings delivered at operations ≤ 4 and before t.
  - It is frozen after operation 4.
  - Until the tool has its own reference, a tool-balanced median of the fit tools' early references is used.
  - It is rebuilt inside every outage view.
- **Model:** next to every absolute token, a relative token `W (scale(x) − scale(ref))` plus kind and status (fallback, partial or frozen) embeddings, where `W` is the absolute token's own projection weight.
  - A tool-constant offset cancels exactly, and the token is zero when nothing changed.
  - It adds 384 parameters.
- **Data check:** Nonastreda has a photo at every pass from the first run, so the reference is the tool's first run (4 passes).

### 3.8 Zero-shot vs few-shot on unseen tools

One exact RUL label of a tool reveals its lifetime (endpoint = elapsed time + RUL). The run therefore has two kinds of few-shot result, which are never mixed:

| Study | Zero-shot | Few-shot | Leakage | Fits |
|---|---|---|---|---|
| MATWI cross-material (`cross/<target>/k<k>`) | Forecast an RVS304 tool from the 10 CK45 fit tools (1 CK45 monitor) | Add the first k = 1, 2, 3 complete RVS304 lives (nested; the target is never seen) | None (target never trained on) | 6 targets × 4 = 24 |
| Nonastreda learning curve (`curve/fold<f>/n<n>`) | – | Train on n = 2, 4 or 7 tools (nested; fixed monitor), forecast the fold's test tools | None (test tools never trained on) | 5 × 3 = 15 |
| Per-tool adaptation (inside every inner fit) | The inner fit's own forecast of a validation tool | After that tool's first k = 3, 5, 10 labelled pass ends: a log-bias, or 30 fixed fine-tune steps of the RUL heads; plus the label-endpoint control | Target-exposed. Inner validation tools only, scored from operation 13 on identical points | 0 extra |

All study fits use A1, seed 0 and the same phases, ceilings and monitor early stopping as the inner fits.

## 4. How Nonastreda and MATWI fits differ in practice

| Aspect | Nonastreda | MATWI |
|---|---|---|
| Per-fit CPU time (laptop measurement, 2 threads; the refit runs alone on 2 of the element's 8 CPUs) | About 0.6 s per epoch, ≤ about 2.5 min at the ceilings | About 2.3 s per epoch, ≤ about 9 min at the ceilings |
| Fit tools per inner fit | 5 (8 training − 2 validation − 1 monitor) | About 9–10 |
| Missing force | 134 copied recordings: earlier passes sharing a recording keep their exposure but carry no force | Some image-only and sensor-only events; several sets have dead or clipped force channels (§6) |
| Condition adapter | Sees only "unknown" | Real speed/feed/depth/material: rates can vary by condition |
| What the HMM can learn | A physical wear endpoint, so dynamics and endpoint agree | An end-of-recording endpoint, so part of the "life" is when the experimenters stopped |
| Expected difficulty | Hard to beat elapsed time (earlier: 929 s baseline vs 866–1,185 s models) | Usage and constant baselines are competitive. Every learned sensor model was worse than constant in development |

## 5. What the run produces and how it is judged

- **For each configuration:** 4 inner result files (best epochs, curves, out-of-fold forecasts with labels from training tools) and 1 refit file (test forecasts under 88 views, test labels when unsealed, calibration, per-tool adaptation). Every fit also saves a `.pt` with weights, PCA map and condition module, so `wp09.reforecast` can re-evaluate it without re-fitting.
- **Scoring** (`wp09.score --scope test`; no unlock in the unsealed run), per physical tool and then equal-tool means, separately for each dataset:
  - MAE of the neural and first-passage means, RMSE, and near-end MAE (true RUL ≤ 600 s);
  - mixture NLL, raw and calibrated 90% coverage and width, and interval score;
  - warning recall and false-positive rate, and MAE per outage view;
  - paired tool bootstrap against elapsed time and between A0, A1 and A2;
  - controls: constant, elapsed-life and three ridge models;
  - §19 G2 target-exposed diagnostic, reported separately.
- **Independent check:** `wp09.recompute` recomputes completeness, MAE, coverage, calibrated coverage, interval score and the selected arm with separate code, and must agree to 1e-9.

## 6. Known limitations the results must be read with

- **Single seed (seed 0), by your choice.** There is no seed-variability estimate. Seeds 1 and 2 can be added later without changing anything else.
- **MATWI labels are a recording proxy.** Its sensor data includes dead force channels (Set03) and clipped or dead Fz (Sets 04, 05, 06, 10, 11). The model receives measured quality flags but no channel-validity gate, which development found gave no benefit.
- **Very few independent units** (10 and 17 tools), and the development tools of outer fold 0 were already studied. Bootstrap intervals are descriptive.
- **Calibration is approximate:** fitted on inner models and applied to the refit.
- **Copied Nonastreda recordings:** earlier passes that share a copied force file take their duration from that file, which belongs to a later pass. The effect on endpoints is −0.70% to +0.93% (at most 35 s); see `reviews/WP09-rulfuse-data-audit.md`.
- **Few-shot from a tool's own labels is target-exposed:** the adaptation numbers show how much the model can use information that is not available in deployment. They are not a deployable accuracy.

- **Refit updates per epoch:** the refit trains on 8 tools (4 updates per epoch) for the median best epochs of inner fits that trained on 5 tools (3 updates per epoch), as the contract specifies.

## 7. Current run: Nonastreda first, unsealed, GPU

| Aspect | Setting | Where |
|---|---|---|
| Datasets | `run_datasets: ["nonastreda"]`: extraction, freeze, plan, scoring and recompute cover Nonastreda only | `configs/wp09.json`, `wp09/paths.run_datasets` |
| Modalities | Force (Mantis-8M 3×4×256 tokens + 60 descriptors), tool photos (DINOv2-S 9×384), report text (Qwen3-Embedding 1,024), measured quality | §2 |
| Fits | A0/A1/A1r/A2 × 5 folds × (4 inner + refit) = 100, plus 15 learning-curve fits; every refit also stores the equal-weight bag of its 5 fits | `wp09.jobs`, `wp09.fewshot`, `wp09.ensemble` |
| Sealing | Off: test labels are reported after training, never used for training | `wp09.train.report_labels_for` |
| Device | `P14_DEVICE=cuda`, 8 fits per A100, 1 thread each, deterministic CUDA; one device per run | `slurm/wp09_gpu.sbatch`, `wp09.train.run_device` |
| Learning rates | AdamW: adapters, fusion, trunk and heads 3e-4; **HMM 1e-3** (registered deviation from the contract's 1e-4: at 1e-4 the HMM never converged within its 100-epoch ceiling; `reviews/WP09-hmm-learning-rate-evidence.md`) | `configs/wp09.json` |
| Overfitting controls | Patience-10 early stopping on a separate monitor tool with best-state restore; refit at median inner epochs (no checkpoint picking); outage curriculum; dropout 0.1; AdamW weight decay 0.01 on weight matrices; emission-scale regulariser; fold-local scaling and PCA; equal tool weighting | §3.2–3.5 |
| Gradient health | Clipping at norm 1 (non-finite gradients stop the fit). LayerNorm, residual adapters and GELU in the encoders. A log-domain float64 HMM with softplus rate floors and bounded emission scales. Per-phase, per-module pre-clip gradient norms and the clipped fraction are recorded every epoch (`history[phase].grad_norm`, `clipped_fraction`) | `wp09.train.update` |
| Post-hoc evaluation | `wp09.reforecast` rebuilds any fit on CPU and reproduces its stored forecasts exactly | `tests/unit/test_wp09_e2e.py` |
| Logging and fault detection | Every fit traces its phases, epochs, early stops and timings to its log; invalid numbers (non-finite losses, gradients, monitor scores or forecasts, crossed quantiles, weights not summing to 1) stop the fit with task, phase, epoch and tools; non-fatal warnings (ceiling reached, monitor rise after the best epoch, vanishing gradient, generalization ratio > 2, flat forecast, collapsed or backward HMM stages, missing modality) are logged and stored in `warnings` | `wp09.train.trace`, `check_forecast`, `WARN` |
| Health record per fit | `diagnostics`: training-tool vs prediction-tool MAE (generalization ratio) with the elapsed-life control, modality presence, F1 interaction rate, gate weights, HMM stage progression per prediction tool, A1r reference coverage | `wp09.train.fit_diagnostics` |
| Run health report | `artifacts/wp09/score/diagnostics.md`: warnings by kind, convergence, gradients, overfitting, forecasts, fusion, bag vs refit, hardest tools (written by the collect job) | `wp09.diagnose` |

### 7.1 What the A0/A1/A2 comparison can show on Nonastreda

- **F1's cross-attention almost never fires on Nonastreda.** It runs only when at least 2 fresh modalities from 2 different physical sources arrive in the same event (`wp05/replay.py`, `interaction`).
  - In Nonastreda, force and its report arrive together at the pass end. Both come from one recording, so that is one source.
  - The tool photo arrives in its own inspection event at the same exposure (303 of 303 inspections).
  - So in the natural view, F1 reduces to F0's gate plus a LayerNorm. Cross-attention fires only in the delay views, where a late photo lands on a pass end.
  - Cross-modal information still combines, through the causal history: the latest summary of every modality and its age condition the HMM emissions and the RUL readout.
  - A0 vs A1 on Nonastreda is therefore a small difference by construction. Read a null result as "the interaction block is rarely used", not "fusion does not help".
- **A2 vs A1:** Nonastreda has no known operating conditions, so A2's regimes cannot follow measured conditions. They can only switch at learned constant rates.

### 7.2 Parameters and why a fit takes minutes

| Part | Trainable parameters |
|---|---:|
| Adapters (projections 107k, force transformer layer 33k, descriptor MLPs and embeddings 41k) | 181,536 |
| Fusion: pooling 51k, gate/history/status 25k, F1 cross-attention 34k (A1, A2 only) | 76k (F0) to 110k (F1) |
| Temporary direct and unimodal heads (fusion phase only) | 25,816 |
| Condition embedding | 192 |
| HMM: rates, emissions, D/O embeddings, prior | 17,205 (A0/A1), 20,446 (A2) |
| RUL trunk + 4 expert heads | 9,480 |
| A1r relative-token embeddings (kind, status) | 384 |
| **Total** | **309,542 (A0), 343,527 (A1), 343,911 (A1r), 346,768 (A2)** |

The encoders (Mantis-8M, DINOv2-small 22M, Qwen3-Embedding 0.6B) are frozen and run once in the extraction job. Training sees only their cached outputs.
- **Data per epoch:** a Nonastreda inner fit trains on 5 tools: about 150 pass ends and 150 photos, in 3 optimizer steps of 2 tools.
- **Model work per step:** the HMM filters about 60 events with 5×5 (or 13×13) transition matrices.
- **Result:** an epoch takes well under a second, and a fit at most 230 epochs.

The data are small relative to the parameter count: about 300k parameters against 5–8 independent lifetimes per fit. Early stopping on a separate monitor tool, weight decay, dropout, the outage curriculum and equal tool weighting are what keep this honest. The learning curve study measures how far the data limit the model.

### 7.3 Protocol v8: leave one tool out, and the wear-rate arms (RCA IT-005/IT-006, owner decision 2026-12-09)

**Why.** Root cause H-006 (`docs/final/ROOT_CAUSE.md`): the model cannot tell a fast-wearing tool from a slow one, so every forecast regresses toward the fleet's mean life. The per-tool bias explains about half of the squared error, and the outer bias falls with the true life at r = −0.97. With 8 training tools per fold the fleet spread of lives is thin. Leaving one tool out gives 9 training tools and 10 single-tool test folds.

**Splits (v8).** The folds are served through a release overlay of `folds.json` (`labelsets/nonastreda-loto-v1/folds.json`, sha-checked by `wp09/paths.check_folds`):
- **Outer folds:** 10 outer folds, each with 1 test tool (fold → tool: 0 T9, 1 T10, 2 T3, 3 T2, 4 T6, 5 T4, 6 T1, 7 T7, 8 T5, 9 T8).
- **Inner rotations:** 4 per fold. Each has 1 validation tool, 1 monitor tool and 7 fit tools.
- **Refit:** trains on all 9 training tools.

v8 is a new registered protocol. Its results are not comparable with v7 numbers, so every v8 comparison includes the same-folds reference arm A1rw.

**Arms.**
- **A1rw:** the v7 reference arm (A1r + wear auxiliary + wear sensor), run on the v8 folds.
- **A1rwW:** A1rw plus the wear-rate pathway:
  - **Wear increments:** a Huber term on consecutive measured-wear differences, in the wear auxiliary and in the wear sensor.
  - **Causal wear state** (`wp09/wear_state.py`): online forgetting least squares on the frozen wear head. It gives a level, a rate shrunk toward the fleet rate, a time-to-110 µm and a learned cumulative damage. The 5 descriptors enter the trunk through zero-initialised columns, and shift the HMM conditions through a zero-initialised map, so transitions speed up for fast-wearing tools.
  - **Wear-defined stages:** the 4 HMM stages are banded by the fit tools' wear quartiles below 110 µm, with a `−log D[band]` loss in the hmm and joint phases.
  - **Text fix:** report text is fused independently, so cross-attention runs only when ≥ 2 modalities are fresh.
  - **Photo age weighting:** carried (not fresh) modalities are down-weighted by their age, with a learned time constant (initially 1740 s).
- **A1rwWF:** A1rwW plus the learned recursive life filter (`wp09/life_filter.py`, §3 notes). It is a trainable version of the post-hoc M3 clock filter.

**Decision rule (pre-declared).** An arm beats A1rw if it improves the inner equal-tool MAE by ≥ 20 s and improves ≥ 6 of the 10 tools. The outer read of IT-005/IT-006 is a counted test peek, authorised by the owner.
