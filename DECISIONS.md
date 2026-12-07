# Decision and exposure ledger

`fit_scope=[] support_scope=[] query_scope=[]`

2026-11-19. The complete user-supplied Markdown supersedes the earlier excerpt intake. All new work stays in the HMM model workspace. No older target or score is imported. Default device is CPU. Prior experiments on Nonastreda are historically exposed; classify future nested results accordingly. WP00 inspected methodology, metadata and fixtures. New evaluations, target adaptation and score unlock have zero executions.

Use the frozen quality-v1 fields and the deterministic known-field mean in configs/quality.yaml. Low local contrast is an observable image defect proxy. The selected fresh image extraction uses the available DINO-S snapshot because the available B cache has incompatible geometry. Actual edge retention, sample rate, spectrum, condition units and real encoder acceptance remain with their specified gates. Preserve conflicting producer metadata and keep inaccessible or unverified artifacts excluded.

WP01. Use gap-aware and recorded-only Nonastreda clocks with separate identities. Preserve original MATWI set grouping and the remaining-recorded-operation target. Deduplicate a repeated MATWI photo by acquisition path while retaining both annotations. All source-only spectral scopes use the registered 0–500 Hz band and 150 Hz split. Retain native waveforms for subsequent comparisons. No outer-score access or target adaptation occurred. WP00 versions of the three updated ledgers are under status/wp00-snapshot.

WP02. The bounded pilot uses fold 0's outer-training partition for each dataset. Its four inner validation rotations supply the pseudo-targets. T3 and T5, and MATWI Set02, Set07, Set08 and Set14, were excluded from feature extraction, model selection and scoring. The 21 source tools have now participated in development; future interpretation of other outer folds must retain this exposure history. The retrospective clones used support labels only inside the isolated diagnostic. The measured force effects do not justify compute expansion. Keep the registered HMM and CPU gates. The WP01 versions of the updated ledgers are under status/wp01-snapshot.
 
WP03, 2026-11-21. The registered three-seed synthetic learning gate failed on conditional endpoint density. The first checkpoint replay reproduced every trained metric. Independent review 01 identified lost multijump paths at very short positive exposure and missing result-row fields. Two further CPU replays exercised the corrected propagation and rare-path derivative. All seeds, training settings, comparison arms and thresholds stayed fixed. Keep WP04 and GPU work gated. Any new scientific claim requires a distinct experiment with untouched evaluation cohorts. WP02 ledger versions are under status/wp02-snapshot.
 
WP03 confirmation. Preserve the failed original pilot. On the independently registered 140311 cohorts, the one-term §8 prefix composite improved informative endpoint NLL against both the original HMM and the gamma usage prior. The synthetic ablation applies to WP03 only. Real-model losses and score release require their own gates.
 
WP04. Preserve native waveform clocks, including MATWI where source spectra contain power above 500 Hz. Use the central blade-edge view on Nonastreda and an expanded square enclosing the published MATWI ROI. Frozen features are unfitted and source-scoped here. The two-tool CPU acceptance job supports encoder correctness only. Supervised transfer, fusion and compute expansion retain their own gates.
 
WP05. Use the paired direct-phase F0 and F1 checkpoints and their separately fitted synthetic observation maps for integration checks. Physical-source and feed-outage diagnostics retain all requested subsets, including empty realized histories. The single-branch synthetic result provides no real unseen-tool performance estimate. Preserve both architecture arms and the existing compute gates.
 
WP05 repair. Review 01 reproduced two timing errors. Empty queries now preserve the packet sampler state, and image-dependent reports carry the configured inspection delay across separate arrival events. The two registered arms were rerun on the same synthetic cohort after the code correction. All earlier files and scores indexed by the initial review are archived under status/wp05-before-repair.

## WP06 CPU integration

Use the previously accepted F1 observation basis for the bounded A2 integration pilot. Train both heads on synthetic data only. Use native synthetic fixtures for grouped selection and raw interval diagnostics per target kind. Preserve the first-passage error alongside the neural result. Review 01 required native end-to-end evidence, incremental inference, mixed endpoints and independent restart evidence. The original WP03 model source is archived in status/wp03-confirmed-snapshot/model.py so prior evidence stays verifiable after adding an optional prior to the filter interface. The WP05 sources and ledgers touched by integration are archived in status/wp05-snapshot.

## WP07 source-development evaluation

Compare the current force and multimodal models on identical ordered inspection and pass events. Select between elapsed, force and multimodal scores using inner training groups only. Evaluate empirical interval scaling on the fixed multimodal model as a separate procedure. Retain all failure cases in the readiness report. Keep model-family, mask, calibration and late-life failure corrections in source development before any outer evaluation.

## Feature-extension directive (E1–E4), 2026-11-26

The 2026-11-26 implementation directive adds causal trend (E1), Fourier exposure (E2), residual FiLM (E3) and extra spectral (E4) proposals. Under its conflict policy they are candidate experiments, not changes to the contract. Each is implemented in `wp02x/` and stays **disabled by default**: `FourierTime(enabled=False)` and `ResidualFiLM(enabled=False)` are identity/empty, and no existing training or evaluation entry point imports `wp02x`. `configs/baseline.yaml`, the A0/A1/A2 registry, the 60-value bank, the outage policy and the HMM are unchanged. The bounded source-only ridge protocol (`configs/feature_ablations.yaml`) was registered before any scores and uses the outer fold 0 source rotations only. It allows at most 1,152 ridge fits and zero GPU. Passing its rule makes an extension only *eligible* for a separately registered, reviewed full-pipeline experiment.

- Motivation: directive sections 5.2, 6, 7, 8.2 and 18. E1 asks whether exposure-normalized drift carries between-tool information that absolute and prefix-relative levels miss (WP02 found within-tool Fz correlations from −0.99 to +0.99 on MATWI). E2 asks whether a nonlinear exposure basis helps beyond the scalar. E3 asks whether operating settings modulate descriptor meaning. E4 asks whether band ratios, concentration and coherence add information to the bank's entropy and high-band fraction.
- Compatibility: every extension uses only rows with availability ≤ the landmark, keeps no state across tools, and fits every statistic inside the individual fit. FiLM's interface accepts only the 16-d operating-context embedding. Quality, missingness, status and age cannot enter. Fourier features never replace the HMM's cutting-time intervals.
- Costs and risks: there are 8 and 13 development tools, so added columns raise variance. E3's ridge arm is a linear interaction proxy, not a trained neural FiLM. E4 coherence is defined only on jointly contiguous valid samples.
- Acceptance: see `eligibility_rule` in the protocol. A negative outcome stays in the registry.

**Blocker, 2026-11-26.** The three WP01 release directories and `artifacts/wp02/runs/34d8375…` deny all access, including ACL listing, to the current user. These are exactly the label-bearing locations, and no project code sets these ACLs. The seal is treated as intentional. No label is read from any other artifact (for example stored `true_s` values) to get around it. The spectral cache and all real-label probes stop with exit code 3 and a BLOCKED message, and the real acceptance test fails rather than skips. Next command after read access is restored: `python -B -m wp02x.spectral_cache` then `python -B -m wp02x.run`.

**Drift finding, 2026-11-26.** `tests/test_wp00.py::test_historical_checkpoints_quarantined` now fails (0 ≠ 101). The 101 quarantined `.pt` files under the external `RUL Model/runs` tree are no longer present. The workspace did not delete them. They were rejected for reuse, so no result depends on them. The locked test and manifest are left unchanged as evidence.

**Cleanup, 2026-11-26 (user instruction).** 21 superseded, unreferenced items (136 files, 59.4 MB zipped) were archived to `D:/Project14/archive/hmm-cleanup-2026-11-26.zip` with a SHA-256 manifest, verified, and removed: early unlocked `artifacts/wp07-repair/fits`, `status/wp05-before-repair`, the `status/wp0*-snapshot` ledger copies, the real-force/real-development pilot reports, their artifacts and reviews, `wp06/forecast_real_force.py`, `wp06/forecast_development.py`, `tests/acceptance/test_real_force_training.py`, and `WP00-intake.md`. `wp06/train_real_force.py` and `wp06/repair_development.py` were kept because current WP07 code and a default test import them. Status records that hash archived files remain verifiable against the archive manifest.
**Cleanup correction, 2026-11-26.** After read access to the release was restored, the acceptance suite showed that some archived files were still hash-pinned (configs/wp07-repair-code-lock.json, status records, a test path join). All status snapshots, `WP00-intake.md`, `wp06/forecast_real_force.py` and `wp06/forecast_development.py` (62 files) were restored byte-identical from the archive. Acceptance: 23/24 pass; the one failure is the not-yet-run feature-ablation probe. Removal now covers only `artifacts/wp07-repair/fits`, the real-force/real-development pilot artifacts, their two reports and reviews, and `tests/acceptance/test_real_force_training.py`.

## WP09 final package, 2026-11-26

The final run is a CPU job array on Ruche, prepared from the earlier repositories' runbooks and audits (lessons table in `RUCHE_RUNBOOK.md`). Protocol `configs/wp09.json`: A0/A1/A2 × seeds 0–2 × 5 outer folds × 2 datasets. Each configuration has 4 inner fits with contract ceilings 50/100/50/30 and patience-10 early stopping on a monitor tool, plus 1 refit at the median inner best epochs: 450 fits. Calibration and architecture selection use inner out-of-fold predictions only. Refit forecasts for outer-test tools are written without labels. `wp09.score --scope test` refuses to run until a fresh reviewer writes `configs/wp09-unlock.json` naming the freeze hash. E1–E4 are not part of the protocol.

- Features are extracted locally, label-free, for all 27 tools by the reviewed extractors. `wp09/paths.py` redirects them to new folders, so no locked file changes. Ruche jobs therefore need no encoder weights or internet.
- Parallelism is config-major and has no stage barrier: LPT-balanced elements of WORKERS × 2-thread subprocesses, each running a configuration's refit as soon as its 4 inner fits finish. A pilot job replaces the default costs with measured ones.
- WP08 is recorded as not justified (`status/WP08.json`).
- **Blocker:** the encoder stage of `wp09.extract` fails locally with Windows error 1455, because only about 2.5 GB of the 61.5 GB commit limit is free while other applications run. The descriptor stage (all 27 tools) and the DINO image pass completed. Rerunning `python -B -m wp09.extract` with more free memory resumes; it skips completed stages.
- The first extraction attempt hit a recursion bug in `AllToolRelease`. It was fixed before any cache was written.

## Ruche-only encoders, single seed and cleanup, 2026-11-27 (user instruction)

- **Encoders are downloaded on Ruche, not the laptop.** `wp09.prefetch` runs on the login node and fetches exactly the audited files at the pinned revisions (`configs/encoders.json`, checksums from the WP00/WP04 manifest). `wp09.paths.hub_snapshot` replaces the laptop-path resolver and verifies every file before loading. The local Hugging Face cache (`D:/Project14/hf_cache`, 4.1 GB including unused MOMENT/AST/TimesFM) was deleted. `D:/Project14/weights/unifault` is a rejected checkpoint from the user's own repository and was left in place.
- **Feature extraction moved to Ruche** (`p14-extract` job, `P14_DATA`). Only the 3,667 raw files the release references (about 18 GB) are uploaded (`wp09.pack_data`). The freeze is made on Ruche after extraction (`p14-prepare`), and the unit and code tests then run against the new caches.
- **Single seed.** `configs/wp09.json` seeds = [0], giving 30 configurations and 150 fits. This deviates from contract §9.1 (seeds 0–2) at the user's request. Results carry no seed-variability estimate.
- **Performance.** Packed batches are memoized by trace identity in `wp09.train`. Verified bit-identical on 6 real fits; MATWI fit time fell from 33 s to 22 s, and the gain grows with epochs because the monitor views were re-packed every epoch. One configuration per array element by default (4 inner fits in parallel, then the refit), in a single dependency chain (`slurm/run_all.sh`).
- **Cleanup.** 1,191 files (superseded reports, finished side experiments wp02x/relabel with their configs, tests and artifacts, historical fit artifacts, superseded releases, status snapshots, old scripts) were archived to `D:/Project14/archive/cleanup-2026-11-27.zip` (289 MB, SHA-256 manifest, verified), then removed. Their findings are kept in RESULTS.md. Kept: code packages, the 12 configs the pipeline reads or documents, the active release, the four reviewed synthetic fusion checkpoints used by `tests/test_wp06.py`, status ledgers, reviews, and the code tests (41) plus WP09 unit tests. Unreachable git objects were pruned. A `refs/codex/...` checkpoint ref belongs to the Codex tool and was left.

## RUL-Fuse audit, condition dropout arm and few-shot studies, 2026-11-28 (user instruction)

Registered in `configs/wp09.json` (version `wp09-final-v3-single-seed-fewshot`) before any WP09 fit or score exists. Audit details are in `reviews/WP09-rulfuse-data-audit.md`.

- **RUL-Fuse problems checked against this model.** Stale force counted as fresh evidence, image age, unrealistic outage training, a gate trusting experts' own scales, and checkpoint-selection optimism are absent by construction. New end-to-end tests in `tests/unit/test_wp09_fewshot.py` prove the first and the last of these. Items specific to RUL-Fuse's architecture (a passes clock, a readout-only photo input) do not apply.
- **A1c arm (MATWI only).** MATWI's 17 sets have 15 distinct operating-condition combinations, so the condition input can act as a tool identifier and lets the model memorise lifetimes. A1c is A1 with each fit tool's conditions hidden with probability 0.3 per epoch during training only. It competes with A0/A1/A2 under the existing inner out-of-fold selection rule. This adds 25 fits.
- **Few-shot, leakage-free.** Two studies, each with sealed forecasts scored only after the unlock (39 fits):
  - MATWI cross-material: each RVS304 target is forecast from CK45 tools plus k = 0–3 complete RVS304 lives.
  - Nonastreda learning curve: 2, 4 or 7 training tools.
- **Few-shot, target-exposed diagnostic.** Every inner fit adapts to each validation tool using its labelled pass ends with operation ≤ k, for k = 3, 5, 10, by bias, fine-tuning and label-endpoint. Scoring starts at operation 13. One exact RUL label equals knowing the lifetime: the label-endpoint control is exact. So this is reported apart from all strict results and never used for selection.
- **Copied-recording durations (minor, unchanged).** Earlier passes that share a copied Nonastreda force file take their duration from that file, which belongs to a later pass. A causal median substitute moves the 10 endpoints by −0.70% to +0.93% (at most 35 s). Kept as released, and listed as a limitation.
- Total: 35 configurations (175 fits) plus 39 study fits.

## Nonastreda first, unsealed results, GPU training, 2026-11-28 (user instruction)

Protocol version `wp09-final-v4-nonastreda-first-unsealed-gpu`. No WP09 fit or score exists yet.

- **Nonastreda alone first** (`run_datasets`). All three modalities are used: force (Mantis-8M tokens + descriptors), tool photos (DINOv2-S) and report text (Qwen3-Embedding).
  - The run is 15 configurations (A0/A1/A2 × 5 folds, 75 fits) plus 15 learning-curve fits.
  - MATWI, A1c and the cross-material study stay registered and join when MATWI is added.
  - Extraction, freeze, packing, scoring and recompute follow the run's datasets.
- **Results are not sealed** (`seal_test=false`). Training still loads targets of fit and monitor tools only. Test labels are attached to refit and study outputs after training (`report_labels`). A test proves they cannot change any forecast or weight. Scoring needs no unlock. This supersedes the reviewer-unlock rule for this run.
- **GPU training** on `gpua100`: 4 elements (the per-user GPU limit), 8 fits per A100 with 1 thread each; CPU mode kept.
  - Laptop evidence: on a small laptop GPU one fit was 2.1× slower than on one CPU thread. The model is launch-bound, so packing many fits per GPU is what uses it.
  - GPU fits are reproducible, and the same weights forecast identically on CPU and GPU to 1e-4. Training trajectories still differ between devices, so one run uses one device (guarded).
- **Diagnostics and post-hoc evaluation.**
  - Every phase records per-module pre-clip gradient norms and the clipped fraction.
  - Every fit saves its weights, PCA map and condition module. `wp09.reforecast` rebuilds any fit and re-evaluates it on CPU without re-fitting, exactly reproducing the stored forecasts.
- **Environment.** Clone RUL-Fuse's `rulfuse` conda env (torch 2.14.1+cu126) as `p14`. Reuse RUL-Fuse's Nonastreda raw copy (verified file by file by the extraction) and its weights cache.
- A fresh review agent's findings and their disposition are in `reviews/WP09-review-03-disposition.md`.

## Final recheck, 2026-11-28 (user instruction)

- **Learning check (synthetic, real trainer, contract ceilings).** On held-out synthetic tools whose lifetimes vary threefold, the model's MAE was 382 s, against 619 s for elapsed life and 719 s for the constant predictor. It beat elapsed on 9/10 tools. Fits took 70–150 s.
- **HMM learning rate 1e-4 → 1e-3 (registered deviation from contract §9.1).** At 1e-4 the HMM phase never early-stopped and its first-passage forecast was worse than elapsed life. At 1e-3 it converges and its stages track wear (correlation 0.92). Decided on synthetic tools only; evidence in `reviews/WP09-hmm-learning-rate-evidence.md`.
- **Metrics brought to the contract.** RMSE is now the root of the equal-tool mean MSE (§18.5; before, it was the mean of tool RMSEs). The worst outage-view error is recorded (§8). A non-finite loss or gradient now names the task, phase, epoch and tools.
- **All three modalities in the synthetic fixture.** Report text was added, and every modality's projection receives gradients in a full fit.
- **Finding, not changed:** on Nonastreda, F1's cross-attention almost never fires, because photos arrive in their own inspection events (PIPELINE.md §7.1).
- **Parameter counts** are in PIPELINE.md §7.2: 310k (A0) to 347k (A2).

## Registered before the run: equal-weight bag and A1r embedding references, 2026-11-28 (user instruction)

Protocol version `wp09-final-v6-nonastreda-first-unsealed-gpu-hmmlr-bag-ref`. No WP09 fit or score exists yet. Both ideas are fixed now, before any result, and are reported whatever they show.

- **Idea 1: `<arch>+bag`, a secondary result for every architecture** (`configs/wp09.json` `ensemble`, `wp09/ensemble.py`).
  - The refit job combines the 4 inner fits and the refit of the same (fold, architecture, seed) as an equal-weight mixture of their predictive distributions. It does this on the refit's test tools and all 88 views, on the same device.
  - Mean, first-passage mean and five-minute risk are the members' averages; quantiles come from the pooled mixture.
  - **Fixed rules:**
    - Equal weights.
    - All 5 fits.
    - No recalibration: intervals are reported raw, because the refit's calibration does not transfer.
    - No warning thresholds.
  - **Guarantees, tested:** the bag's NLL never exceeds the members' average NLL (Jensen). Its mean-forecast error never exceeds the members' average error, query by query. Beating the refit alone is not guaranteed, since each inner fit saw 5 tools instead of 8.
  - The refit stays the primary contract result. `score` adds `<arch>+bag` arms (with outage views) and the paired comparison `<arch>+bag − <arch>`; `recompute` checks them independently.
- **Idea 2: arm A1r = A1 + causal early-life references for the encoder embeddings** (`configs/wp09.json` `embedding_reference`, `wp09/reference.py`).
  - **Rule:** contract §17.2, which so far covers only the 60 force descriptors, applied to the Mantis, DINOv2 and Qwen embeddings.
    - For event t, the reference is the median, per token position, of the tool's visible readings delivered at operations ≤ 4 and before t.
    - It is frozen after operation 4.
    - Before then, a tool-balanced fallback from the fit tools is used.
    - It is rebuilt inside every outage view, so hidden readings never enter it.
  - **Model:** one relative token per absolute token, `W (scale(x) − scale(ref))` plus kind and status embeddings, with `W` the token's own input-projection weight. This adds 384 parameters. A tool-constant embedding offset cancels exactly (tested).
  - **Label-free check of the data:** Nonastreda photographs exist at every pass from the first run, which has 4 passes. So the photo reference is the tool's first run.
  - **Registration:** A1r is a fourth candidate in the inner out-of-fold selection, queued right after A1. The paired comparison `A1r − A1` is reported. **Registered extension of contract §17.2.**
- **Cost, measured on synthetic tools** (1 thread, identical fixed epochs):
  - A1r inner fits: +12–21%. A1r refits: +23–25%. The extra is the references rebuilt for each view.
  - The bag: about 23 s per A1/A0/A2 refit and 29 s per A1r refit at synthetic size. That is 0.3–0.5 of a fit after batching the 88 views per member; it was 39–54 s before batching.
  - The run grows from 90 to 115 fits (+25 A1r). Total compute rises by about 45%.
- **Also fixed:** `slurm/collect_wp09.sh` flagged every study result that carries labels as "labels in sealed output", even in an unsealed run. Now it does so only for sealed results. It also checks that every refit carries a complete bag and that A1r fits used references.

## Pre-Ruche audit and instrumentation, 2026-11-28 (user instruction)

A fresh audit agent reviewed every WP09 module, script and test. It found no blocker: no crash path, no label leakage and no mis-scoring. Each finding below was verified and fixed.

- **I1, the bag could discard the refit.** The refit's `.pt` and JSON are now written before the bag is computed. A bag failure is recorded as `ensemble={"error": ...}` plus a warning. Collect names the recovery command, `python -B -m wp09.ensemble <ds> <fold> <arch> <seed> --write`, which rebuilds the bag from the saved fits. Score, recompute and diagnose ignore a failed bag. Tested end to end.
- **M1, jobs pending for ever.** Dependent jobs are submitted with `--kill-on-invalid-dep=yes`, so a failed prerequisite cancels them instead of leaving them stuck in `DependencyNeverSatisfied`.
- **M2, no archive on an integrity failure.** Collect now writes the results archive even when an integrity check fails, and exits with the integrity status.
- **M3, tests that did not test their claims.** Strengthened:
  - The k-shot adaptation boundary is exactly operation k: the label at k+1 is never read, and the label at k is used.
  - Report labels cannot change A1r forecasts or weights.
  - The bag equals the members' average on outage views as well.
  - The real `--only-missing` function is now tested.
  - A1r GPU fits are reproducible.
- **M4, incomplete independent recompute.** `wp09.recompute` now also checks RMSE (root of the equal-tool mean MSE), near-end MAE and NLL. Its per-tool metrics are tested equal to `wp09.score`'s.
- **M5, stale text.** The `budget`, `selection`, `test_predictions` and `not_in_this_run` text in `configs/wp09.json` was updated.
- **M6, unbounded A1r tokens.** The A1r relative difference is clipped at ±10 training standard deviations. Coordinates with near-zero training variance can no longer produce huge tokens, and the exact offset cancellation is kept.

**Instrumentation** (user instruction: detect faults, overfitting and generalization errors):
- **Per-fit trace.** Each fit's log shows its phases, every 10th epoch, early stops and timings.
- **Hard stops.** A fit stops, with task, phase, epoch and tools, on: a non-finite loss, gradient or monitor score; a non-finite or non-positive forecast; crossed quantiles; predictive weights that do not sum to 1. These checks also cover the bag.
- **Warnings** (`WARN` thresholds, stored in `warnings`):
  - a phase stopped at its ceiling;
  - the monitor rose more than 20% after its best epoch;
  - a vanishing gradient;
  - a generalization ratio above 2;
  - a flat forecast;
  - a collapsed or backward HMM;
  - a modality that never appears.
- **Per-fit `diagnostics`:**
  - training-tool vs prediction-tool MAE, with the elapsed-life control;
  - modality presence, F1 interaction rate and gate weights;
  - HMM stage progression;
  - A1r reference coverage.
- **Run report.** `wp09.diagnose` writes `artifacts/wp09/score/diagnostics.md`. The collect job runs it before the integrity checks.

**Synthetic check of A1r with tool-constant offsets** (contract ceilings, 5 folds × 2 held-out tools): neural MAE 410.6 s for A1 vs 400.7 s for A1r; A1r beats elapsed on 8/10 tools vs 6/10 for A1. The difference is within noise on 10 tools, but A1r learns at least as well.

## 2026-12-06 RCA IT-000: confirmatory baseline run and first outer-test exposure

- **Run:** `IT-000-full-9f9e2a4-1206-002730` (commit 9f9e2a4), registered v6 protocol unchanged; 115/115 fits on gpua100.
- **Infrastructure fixes before it ran (no computation changed):** `slurm/cpu.sbatch` requests memory per job (`--mem=16G`) so that command-line `--mem` overrides are accepted by Slurm; the WP01 release JSON files are restored to their sealed CRLF bytes (`.gitattributes` `-text`), which reproduces every registered sha256; the RCA monitor parses only fit ids in `FAILED` lines (user patch).
- **Outer-test exposure:** milestone M-001, test peek 1, read post hoc for the confirmatory record only; nothing is selected on it. Equal-tool test MAE: A0 1044 s, selected 1068 s, elapsed life 1045 s, constant 986 s, ridge usage+context 957 s. Full numbers in RCA_LOG.md (IT-000).
- **Consequence:** this is the preserved confirmatory baseline. Every later RCA decision uses inner out-of-fold metrics only.

## 2026-12-06 RCA IT-003: lifetime likelihood in the HMM objective (protocol version +rca-it003-lifetime)

- **Change:** the HMM loss (`wp06/model.py` `objective`) adds, per tool, the emission-free lifetime log-likelihood `log p(life | pi, Q)`: the product of the transient kernels from the start distribution to the last event, followed by the existing endpoint factor. It enters both the loss and the HMM-phase monitor criterion with weight 1 (`TIMING_WEIGHT`).
- **Why (RCA evidence, inner out-of-fold, IT-000):** the first-passage forecast is biased early on 10/10 tools. At a tool's first event it forecasts a median of 514 s against a median life of 3328 s. Training raises the rates about 6.5x above their life-consistent initialisation, because the per-event average of the 16-d emission log-likelihood dilutes the survival information about 60 times (hypothesis H-011).
- **Unchanged:** the CT-HMM core, filtering, both forecasts, the splits, scoring, the encoders and the outage suites. Status: experimental until the proxy decision in IT-003.

## 2026-12-06 RCA IT-003: rejected and reverted (protocol back to wp09-final-v6-nonastreda-first-unsealed-gpu-hmmlr-bag-ref)

- **Outcome:** proxy IT-003-proxy-a6b56e5-1206-120934 against reference IT-002-replay-5539e71-1206-104101 (inner out-of-fold, A1, 5 folds, seed 0).
  - The mechanism held: first-passage MAE went from 1409 to 1171 s.
  - The primary neural MAE went from 1005 to 1051 s (MDE 105.6 s), and stage_time_corr from 0.66 to 0.57.
- **Action:** the change is reverted, and the protocol returns to its registered version. Details are in reviews/RCA-IT-003-proof.md.

## 2026-12-06 RCA IT-004: Huber point-loss weight 0.1 -> 1.0 (protocol version +rca-it004-point1)

- **Change:** in `wp06/model.py` `objective`, the expert loss becomes mixture NLL + `POINT_WEIGHT` (1.0) x Huber on the scaled neural mean. The weight was a hard-coded 0.1. Contract sec. 8 fixes the loss terms but not this weight.
- **Why:** saved inner out-of-fold fits of IT-000 and the IT-002 replay show the neural mean biased high on every architecture: +111 to +261 s, with mean/exp(mu) of 1.41 to 1.53. The mixture median is biased low (-380 to -397 s).
- **Unchanged:** the scored point forecast stays the mixture mean. The CT-HMM, the splits, the scoring and the encoders are untouched. Status: experimental until the IT-004 proxy decision.

## 2026-12-06 RCA IT-004: rejected and reverted (protocol back to wp09-final-v6-nonastreda-first-unsealed-gpu-hmmlr-bag-ref)

- **Outcome:** proxy IT-004-proxy-7f0bef6-1206-124536 against IT-002-replay (inner out-of-fold).
  - The MAE stayed at 1005 -> 1003 s and the bias moved only from +253 to +204 s.
  - The generalization ratio rose from 1.89 to 2.10.
- **Action:** the point-loss weight returns to 0.1. Details are in reviews/RCA-IT-004-proof.md.

## 2026-12-06 RCA IT-007: direct linear readout path on current inputs (protocol version +rca-it007-linear)

- **Change:** `wp06.model.Integrated` gains a zero-initialised linear term, added to the log-location of every mixture component.
  - Inputs: the 60 physical force descriptors, standardised tool-balanced on the fit tools only (NaN -> 0); a fresh-force flag; the 16 event conditions.
  - It trains with the trunk and heads in the expert, joint and fine-tuning phases, never in the HMM phase.
- **Why:** on identical inner splits, a ridge on the registered control's inputs reaches 875 s and the model 1005 s (IT-005/IT-006, hypothesis H-014). The model's trunk reads only fused embeddings, the clock and the conditions, never the raw descriptors.
- **Unchanged:** the CT-HMM, both forecasts, the frozen encoders and fusion, the splits and the scoring. Status: experimental until the IT-007 proxy decision.

## 2026-12-06 RCA IT-007: inconclusive and reverted (protocol back to wp09-final-v6-nonastreda-first-unsealed-gpu-hmmlr-bag-ref)

- **Outcome:** proxies at two seeds (inner out-of-fold, A1).
  - seed 0: -38.8 s, better on 8/10 tools;
  - seed 1: -7.2 s, better on 5/10 tools;
  - two-seed mean: -23 s, far below the MDE of 105.6 s.
- **Action:** the linear path is removed. Details are in reviews/RCA-IT-007-proof.md.

## 2026-12-06 RCA IT-009: modality dropout of training views (protocol version +rca-it009-moddrop; user choice Q-007)

- **Change:** new protocol key `modality_dropout` = 0.5.
  - In the HMM, expert and joint phases, each fit tool's training view is force-only (image and text hidden for the whole life) with probability 0.5 per epoch, drawn from rng(seed, epoch, sha(tool)) in `wp09.train.modality_view`.
  - The fusion phase keeps the registered curriculum.
- **Why:** the force-only inference view beats the natural view in every architecture (IT-000 inner). Linear probes on force inputs reach 841-875 s against the model's 1005 s (IT-006/IT-008).
- **Unchanged:** all three modalities stay in the model and every evaluation view is untouched. Status: experimental until the IT-009 proxy decision.

## 2026-12-06 RCA milestone M-002: export of the baseline results (outer-test exposure #2, no new information)

- **Request:** the user asked for the confirmatory baseline (IT-000-full-9f9e2a4-1206-002730) results on their own computer for a report.
- **What was packaged:** the inner and outer score files, metrics, the leakage record, the fit JSONs (no weights), the IT-000 reviews and RCA_LOG.md. They went into $WORKDIR/p14-rca/exports/baseline_IT-000_results.tar.gz (sha256 18870d1a9a156710...), inside milestone M-002.
- **What was not done:** no file contents were read by the agent beyond what M-001 already exposed, and no selection or decision uses them.

## 2026-12-06 RCA IT-009: rejected and reverted (protocol back to wp09-final-v6-nonastreda-first-unsealed-gpu-hmmlr-bag-ref)

- **Outcome:** modality dropout made the inner out-of-fold MAE worse on 20 fits, in both views:
  - natural: 1005 -> 1035 s, better on 4/10 tools;
  - force-only: 941 -> 962 s.
- **Action:** the `modality_dropout` key and its code are removed. Details are in reviews/RCA-IT-009-proof.md.

## 2026-12-06 RCA IT-010/IT-011: VLT-HMM program; synthetic maintenance logs replace the report text for VLT-HMM only (spec §46.7)

- **User decisions:**
  - start the VLT-HMM program (docs/vlt-hmm; PROMPT1.md, Q-012);
  - amend the frozen-encoder invariant per §47.9 (Q-009);
  - guard `wp10/**` (Q-010);
  - GPU budget of 24 GPU-h per day and 3 per proxy (Q-011).
  The user applied all of them to rca.config.json.
- **Audit:** the M1 audit (docs/vlt-hmm/AUDIT.md, run IT-010-smoke-d765cbd-1206-170512) confirmed that the Nonastreda report text is a deterministic decade band of the current force window's RMS. It is not independent evidence (§3.7).
- **Change:** for VLT-HMM configurations, the text modality K becomes synthetic maintenance logs (wp10.text, generator `maintlog-1`).
  - The generator is template-based and fits nothing. It reads label-free inputs only.
  - Every sentence is tagged process, maint, data or force. Force sentences are withdrawn whenever force is hidden.
  - Variants: K-full, K-noforce, K-null. K-shuffled is built from training tools at training time.
  - Every K result is labelled "synthetic maintenance logs (simulated)", and conclusions are reported with and without K.
- **Unchanged:** WP09, its protocol version, its report text and its results. VLT-HMM configurations get their own protocol version when the first one is registered (M3).

## 2026-12-06 RCA IT-015: VLT-HMM M2 adds trained temporal-encoder architectures A1t1 and A1t1nc (protocol ...-bag-ref-vlt-t1)

- **Basis:** the user approved M2 (Q-013), and the invariant is amended per §47.9 (Q-009). New temporal encoders may be trained per fit, on fit tools only.
- **Change:** configs/wp09.json gains two architectures. A0, A1, A1r, A2 and A1c are unchanged.
  - **A1t1:** F1 fusion, 1 regime. The force input comes from a multivariate PatchTST trained in each fit's fusion phase on the raw 8.192 s windows of the fit tools, with cross-channel attention.
  - **A1t1nc:** the same without cross-channel attention.
  - Channel normalization is fitted on fit tools only. Mantis embeddings are not used by these two architectures. The 60 causal descriptors are kept.
- **Version:** bumped to `wp09-final-v6-nonastreda-first-unsealed-gpu-hmmlr-bag-ref-vlt-t1`. The freeze now also hashes wp10.
- **Selection:** inner-OOF selection (score.inner_selection) would see the new architectures in a full run, but only proxies are planned before a decision. The IT-000 baseline result stays the confirmatory reference.

## 2026-12-06 RCA IT-016: correction to IT-015, VLT architectures moved out of the registered table

- **Problem:** registering A1t1/A1t1nc in `architectures` enlarged the registered WP09 full plan from 20 to 30 Nonastreda configurations. Two registered-plan tests failed, correctly.
- **Fix:** the two entries now sit in a separate `vlt_architectures` table that only `wp09.train.arch_spec` resolves, for staged runs.
- **Result:** the registered plan, scoring and inner selection are unchanged (A0, A1, A1r, A2, A1c). The statement above that the new architectures would enter inner selection no longer applies.
