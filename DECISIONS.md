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

## 2026-12-07: Nonastreda labels become wear-threshold labels (owner's instruction, IT-000)

**Decision.** By the owner's explicit instruction, WP09 trains and scores Nonastreda on
`labelsets/nonastreda-wear-v1`. The new endpoint is the first passage of expert-graded flank wear
through 110 µm on the release's gap-aware cutting clock.

**This changes the evaluation target**, the invariant "evaluation keys / labels". The decision is the
owner's, and the results on the release labels stay valid and archived.
- The scoring code and the WP01 release are unchanged.
- `wp09/paths.py` serves the SHA-pinned targets file for `nonastreda/non-gap-v1` only, with the same
  landmark rows as the release.
- `wp09/freeze.py` freezes the file.

**Why.**
- The release endpoint, "first image labelled dulled", is a noisy wear threshold:
  - experts declared "dulled" between 65 and 347 µm of flank wear (median 131 µm over all passes);
  - T6 and T8 were declared at 76 and 65 µm, then cut on to 143 and 179 µm.
- On the 8 outer-fold-0 training tools, the measured endpoint cuts lifetime spread (CV 0.25 to 0.17).
  The lab elapsed-control MAE falls from 942 to 609 s.

**How it was chosen.** Lab study `rca_analysis/tool_lab`, inner rotations of outer fold 0 only, with no
outer-test label read.
- **Threshold:** 110 µm, the median wear at the dataset's own "dulled" declarations over the training
  tools, fixed before scoring.
- **Smoothing:** a power law, chosen by a pre-registered label-only reliability criterion (endpoint SD
  under subsampling: 36 s against 93 s for isotonic).
- **Sensitivity:** an isotonic variant ships with it.
- **Verification:** every check in `labelsets/nonastreda-wear-v1/VERIFY.json` passes:
  - clock exactness;
  - two independent re-derivations;
  - determinism;
  - overlay row alignment;
  - property tests.

**What this does not change.**
- Model, inputs, folds, features and outage views.
- MATWI labels.
- The label-free input invariant: wear readings are labels, never inputs.

**Known effect.** Inputs end at the old dulling declaration, so 5 tools have an unobserved gap before
their wear endpoint. Adding the later passes as inputs needs a WP01 release extension, owned by the
owner.

## 2026-12-07: Nonastreda inputs extended past the old closure (owner's explicit permission, IT-001)

**Decision.** The owner explicitly permitted extending the release. Nonastreda's inputs now include the
passes the tools actually cut after the old "dulled" declaration.
- Every release event stays byte-identical.
- The photo withheld after each tool's declared pass is added.
- Then every run/block-contiguous later native pass is added: its pass end (force from the native
  recording, unless the release's duplicate rule drops it) and its tool photo.
- The clock continues with native durations. The rule "contiguous step = native duration" holds on all
  267 contiguous release pairs.
- Result: 1,024 events (512 passes) against the release's 616.

**Mechanism.** It is served through `release_overlay` in `configs/wp09.json` (SHA-pinned). WP01's files
are not edited.
- `wp09/paths.py` refuses an inputs file that changes or drops a release event.
- It refuses a targets file whose rows are not one per input event.
- `wp09/train.py` refuses a descriptor cache built from other inputs.

**Validation.**
- The pipeline's own descriptor extraction runs on all 10 tools with the extended inputs (512 pass ends,
  every force and photo hash re-verified).
- Overlay unit tests: 8/8.

**Effect on labels.** Labelled pass ends rise from 303 to 357. Late-endpoint tools (T3, T5, T6, T8, T10)
now have inputs up to and past their wear endpoint. Events at or after the endpoint are never trained on
(train.py filters by endpoint) and never scored (rul_valid false).

## 2026-12-07: Wear readings as a training-only auxiliary target, arm A1rw (owner's instruction, IT-002)

**Decision.** A new registered arm, **A1rw**, is A1r plus a linear head on the fusion state `h`.
- The head predicts the raw measured flank wear (µm / 100) of the **fit tools** in the fusion phase.
- The loss is Huber with weight 0.2: fixed, not tuned, and the same weight as the existing auxiliary RUL
  loss.
- A1r is its exact control. Inner out-of-fold selection decides between them, and A1rw runs only as an
  additional arm: Nonastreda goes from 20 to 25 configurations.

**Integrity.**
- Monitor and prediction tools' readings are never read. A direct access-audit test proves this.
- No reading is ever an input of a forecast, so the label-free-input invariant holds.
- Readings come from a SHA-pinned file (`wear_auxiliary.readings`) and are raw only, never smoothed.

**Why.** It addresses the objective mismatch: the HMM reuses the fusion state through the PCA map, so a
wear-aligned state gives the HMM the physical degradation that defines the endpoint.

**MATWI.** Adding a readings file in the same schema enables it there.

**Tests.**
- `tests/unit/test_wp09_wear_aux.py`: 5/5.
- The existing end-to-end lifecycle tests pass (35/35, 4 GPU-only skips).
- The two plan-count tests are updated to the registered 25 configurations, with an extra assertion that
  A1rw is planned. `guard_tests.py`: INTEGRITY OK.

**Two laptop-only test outcomes, both pre-existing and unrelated to this change:**
- `test_report_labels_cannot_change_any_forecast` also fails on commit 07de0dc on the laptop: CPU torch
  2.15 is not bit-reproducible between fits. Ruche pins torch 2.14.1+cu126.
- `test_training_rebinding` needs the Ruche feature caches.

## 2026-12-07: Inspection-informed first passage, reported separately (owner's instruction, IT-003)

**What it is.** `wp09/inspection.py` is a separate forecaster. It is never part of the label-free model,
and its results are never pooled with it.
- It uses a Bayesian random-drift degradation model: priors from the role's training tools' raw
  readings, then a per-tool update from that tool's own readings, released by inspections strictly
  before each pass end.
- RUL is the inverse-Gaussian first passage to the label set's threshold.
- This is also the "few-shot on wear readings" setting. A wear reading reveals the current state, never
  the lifetime, unlike an exact RUL label.
- It applies to MATWI once a readings file and a threshold exist.

**Laptop check** (inner out-of-fold, all 5 folds, inner roles only, no outer-test label read):

| | inspection-informed | elapsed control |
|---|---:|---:|
| equal-tool MAE | 645 s | 709 s |
| early life | 747 s | 754 s |
| mid life | 790 s | 753 s |
| late life | **348 s** | 616 s |

- Per fold: 478 vs 576, 652 vs 774, 695 vs 653, 630 vs 632, 768 vs 909.
- The gain is real but modest, and concentrated late in life. The lab figure (363 vs 609) was fold 0
  only.
- The strict causality costs little: on fold 0, 478 s, against 468 s when the current pass's reading is
  allowed.

**Tests:** `tests/unit/test_wp09_inspection.py` 6/6 (causality, release by inspection, prior-only start,
known answer, fit-only prior, life-third metrics).

## 2026-12-07: LoRA-fine-tuned DINOv2 wear sensor, a separate model (owner's approval, IT-004)

**Decision.** The owner approved fine-tuning the image encoder inside a separate wear sensor
(`wp09/wear_sensor.py`). The main WP09 model keeps its frozen, pinned encoders.
- **Model:** the pinned DINOv2-S with rank-8 LoRA on the attention query and value projections. The
  layers are found by name across transformers versions; 24 are wrapped. A head on [CLS, mean patch]
  regresses raw measured flank wear with a tool-balanced Huber loss.
- **Scopes:** as the neural fits. Each inner role trains on its fit tools' photos and early-stops on its
  monitor tool; the refit uses the median inner best epoch.
- **Output:** the estimates feed the sensor-informed first passage (`wp09.inspection` mode `sensor`),
  which is label-free at test time and reported separately.
- **Ruche:** a separate 1-GPU job (`slurm/wear_sensor.sbatch`), submitted by `run_all.sh` after the
  prepare step.

**Validation on the laptop.**
- Unit tests: 5/5 (LoRA exact at initialisation, gradients only in the adapters, both transformers
  layouts, training lowers the loss, fit-only targets).
- A real-data smoke run: fold 0 inner0, 2 CPU epochs, the pinned checkpoint, all 10 tools' photos
  hash-verified, estimates written and the sensor-informed forecast produced.
- The smoke run's accuracy is not a result: 2 epochs give a monitor MAE of 50 µm. Whether the sensor
  reaches the about 10 µm per-tool bar is decided by the full GPU run.

## 2026-12-07: Life-third reporting; forward-only HMM transitions locked by a test (owner's instruction, IT-005)

**Life-third report.** `wp09/life_thirds.py` gives the equal-tool MAE overall and by life third
(tau / endpoint) for every arm's neural mean, HMM first passage and elapsed control, plus the inspection
and sensor settings.
- It reads inner out-of-fold results by default. `--outer` reads refit results, inside a milestone only.
- `slurm/collect_wp09.sh` runs the inspection setting and this report after training. These steps are
  non-fatal, and their outputs are archived.

**Forward-only HMM.** By construction, the CT-HMM rates exist only from a state to the next stage (or to
failure from the last stage) and between regimes of the same stage. The failure row is zero.
- `tests/unit/test_wp03_forward_only.py` locks this for random parameters and conditions, checking both Q
  and exp(Q dt). A mutation check (an injected stage-1-to-stage-0 rate) makes both tests fail.
- The filtered posterior's expected stage can still dip when evidence says the tool is less worn than
  believed. That is belief revision, not a backward state transition. `fit_diagnostics` already warns
  when it is systematic (a negative stage-time correlation).

**Tests:** forward-only 2/2, life-third report 4/4.

## 2026-12-08: Maintenance-log report text with new information (owner's instruction, IT-006)

**Decision.** The text modality becomes a maintenance-log entry (`wp09/maintenance_log.py`, written by the
new extraction stage `maintenance` and re-embedded with the pinned Qwen). It contains:
- the reviewed force sentence;
- pass count and cumulative cutting time;
- the **previous** pass's chip and workpiece photo statistics, relative to the tool's first passes.

Chip and workpiece photos were never used by the model, and the labels never use them: flank wear is graded
on the tool photos.

**Causality and leakage.**
- A photo is released only by its own inspection event, so an entry sees passes before its own.
- The reference uses released early passes only.
- No tool or run identifier, wear value, label or endpoint word can appear in a log. Extraction aborts if
  one does.
- Reports must equal the reviewed force sentences before they are replaced.
- `text_quality` validates the force sentence of the new grammar.

**Evidence** (lab, fold-0 inner rotations, real data, lagged one pass):

| | wear MAE | RUL MAE |
|---|---:|---:|
| force bank alone | 18.8 µm (R² 0.62) | 763 s |
| + raw lagged photo statistics | 14.4 µm (R² 0.75), better on 8 of 8 tools | 554 s (-210 [-418, -16]) |

- Relative features alone still help.
- Permuting the statistics across tools removes the RUL gain (+7 s), so the information is tool-specific.

**Through the text channel** (pinned Qwen embedding, linear probe), much less is kept:
- old force-only reports add nothing (+0.2 µm, +16 s);
- new logs add -1.2 µm on wear (5 of 8 tools), and RUL is unchanged.
- The style was chosen by a rule fixed before comparing (lower wear MAE): numbers 17.6 µm against graded
  words 18.2 µm. Graded words did better on RUL (726 s), which is not the decision metric.
- The neural text adapter may extract more than a linear probe. Feeding the 7 statistics as numbers is a
  stronger channel and is a candidate next step.

**Tests:** `tests/unit/test_wp09_maintenance_log.py` 10/10 (causality, release by inspection, no
identifiers, labels or wear words, the force grammar kept, report coverage, the photo-free fallback,
determinism, and the extraction stage including abort on mismatch). guard_tests INTEGRITY OK.

## 2026-12-08: The wear sensor trains inside the A1rw fits (owner's instruction, IT-007)

**Decision.** The RCA loop's run chain (`tools/rca/stage.py`, protected) has no slot for a separate job,
so the LoRA wear sensor (IT-004) now trains **inside every A1rw fit**, through
`wp09.train.maybe_run_sensor`. It uses that fit's own dataset, fold, role and scopes; the refit uses the
median inner sensor epoch. `slurm/run_all.sh` and the loop therefore both include it with no manual step.
The collect step (`collect_wp09.sh`, also run by the loop's full-run harvest) builds the sensor-informed
forecasts.

**Safety.**
- The sensor runs after the fit's forecasts are final, so it cannot change them.
- It is skipped on CPU unless `P14_SENSOR_CPU=1`.
- A sensor failure is a warning recorded in the fit result, never a failed fit.
- `run_all.sh` no longer submits the separate sensor job, which would train it twice.

**Tests:** `tests/unit/test_wp09_sensor_in_fit.py` 6/6. `test_wp09_wear_aux` gains an assertion that the
CPU fit records the skip (6/6).

## 2026-12-08: Outer-test exposure, RCA milestone M-001 (confirmatory baseline)

Outer-test results of run IT-000-full-62330da-1208-074802 (branch head 4372020 plus infrastructure fixes 54bbd31, 62330da) were read once inside milestone M-001 (counted test peek 1). Selected model equal-tool MAE 638 s vs elapsed life 719 s (paired -81 s, 95% CI [-345, 185], 6/10 tools). An earlier unintended glimpse of three refit MAE warning lines (2026-12-08 ~08:55) is recorded in RCA_LOG.md. No selection was made on outer-test numbers.

## 2026-12-09: Outer-test exposure, RCA milestone M-002 (owner-requested A1rw documentation)

At the owner's explicit request, the per-event outer-test forecasts of run IT-000-full-62330da-1208-074802 (refits, all
arms; inspection refits) were read inside milestone M-002 (counted test peek 2) to document A1rw in full
(`docs/a1rw/`). CPU-only post-hoc corrections were fitted per outer fold on inner out-of-fold forecasts, and the
method was chosen by nested inner leave-one-tool-out (M3 RUL-clock filter: inner LOTO 658 -> 575 s). The outer test
was used only to confirm it (A1rw 612 -> 497 s). Disclosed: (1) a finer alpha grid (0.01) was evaluated after the
outer numbers of the 0.05 grid were seen; inner LOTO prefers the 0.05 grid (575 vs 590 s), and both are reported;
(2) A1rw is named the focus model partly after seeing outer results (it is also the best arm on inner OOF, 658 s).
No change to the registered protocol, the scoring or the release.

## 2026-12-09: Outer-test exposure, IT-003 candidates (owner-run, outside a ledger milestone; test peek 3)

The IT-003 arms (A1rwC, A1rwCL) were trained in single-element proxy runs, and the ledger opens milestones on full runs
only. At the owner's explicit decision, the owner runs `rca_analysis/run_final_outer.sh` personally to read the outer
refit forecasts of A1rwC, A1rwCL and their equal-weight ensembles with A1rw, for the final report
(`docs/final/`). This is counted as outer-test peek 3. The candidate was selected beforehand on inner out-of-fold data
only (recorded in the RCA ledger): ENS(A1rw, A1rwC)+M3 has the lowest inner MAE (568 vs 575 s for A1rw+M3), but the
margin is below the pre-declared 20 s threshold, so A1rw+M3 stays the presented model. Outer numbers are for
information only. Disclosure: an earlier analysis on 2026-12-09 (`rca_analysis/hmm_wear_poc.py`) loaded the
already-published A1rw outer refit forecasts outside a milestone (no new model exposed).

## 2026-12-09: Protocol v8, Nonastreda leave one tool out (owner's decision, RCA IT-004, ledger Q-009)

The owner decided to split Nonastreda leave-one-tool-out: 10 outer folds, each refitting on 9 tools and testing on
the 10th; 4 inner rotations per outer fold, each validating one tool, so inner fits train on 7 tools (v7: 5). The
count of 4 inner rotations is kept because `wp09/score.py` and `tools/rca/metrics.py` read exactly 4. Folds are served
from the pinned file `labelsets/nonastreda-loto-v1/folds.json` (sha256 61bea92b...), built by
`rca_analysis/build_loto_folds.py`, through the release overlay (`wp09/paths.py check_folds`); the release itself
is unchanged. `configs/wp09.json` `outer_folds` becomes 0-9 and the version
`wp09-final-v8-nonastreda-loto-wear110-labels-unsealed-gpu-hmmlr-bag-ref`. The evaluation-key change is reported by
`tools/rca/guard_tests.py` by design; this entry is the owner's approval. The owner also applies the split-audit
change to `tools/rca/metrics.py` (reads the SHA-verified folds overlay). The baseline is not re-run as a whole; the
reference arm A1rw runs under the same v8 folds in the same run as the new arm A1rwW, so the comparison is
like-for-like. v7 and v8 numbers are not comparable. MATWI keeps the release folds.

## 2026-12-11: Outer-test exposure, IT-006 A1rwWF under protocol v8 (owner-authorised; test peek 4)

The owner authorised the outer read of the IT-005 wear-rate experiment (continued as IT-006 after the life-filter
padding fix) and, on 2026-12-10, kept only the A1rwWF runs. After the inner decision was recorded in the RCA ledger
(paired inner OOF, folds 0-6: A1rwWF 488 s vs A1rw 615 s, -127 s [-191, -61], 9/10 tools; rule >= 20 s and >= 6/10
met), the outer refit forecasts of A1rwWF for all 10 v8 folds (runs IT-006-proxy-656c16a ... a9b4f39, listed in
`rca_analysis/v8_env.sh`) were read once with `rca_analysis/a1rw_posthoc.py` and `a1rw_report.py` into
`docs/v8/A1rwWF/` (counted outer-test peek 4). Inner-chosen A1rwWF+M3: outer 520 s vs elapsed 701 s (-181 [-360, +14],
6/10 tools); raw A1rwWF 503 s. No A1rw or A1rwW outer refits exist under v8, and nothing was selected on outer numbers.
Report: `docs/v8/V8_A1RWWF_REPORT.md`.

## 2026-12-11: A1rwWF adopted as the new baseline (owner's decision, RCA IT-006, ledger Q-012)

The owner adopted A1rwWF (A1rw + wear-rate pathway + learned life filter, `wp09/life_filter.py` with the padding fix
69ad3ee; IT-004/IT-005 code ab1bbb2, 8daf846) as the new baseline model under protocol v8, "because the others use
a post-hoc filter while it doesn't". Evidence: paired inner OOF folds 0-6, A1rwWF 488 s vs A1rw 615 s (-127 s
[-191, -61], 9/10 tools); outer (peek 4) 503 s vs elapsed life 701 s. The rca-reviewer verdict was NEEDS_MORE
(reviews/RCA-IT-006.md): causality-probe flags on the reference arm A1rw (H-007 unresolved), no completed tests job
(including a Mantis-8M checksum mismatch present since IT-000), learned filter not shown better than post-hoc M3
(A1rwW+M3 456 s), H-006 mechanism not confirmed. The owner waived these for the adoption; they stay open as
follow-up work. Report: `docs/v8/V8_A1RWWF_REPORT.md`.
