# VLT-HMM Milestone 1: repository and data audit (spec §2, §7.5, §39.1)

Date 2026-12-06. RCA iteration IT-010, commit d765cbd. Data facts come from the read-only audit job `wp10/audit.py`. It ran
on a Ruche compute node in run **IT-010-smoke-d765cbd-1206-170512** (CPU, 0 GPU-h), output
`artifacts/wp10/audit/manifest.json` in that run. Folder inventories of the full download were listed on the login node
with `ls`. Code facts are file:line on commit d765cbd.
Nothing in this audit reads outer-test results. No label or target value is written. Only field names, label
vocabularies and endpoint kinds are recorded.

## 0. Verdict
- **No unresolved critical data-integrity issue.** Checked:
  - folds are disjoint, and every tool is tested exactly once;
  - events are chronological, with no negative interval;
  - all 10 endpoints are exact;
  - text never appears without its force source;
  - inputs are label-free.
- **Spec assumptions differ in places** (§1). The repository definitions stay unchanged.
- **The current report text is force-derived** (conflict 1, §7). This confirms the switch to synthetic logs (§46, M1b).
- **WP09 baseline: reproduced** (§9).
- **Gate status (M1):** passed on the integrity criterion. Conflicts 1, 2 and 4 were already decided in REPO_RECONCILIATION. Conflict 6 is answered by the user (Q-011), but not yet in effect (§10).

## 1. Spec assumptions vs repository

| §2 assumption | Found | Evidence |
|---|---|---|
| NONASTREDA, about 512 observations | 512 raw records (MAT rows) = 512 photos per camera folder. After the endpoint rule, 313 pass-end events and 303 inspection events | manifest `force_mat.rows`, `release.events_per_tool` |
| Ten physical tools | T1–T10 | `raw_files`, `release.folds` |
| Multivariate force | 3 axes Fx, Fy, Fz in every row | `force_mat.axes_per_row = {3: 512}`; `wp01/acquire.py:51,96` |
| Independent images | the tool photo is real and independent of force (`tool/` folder) | `wp01/acquire.py:115-116` |
| Independent text | **No.** The report is generated from the force window | §7 |
| Mantis-8M / DINOv2 / Qwen3 | pinned, frozen | `configs/encoders.json`; `wp04/encoders.py:40-89` |
| d = 64 | 64-d adapter tokens: force 16, image 9, text 1 | `wp04/adapters.py`; `configs/wp04.json` |
| F0 / F1 | both present | `wp05/fusion.py:22-336` |
| 4 stages, 3 regimes, 1 absorbing state | 4 forward-only stages, 1 absorbing state. Regimes are 1 (A0/A1/A1r) or 3 (A2), so K_S = 5 or 13 | `wp03/model.py:104-139` |
| CT factorial HMM | log-domain float64 filter on cutting-time intervals | `wp03/core.py:136` |
| Neural + first-passage RUL | lognormal mixture and first-passage mean | `wp06/model.py:134-141` |
| A0, A1, A2 | A0, A1, A1r, A2, plus A1c (MATWI only) | `configs/wp09.json` `architectures` |

## 2. Data loading and preprocessing

**Data roots**
- Compute jobs read `$P14_DATA=$WORKDIR/p14_data` (`slurm/env.sh:20-22`). It holds only the release inputs: `forces_xyz_raw.mat` and `tool/` with 303 photos (one per inspection event).
- The full publisher download is `$WORKDIR/rul_data/raw/nonastreda`. Its contents:
  - `chip/` 512 jpg, `tool/` 512 jpg, `work/` 512 png, with identical id sets;
  - `labels.csv`, `labels_reg.csv`;
  - `MANIFEST.json` (Mendeley doi:10.17632/m892d2wtzh.1, sha256 per file).

**Readers and what they produce**

| File | Reader | Product |
|---|---|---|
| MAT, CSVs, photos | `wp01/acquire.py:64-135` `read_non` | per-record id, run, block, label, wave hash, usable flag, trimmed pass |
| (records) | `wp01/lifecycle.py:182-278` | release events, targets, tails |
| (release) | `wp01/build.py:85-280` | release files |
| MAT | `wp02/data.py:71-155` | descriptor cache |
| photos | `wp06/multimodal_features.py` | DINOv2 tokens |
| (descriptors) | `wp06/multimodal_features.py` | report text and its Qwen embedding |
| MAT | `wp07_repair/features.py` | Mantis tokens and quality |
| all three | `wp09/extract.py` | orchestrates them |

**Never read**
- `chip/` and `work/` (no reference in any module).
- The `labels_reg.csv` columns (only its id set is checked, `wp01/acquire.py:67-77`).
- MAT row fields 2 (a 1-character string, "1" in the example) and 4 (a struct `s0,s1,s2,arr`).

## 3. Dataset manifest (job-computed)

| Tool | MAT rows (raw records) | raw recording s, median (min–max) | trimmed pass s, median | pass-end events | with force | without force (copied/quarantined) | inspections (photos) |
|---|---|---|---|---|---|---|---|
| T1 | 40 | 98.5 (91.6–103.3) | 97.0 | 31 | 22 | 9 | 30 |
| T2 | 56 | 98.4 (80.1–99.2) | 96.6 | 40 | 30 | 10 | 39 |
| T3 | 52 | 98.2 (84.9–98.9) | 96.5 | 20 | 15 | 5 | 19 |
| T4 | 40 | 97.9 (94.9–98.8) | 96.5 | 22 | 17 | 5 | 21 |
| T5 | 48 | 98.4 (94.5–99.4) | 97.1 | 16 | 12 | 4 | 15 |
| T6 | 60 | 98.7 (52.0–99.5) | 97.1 | 24 | 18 | 6 | 23 |
| T7 | 56 | 98.8 (78.5–152.7) | 97.2 | 47 | 35 | 12 | 46 |
| T8 | 52 | 98.7 (96.8–99.3) | 97.4 | 27 | 20 | 7 | 26 |
| T9 | 52 | 82.5 (78.1–123.1) | 81.1 | 44 | 33 | 11 | 43 |
| T10 | 56 | 123.4 (114.5–124.3) | 122.2 | 42 | 32 | 10 | 41 |
| **total** | **512** | | | **313** | **234** | **79** | **303** |

**Notes on the table**
- All 512 MAT rows are finite. Every source record has `force_usable` and timing `completed_pass_trim_20_5000_half`.
- The 199 records after each tool's first `dulled` label are not part of the lifecycle (`wp01/lifecycle.py:235-236`).
- The 79 pass ends without force are same-tool copies released only at the latest member, or cross-tool duplicate hashes in quarantine (`wp01/lifecycle.py:139-159`). They keep their exposure.

**Force**
- **Channels:** Fx, Fy, Fz.
- **Units:** not stated in the data. The code treats the values as newtons (`configs/quality.yaml`) with no calibration step. The MAT name is `forces_xyz_raw`.
- **Sampling rate:** not stored in the MAT (no time vector). The code assumes 1000 Hz (`wp02/data.py:126`, `wp07_repair/features.py:64`, `configs/wp04.json`). At 1000 Hz the raw recordings last about 98 s (T9 about 83 s, T10 about 123 s), consistent with one cutting pass each. The rate itself cannot be verified from the data.

**Windowing**
- Active-pass trim (`wp01/acquire.py:98-114`): envelope ≥ half of the baseline.
- Causal window: the last 8192 samples (8.192 s) of the event's own pass (`wp02/data.py:127-128`).
- 60 descriptors per event: 36 absolute values plus the change from the causal first-4-operation reference (`wp02/features.py:6-113`).
- Mantis input: 16 chunks of 512 samples per axis, pooled into 4 time bins, giving a (3,4,256) tensor (`wp04/encoders.py:101-171`).
- **Mantis encodes each axis independently** (`values.reshape(-1,1,512)`, L149). The cross-channel variant T0x of §47.5 applies.

**Images**
- **Folder used:** `tool/` only.
- **Resolutions:** 1550×500 (232 photos), 3100×1000 (69), 1550×550 (2); all RGB.
- **Preprocessing:** central square of side min(w,h), resized to 256, center-cropped to 224, ImageNet normalization (`wp04/encoders.py:174-211`). The 1550×550 frames therefore get a slightly wider field of view (minor).
- **DINOv2 tokens:** CLS plus a 2×4 pooled grid, so 9 tokens of 384 (`wp04/encoders.py:214-225`).
- **Acquisition timestamps exist:** EXIF DateTime is present in **all 303 photos** (e.g. 2022:06:23 17:10:16). The pipeline does not use them. A photo is attached as event `<rid>/image` at the same exposure τ as its pass end, with `availability_basis="ordinal_after_pass"`, and is processed after it (`wp01/lifecycle.py:253-266`). `capture_ns` and `availability_ns` are None.
- **Ids:** `T<k>R<run>B<block>`, sha256 per file.

**Availability pattern**
- Pass ends with force: 234 of 313.
- A photo exists after every pass except the endpoint pass.
- At a pass end, the newest photo is the one taken after the previous pass. It is historical (`seen`), never fresh at a later pass end (`wp05/fusion.py:106-216`).
- Text exists exactly where force exists: 0 texts without force.

**Operating conditions**
- None known for any tool. `physical-context.json` has speed, feed, depth and material all null with known=false.
- The context vector is `[nan,nan,nan,0,0,1]` (`wp02/data.py:64-68`).
- The 16-d condition embedding is therefore a learned constant on Nonastreda (`wp07_repair/inputs.py:15-42`). This is conflict 2 (already decided).

## 4. RUL target, units, termination

**Target and units**
- **Clock:** `non-gap-v1`. Units are seconds of cutting time: cumulative trimmed pass durations in `(run, block)` order, in integer ns, not wall clock (`wp01/lifecycle.py:60-136, 182-278`; `wp02/data.py:21`).
- **Missing interior runs:** each counts 4 passes at the causal median duration of the tool's earlier passes.
- **Target:** `rul_s = endpoint − τ`, with `target_kind="time_to_observed_dulling"`. The endpoint is the first pass whose photo label (`labels.csv` `image_label`: sharp 197, used 160, dulled 155 over 512 records) is `dulled`, with declaration basis `first_dulled_inspection_after_pass`.
- **Valid targets:** `rul_valid` holds only for pass ends with rul > 0. The endpoint pass itself is excluded from training (`wp09/train.py:121, ~355`).
- **Endpoints and censoring:** all 10 tools have **exact** endpoints. No censoring occurs on Nonastreda. The code supports right and interval censoring (`wp03/core.py:222-247`, `wp06/model.py:221-280`).

**Termination semantics**
- The final observation is "first photo judged dulled", not physical failure (consistent with §44).
- `labels_reg.csv` holds wear measurements (gaps, flank wear, overhang) and `tool_label` (1/2/3). Neither is used.

## 5. Splits (§6)
- **Construction:** locked WP01 release, `wp01/splits.py:6-24`: sha256-ordered partition into 5 outer folds × 2 test tools. Each fold has 4 inner rotations (6 train / 2 validation). The monitor tool is chosen by sha256 order (`wp09/train.py:132-140`). Inner fits use 5 fit tools, 1 monitor tool and 2 predicted tools.
- **Job-verified folds** (test | inner validation pairs):
  - fold 0: T3,T5 | T2T7, T1T9, T6T8, T10T4
  - fold 1: T2,T9 | T3T7, T4T8, T1T6, T10T5
  - fold 2: T1,T10 | T2T3, T7T8, T6T9, T4T5
  - fold 3: T6,T7 | T10T3, T5T9, T1T8, T2T4
  - fold 4: T4,T8 | T1T6, T3T5, T10T7, T2T9
- **Integrity:** every tool is tested once (`every_tool_tested_once=true`). An overlap guard is at `wp09/train.py:335-336`.
- **§6.1 development split** (7/1/2): not used. The nested 5×4 CV plays both roles. Only inner OOF decides, and the outer test is read only at counted milestones (2 reads so far).
- **§6.3 LOTO:** not implemented (optional; M9).

## 6. Leakage safeguards (§6.4, §39.1)
- **Fit-tools-only statistics:** coordinate scales, fallback references, the observation map and the condition scaler are fitted on fit tools only (`wp05/fusion.py:70`, `wp02/features.py:70-88`, `wp05/observation.py:12-62`, `wp07_repair/inputs.py:26`).
- **Encoders:** pretrained externally and frozen. Extraction covers all 10 tools with label-free, statistics-free transforms (`wp09/extract.py`, `wp09/paths.py:95-121`).
- **Early stopping:** on the monitor tool. Calibration and refit epochs come from the inner OOF (`wp09/train.py:666-699`).
- **Dynamic causality probe:** `tools/rca/leakage_probe.py` forecasts each validation tool on prefixes and on the full event list and requires identical forecasts. It passes on every harvested run.
- **§39.1 items:**

| §39.1 item | Status | Evidence |
|---|---|---|
| ten tools identified | ok | job manifest |
| disjoint split | ok | job manifest; `test_wp09.py::Scopes`; `test_wp01.py` |
| chronology | ok | `chronological_per_tool=true` |
| nonnegative Δτ | ok | `negative_intervals=0` |
| future image/text cannot align earlier | ok | photo after its own pass; `test_wp05.py`, `test_missing_modality_fusion.py`, leakage probe |
| preprocessing on training data | ok | listed above; `test_wp02.py::ScopeTests`, `test_wp04.py` |
| target units consistent | ok | one clock, seconds |
| censoring semantics | ok | all exact; `test_wp01.py`, `test_wp03.py` |
| padding excluded from loss | ok | `test_missing_modality_fusion.py`; `test_wp09_e2e.py` |
| windows never cross tools | ok | the window comes from one record's own pass (`wp02/data.py:127`) |

## 7. Text audit (§7.5) and origin of the report text (conflict 1)

**Origin**
- `wp06/multimodal_features.py:28-43` `report_text(log_rms)`, called at L87-93 with `series.absolute[i][:,1]`: the per-axis log RMS of the current 8.192 s force window.
- Each axis is mapped to a decade band: "Measured trailing-window force RMS: Fx from 100 to below 1000 N, Fy from 10 to below 100 N, Fz from 10 to below 100 N."
- The job recomputed every phrase from the descriptor cache and matched the stored `reports.npz` exactly (`phrases_not_in_cache=0`).
- The text is a deterministic function of the force window. It is not independent evidence and violates §3.7.

**Leakage checks**

| §7.5 item | Result |
|---|---|
| ground-truth RUL, targets or paraphrases | none |
| future wear outcomes, failure dates, inspection results | none |
| final lifecycle length | none |
| tool identifiers | 0 of 9 phrases |

- Only 9 distinct phrases occur, and their only numbers are the band limits 1/10/100/1000.
- Outcome or lifetime words: none.
- Text is withdrawn whenever its force source is hidden (`wp05/replay.py:156-170, 249-250`; tests in `test_wp05.py`).
- **Verdict:** leak-free, but redundant with T and nearly constant (9 phrases).
- **Resolution:** already decided (§46): synthetic maintenance logs in M1b. WP09 keeps the original text.

## 8. Architectures, encoders, heads, training (summary; details in CODEMAP.md, PIPELINE.md)

**Architectures and fusion**
- A0 (F0, K_O=1), A1 (F1, K_O=1), A1r (F1 with embedding reference), A2 (F1, K_O=3), A1c (MATWI).
- F1 cross-attention needs 2 fresh sources with 2 distinct roots. On Nonastreda this almost never happens: force and report share one root, and photos are never fresh at pass ends.

**Observation map and HMM**
- Observation map: whitened 16-d PCA of fresh fusion summaries, fitted on fit tools.
- HMM emission: Gaussian, σ in [0.05, 10]. Degradation rates are initialised from the training mean life. Initial prior 0.97 on stage 0.

**Heads and training**
- Heads: trunk Linear(139,64) and 4 lognormal heads. The neural mean is 100·Σγ·exp(μ+σ²/2), next to the first-passage mean.
- Training: phases fusion 50 → hmm 100 → expert 50 → joint 30 epochs, patience 10, AdamW, clip 1, 2 tools per update.
- Refit uses the median inner best epoch. The interval scale is calibrated on the inner OOF. The bag combines the 4 inner fits and the refit.
- Checkpoints: one `.pt` per fit. A freeze hash refuses changed code (`wp09/freeze.py`, `wp09/train.py:98-107`).

**Tests:** 7 files in `tests/` and 12 in `tests/unit/`, covering release, descriptors, CTMC, encoders, replay and fusion, heads, the WP09 end-to-end path, few-shot, references and missing modalities.

## 9. Baseline reproduction (Stage 0)
- **IT-000-full-9f9e2a4-1206-002730:** the registered v6 protocol, 115 fits, all completed.
- **Inner OOF equal-tool MAE (s):** A0 926, A1 1005, A1r 1070, A2 992. Elapsed-life control 1063, first-passage 1367–1438, coverage90 0.90.
- **Replay:** IT-002-replay-5539e71-1206-104101 (5 folds × 4 inner rotations, A1) is **bit-identical** to the baseline's inner fits (reviews/RCA-IT-002-proof.md).
- **Verdict:** the comparison baseline is reproducible (Stage 0 satisfied).
- **Best model so far:** the WP09 baseline. No RCA change (IT-003 to IT-009) was accepted.

## 10. Open items
1. **User-applied config (Q-009, Q-010, Q-011, answered A).** The agent cannot edit `rca.config.json` (hook-protected). The user runs `python3 notes/vlt_apply_user_decisions.py`. The stage.py wp10 mode follows in M2.
2. **Photo timestamps.** EXIF timestamps could verify the photo-after-pass ordering (§7.3) independently. Recommended as a cheap check in M1b; not critical, since no timestamp is used.
3. **Sampling rate.** The 1000 Hz rate is an assumption carried by the code (the publisher states it, the data cannot confirm it). §10.1 PatchTST L/P/S will use it.
4. **Unused data.** `chip/` and `work/` photos and `labels_reg.csv` exist but are unused. Using chip or work photos would be a new modality decision for the user. `labels_reg` holds wear labels and is forbidden as input.
5. **Repository hygiene.** Untracked pycache files remain, and the user's commit added `wp02/__pycache__/*.cpython-314.pyc`.
