# WP09 audit: RUL-Fuse problems and data preparation (2026-11-28)

This audit asks two things: whether the problems found in the RUL-Fuse repository (RUL-Model, F0 design) also exist in this model, and whether data preparation follows grouped-RUL standards without opening overfitting or leakage channels. Every check below cites code and, where possible, a test that fails if the property breaks.

## A. RUL-Fuse problems

| # | RUL-Fuse problem | This model | Evidence |
|---|---|---|---|
| 1 | Signal expert counted as present at force-missing points (about 25% of Nonastreda points): a mask-token prediction is gated as fresh evidence | **Absent.** A modality enters the gate and the HMM only when it is *fresh*, meaning delivered at that event. A pass end whose recording is a copy carries no force reading (`wp06/real_development.py: force_events`, empty source → no reading). At such an event: fusion weight 0, `h = 0`, HMM emission log-likelihood 0 (time propagation only). Stale content reaches the readout only through the history, together with its age | `test_missing_force_event_supplies_no_hmm_evidence_and_no_gate_weight`; `tests/unit/test_missing_modality_fusion.py` (7 tests). Release: 79 of 313 Nonastreda pass ends have no force (25.2%) |
| 1b | Image uncertainty did not grow with photo age | **Absent.** Photo age enters the status embedding, the gate and the HMM emission context, so the emission mean and SD can depend on age. An old photo is never fresh again | `test_old_photo_is_not_fresh_at_later_pass_ends`; `wp03/model.py: Packet.context` |
| 2 | Whole-life modality dropout 0.3; no consecutive outages; no photo thinning | **Covered.** Steady-state curriculum (`wp05/replay.py: training_view`): 40% natural, 30% permanent subset, 20% block, 10% packet. That is about 15% whole-life loss per modality, comparable to RUL-Fuse's corrected 0.1. Blocks hide 1, 3 or 5 consecutive operations (RUL-Fuse's fix). Packet mode drops modalities per event at random, which is a superset of regular photo thinning | `tests/test_wp05.py::test_delays_blocks_and_keyed_resume` |
| 3 | Gate fed expert scales; overfitted experts claim small scales and win | **Not applicable.** No gate input is a predicted scale. The gate sees content, measured quality, age and freshness only. Elapsed time and usage do not enter the gate (they enter only the direct readout) | `wp05/fusion.py` gate input (77 = 64 + 5 + 5 + 3) |
| 4 | RUL in passes | Not applicable. Exposure is cutting seconds; RUL-Fuse's question was specific to its window metric | – |
| 5 | Readout-only photo input | Not applicable (architecture-specific) | – |
| 6 | Best-checkpoint picking on the validation tool inflates results | **Absent.** Inner fits early-stop on a separate *monitor* tool, never on the validation tools that produce out-of-fold predictions. The refit runs each phase for the median inner best epoch, with no monitor and no checkpoint choice. Test labels are never loaded | `test_refit_never_selects_a_checkpoint`; `wp09/train.py: roles_split, refit_epochs` |
| 7 | Decisions made after seeing test scores | **Absent.** Everything is registered in `configs/wp09.json` before any fit. Test scoring refuses to run without a reviewer unlock naming the freeze hash | `tests/unit/test_wp09.py::test_test_scope_is_locked_without_unlock` |

## B. Data preparation against grouped-RUL standards

| Standard | Status | Where |
|---|---|---|
| Splits by physical unit, never by pass or window | Pass. 5 outer folds partition the tools; inner rotations partition the training tools into fit, monitor and validation | `wp09/train.py: roles_split`; `test_outer_folds_partition_and_roles` |
| No label or endpoint field in model inputs | Pass. Event payloads hold force tokens, descriptors, image and text embeddings and quality only. Run and file identity is never an input. Targets are loaded separately, for training tools only | `wp09/train.py: load_outer`; `wp05/batch.py: pack` |
| The photo that declares the endpoint is not an input | Pass. Each tool's last input is the inspection *before* the dulled one (`final_prefix_event_id`, e.g. T1R9B2/image; endpoint T1R9B3/end/declaration) | release `targets.json` tails |
| No post-endpoint data in training | Pass. Training traces keep only events strictly before the endpoint | `wp09/train.py: get(train=True)` |
| Causal features | Pass. Descriptors use the trailing 8.192 s of the completed pass. Prefix-relative values use only that tool's operations 1–4 as they arrive (a training-fold fallback before then). Reports restate the current window | `wp02/features.py: replay`; `tests/test_wp06.py::test_future_packet_cannot_change_earlier_gradients` |
| Normalisation, PCA and condition scaling fitted on fit tools only, each tool weighted equally | Pass | `wp04/adapters.py: CoordinateScale.fit` (refuses other scopes); `wp05/observation.py: fit_map`; `wp07_repair/inputs.py: Conditions` |
| Equal tool weight in losses and metrics | Pass. Per-tool means first; 2 tools per update | `wp05/fusion.py: losses`; `wp06/model.py: objective`; `wp09/score.py` |
| Fixed, label-free text bins | Pass. Decade bins (`10 to below 100 N`), not fitted to data | `wp06/multimodal_features.py: report_text` |
| Causal exposure clock | **Minor exception.** Earlier passes that share a copied Nonastreda force file get that file's duration, and the file belongs to a later pass. A causal median substitute moves the endpoints by −0.70% to +0.93% (max 35 s on T9), and the information carried about the endpoint is negligible. Kept as released; listed in limitations | `DECISIONS.md` 2026-11-28 |

## C. Overfitting channels

Evidence from development: unseen-tool error rose from 820 to 1,266 s (Nonastreda) and from 1,079 to 2,094 s (MATWI) between short and long training, and every learned MATWI model was worse than the constant predictor. The data cannot support capacity that memorises per-tool lifetimes: there are 5 fit tools per inner Nonastreda fit, and about 9–10 for MATWI. Mitigations in this run:

1. **Patience-10 early stopping on a monitor tool, and refit at median inner epochs.** This addresses the main cause.
2. **Tool-identifying inputs.** Prefix-relative descriptors remove each tool's absolute level. MATWI operating conditions are nearly unique per set (17 sets, 15 distinct speed/feed/depth/material combinations), so the condition embedding can serve as a tool ID. The **A1c arm** hides conditions with probability 0.3 per tool and epoch during training. The inner out-of-fold rule picks between A1c and A0/A1/A2. The test set plays no part in that choice.
3. **The outage curriculum** stops the model leaning on one modality.
4. **Equal tool weighting.** Long-lived tools do not dominate the loss.

Not changed: architecture width and the registered phase ceilings. Changing either would need evidence from inner fits, and none exists yet.

## D. Few-shot design and why labels from the target tool are a diagnostic only

One exact RUL label at any pass gives that tool's lifetime: endpoint = elapsed time + RUL. A model given k ≥ 1 labels of an unseen tool has therefore been given the answer. The `label_endpoint` control in the adaptation diagnostic is exactly right from one label (test `test_one_exact_label_reveals_the_lifetime`). The run therefore separates:

- **Leakage-free few-shot (strict, sealed until the unlock).**
  - MATWI cross-material: forecast RVS304 tools from CK45 tools plus k = 0, 1, 2, 3 complete RVS304 lives. The target tool is never seen.
  - Nonastreda learning curve: 2, 4 or 7 training tools.
- **Per-tool adaptation (target-exposed).** On inner validation tools only, so the outer test stays sealed: a bias or fine-tune from the first k = 3, 5, 10 labelled pass ends, scored from operation 13 on the same points as zero-shot.

## E. Local verification (laptop, 2026-11-28)

- `tests/unit/test_wp09_fewshot.py`: 17 tests pass. They run the real `wp09.train.fit_and_forecast` end to end on synthetic tools.
- `tests`: 41 pass.
- `tests/unit`: 50 tests; the one error is `test_wp09_paths`, which needs the Ruche caches and passes in the `p14-prepare` job.
- No real-data fit can run locally: the encoder caches are built on Ruche by design.
