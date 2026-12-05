# WP09 review 03 (fresh agent, 2026-11-28): findings and disposition

A fresh agent reviewed the code base for holes in testing, validation and the pipeline. It had full project context, read the core modules and ran experiments on synthetic tools. It edited nothing. The main agent fixed the findings below.

| # | Severity | Finding | Disposition |
|---|---|---|---|
| 1 | Major | Unsealing changed more than labels: refits and studies switched to the 16-view small suite (the registered 88-view outage evaluation was silently lost), and adaptation ran on study fits | **Fixed.** Views and adaptation now depend on the role, not on sealing: inner fits get the small suite, refits and studies the 88-view suite. Adaptation runs on inner fits, and on refits when the run is unsealed, never on study fits. Test: `test_refit_forecasts_the_full_view_suite_with_reported_labels` |
| 2 | Critical (transient) | Adaptation read test-tool endpoints, so every unsealed refit would crash with `KeyError` after training | **Fixed** before the report. Adaptation uses the causal prefix and needs no endpoint. Tests: `test_report_labels_cannot_change_any_forecast` and the end-to-end refit |
| 3 | Major | No test covered `run_task` → refit → calibration → atomic write, or resume; some tests could not fail | **Fixed (main part).** `tests/unit/test_wp09_e2e.py` runs the real `run_task` for 4 inner fits and a refit, checks median-epoch transfer, inner calibration, the 88 views, reported labels, resume and element resume, and that saved fits rebuild to the stored forecasts. It immediately found a real bug: saving weights crashed on non-tensor state entries, which would have failed every fit on the cluster. Moved a misplaced `unittest.main()`. **Open:** a synthetic score-vs-recompute agreement test, and making the `--only-missing` and two source-grep tests behavioural |
| 4 | Minor | The pilot ignored `run_datasets`; a CPU pilot could size a GPU plan | **Fixed.** The pilot uses the run datasets and records its device. The planner ignores a pilot from another device or without every run dataset |
| 5 | Minor | A refit does more updates per epoch (8 tools: 4 updates) than the inner fits whose best epochs it copies (5 tools: 3 updates) | **Documented** (PIPELINE.md §6). It follows the registered protocol (contract: median best epochs, same per-epoch schedule) |
| 6 | Minor | `run_task` could recompute a fit finished by another process between the existence check and the lock | **Fixed.** Re-checked after the lock is taken |
| 7 | Major (GPU) | CUDA determinism was claimed but not implemented | **Fixed.** `CUBLAS_WORKSPACE_CONFIG`, deterministic cuDNN and `torch.use_deterministic_algorithms(True, warn_only=True)`. Verified on the laptop GPU: two GPU fits give identical weights (`test_gpu_fit_is_reproducible`), and the same weights forecast the same on CPU and GPU to 1e-4. `gpu_check.sbatch` repeats both on Ruche before training |
| 8 | Minor | Lock staleness (6 h) without a heartbeat | **Accepted.** Every element's limit is shorter (GPU 4 h, CPU 3 h) |
| 9 | Minor | `score --scope inner` read inner files from any freeze | **Fixed.** Current freeze only |

The reviewer verified these as sound:
- causality (prefix forecasts equal full-trace forecasts under three views);
- CPU determinism across processes;
- labels (RUL = endpoint − τ; the dulled photo is not an input);
- every fitted statistic is scoped to fit tools;
- the monitor is disjoint from the validation tools;
- baselines use the same point set as the model;
- score and recompute use the same rules.
