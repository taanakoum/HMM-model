# WP09 review 02: dispositions (2026-11-27)

All findings were fixed before the final code archive was built. Unit suite: 33 tests; 32 pass locally, and `test_wp09_paths` needs the caches built on Ruche (it runs in the `p14-prepare` job). Code tests: 41 pass.

| # | Severity | Disposition |
|---|---|---|
| 1 | major | Fixed. `recompute.py` reads the seed count from `configs/wp09.json` and flags architectures with no refit. Test: `ReviewTwoFixes.test_recompute_completeness_uses_registered_seeds` |
| 2 | major | Fixed. The results archive includes `artifacts/wp09-multimodal` and `artifacts/wp09-mantis` (everything the freeze lists). The code archive is rebuilt as the last step |
| 3 | major | Fixed. The freeze identity is content-only (no timestamp). `run_all.sh` moves earlier fits to `artifacts/wp09/fits-before-<time>` before a new extraction. Test: `test_freeze_identity_is_content_only` |
| 4 | minor | Fixed. Forecast batches are no longer kept, and the training LRU holds 16 entries |
| 5 | minor | Fixed for extraction (2 CPUs, the threads the extractors use). The refit running alone on 2 of 8 CPUs is documented in PIPELINE.md and accepted, because changing thread counts would change floating-point reduction order |
| 6 | minor | Fixed. The lock records the SLURM array job and task, so a requeued element takes over its own locks while other elements still wait. Test: `test_requeued_element_takes_over_its_own_lock_only` |
| 7 | minor | Fixed. `env.sh` refuses an empty `$WORKDIR` and exports `HF_HUB_CACHE`. `hub_snapshot` and `prefetch` both honour it |
| 8 | minor | Fixed. `submit_wp09.sh` plans only configurations with missing fits (`--only-missing`), exits when nothing is missing, and aborts without touching locks if `squeue` fails. Test: `test_only_missing_plan_skips_complete_configurations` |
| 9 | minor | Fixed. The runbook adds a `p14-precheck` job that runs both suites on Ruche before the extraction is spent |
| 10 | minor | Fixed. PIPELINE.md says 88 views in total, the recompute docstring follows the protocol, and status/WP08.json says 150 fits |
