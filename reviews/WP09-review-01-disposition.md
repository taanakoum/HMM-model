# WP09 review 01: dispositions (2026-11-26)

All findings were addressed before any freeze, packing or cluster submission. Unit suite after fixes: 63 tests, all passing. Real-data trainer smoke rerun (`artifacts/wp09/smoke.json`) is identical to the pre-fix run: same best epochs, calibration scale 0.8 and thresholds.

| # | Severity | Disposition |
|---|---|---|
| 1 | major | Fixed. Exclusive per-fit lock (`train.acquire`, O_EXCL, stale after 6 h). Unique `.pid.tmp` names for the JSON and `.pt`. One immutable plan per submission (`plan-<time>.json`, passed to the sbatch script). `submit_wp09.sh` refuses while `p14-wp09` jobs are queued. Tests: `ReviewFixes.test_per_fit_lock_is_exclusive`, `test_named_plans_are_immutable` |
| 2 | major | Fixed. Resume (`jobs.finished`), `refit_epochs` and `calibration` all require `freeze_sha256` equal to the current freeze. `status` reports stale results. Tests: `test_inner_results_from_another_freeze_are_rejected`, `test_resume_counts_only_current_freeze` |
| 3 | minor | Fixed. The collect job exits 1 on integrity problems. The tar excludes its own open log, locks and tmp files. No fallback archive |
| 4 | minor | Fixed. Script `cd`s to the repository, `env.sh` is sourced before `set -u`, extra sbatch options go after `--` |
| 5 | minor | Fixed. wp02/04/05/06 and real-force-training configs are added to the freeze |
| 6 | minor | Fixed. The memo key now includes `p.interaction`, as in the template |
| 7 | minor | Fixed. Test scoring refuses fewer than 90 refits or mixed freezes (`--allow-incomplete` gives a labelled partial report). All metrics are seed-averaged per tool over the same tool set as the MAE. Tools without positive labels are skipped and listed. Warning recall/FPR are summarized |
| 8 | minor | Fixed. `recompute.py` checks completeness (every tool × 3 seeds), raw and calibrated coverage, interval score, and the selected arm, using its own selection from the inner results |
| 9 | minor | Fixed. G2 uses the registered plain mean log-bias; unscorable tools are recorded |
| 10 | minor | Fixed. Calibration output and docstring are labelled "approximate empirical (inner OOF, applied to refit)" (contract §9.8) |
| 11 | minor | Fixed. Runbook extraction status and test claim corrected, `tests/unit/test_wp09_paths.py` added, smoke evidence stored |
| 12 | minor | Fixed. The plan adds the last refit's tail and a 1.3 contention factor; the runbook explains both |
