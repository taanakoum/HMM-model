# WP09 review 01 (fresh, independent reviewer)

Scope: wp09/{paths,extract,train,jobs,freeze,score,recompute}.py, configs/wp09.json, slurm/*, scripts/pack_for_ruche.ps1, requirements-ruche.txt, RUCHE_RUNBOOK.md, status/WP08.json, tests/unit/test_wp09.py. Template: wp07_repair/train.py `run`. Contract: Project14_Implementation_Prompt.md sections 9, 9.1, 12, 14, 18.4, 19, 20, 22.

## Verdict: PASS WITH FINDINGS

No critical finding. I found no leakage path from outer-test labels or endpoints into any training task. The trainer matches the registered protocol and the template, apart from one harmless memo-key difference. Two major findings are operational and should be fixed before submission: concurrent duplicate execution on resubmit, and stale inner results feeding a refit. One precondition is still open: the all-tool extraction has not finished (finding 11), so the package cannot be frozen or packed yet.

## Commands run (workspace root, one Python process at a time)

| Command | Exit |
|---|---|
| `python -B -m unittest discover -s tests/unit -p "test_wp09.py" -v` | 0 (11 tests OK) |
| `python -B -m unittest discover -s tests/unit` (runbook §4 suite) | 0 (57 tests OK, 0 skipped) |
| Import trace with an audit hook: import wp09.train, wp07_repair.inputs, wp07_repair.warning, wp09.jobs, wp09.score and record every non-.py file opened | 0. No transformers or timm imported. Opened: configs/real-force-training.json, real-multimodal-history.json, wp02.json, wp04.json, wp05.json, wp06.json, wp09.json |
| In-memory smoke (scratchpad script, writes nothing to the workspace): `load_outer("nonastreda",0)`; `events_for` on the fold-0 train tools only (original reviewed caches); `fit_and_forecast(A2, seed 0, inner0)` with ceilings 4/4/4/4 and patience patched to 1; then rerun with fixed `epochs` = the inner best epochs | 0. Test-tool labels in `labels`: 0. Early stopping triggered (fusion best 2 of 3 run, expert 2/3, joint 1/2). The fixed-epoch run used exactly the requested epochs. No file opened during the fit. Inner output keys include `y`, and the code adds `y` only when not sealed |
| `grep -c $'\r'` and `file` on slurm/*, wp09/*.py, runbook, requirements | All LF |
| `tail artifacts/wp09-extract.log`; `ls artifacts` | Multimodal stage failed (see finding 11); artifacts/wp09-mantis absent |

I did not run wp09.extract, wp02x.run, any encoder, a contract-ceiling fit, the refit role, or `wp09.score --scope test`.

## Checks that passed

- **Sealing.** `load_outer` keeps tails and labels of `fold["train"]` only and deletes `raw`. Everything fitted (fallback reference, Conditions, fit_scales, positive bias, fit_map groups, life) is built from `fit` only, which never contains a test tool (asserted in the test and in the code at train.py:126). The refit forecast does not use `tails` or labels, and the sealed record has no `y`. The inner roles predict only inner-validation tools. The descriptor cache, multimodal cache and Mantis cache are per-tool and contain no fitted statistics (wp02/data.py:71-155), so the all-tool extraction is label-free.
- **Calibration.** It reads only the four inner{r} files of the same (dataset, fold, architecture, seed).
- **Faithfulness to the template and the protocol.** These all match the template or configs/wp09.json: learning rates, warm-up 5%, AdamW grouping and weight decay, clipping, phase requires_grad flags, `cond.requires_grad_(False)`, Integrated freezing fusion, the monitor criteria per phase, training views, ceilings 50/100/50/30, patience 10, the monitor choice, median rounded half-up, and the cosine schedule spanning the ceiling. Best-state restore uses deepcopy of state_dict and is correct. When there is no monitor, `best_epoch = limit`.
- **Scheduler.** A refit is queued only after 4 successful inner fits. A failure blocks its refit and gives exit 1, and sbatch `set -e` then marks the element failed. LPT packing covers all 90 configurations exactly once. 2 threads × workers = cpus-per-task. Results are written via tmp+replace.
- **Metrics.** NLL is correct (matches scipy; the y-Jacobian is right). Interval score is right for α=0.1. Bootstrap is over tools, with seeds averaged within each tool, 2000 resamples, seed 0. Selection uses the seed-averaged equal-tool inner OOF MAE, with no test label.
- **SLURM syntax.** `shift $(( $# < 3 ? $# : 3 ))`, `--array=0-N%T`, `afterany:<array>`, `--export=NONE` with `SLURM_SUBMIT_DIR`, and the runbook's `bash -c '...\"...\"'` quoting are all correct. The packing script includes everything the training imports at runtime (status/ is not read on this path).

## Findings

**1. major: a resubmission can run the same fits twice at once, and the two runs share temp files.** Files: slurm/submit_wp09.sh:15-17, wp09/jobs.py:88-91 and :101, wp09/train.py:366-368.
- Each array element reads `artifacts/wp09/jobs/plan.json` when it starts, not when it is submitted. Every run of submit_wp09.sh rewrites that file.
- The runbook's recovery step is "rerun submit_wp09.sh with the same arguments" (§6, §9). If it is run while earlier elements are still running or pending under `%THROTTLE`, element i of both arrays runs the same configurations at the same time.
- Both processes write the same `<role>.tmp` and `<role>.pt`. Process B can truncate the tmp file while process A calls `replace`. The result is a corrupt or partial JSON, or a .pt whose weights do not match the JSON's `weights_sha256`.
- If WORKERS or TARGET_HOURS differ on the resubmit, the pending elements of the old array pick up the new partition.
- Fix:
  - Take an exclusive per-fit lock before training (`os.open(lock, O_CREAT|O_EXCL)` holding the job id, with stale-lock handling).
  - Use unique tmp names (pid suffix).
  - Snapshot the plan per array (plan-<SLURM_ARRAY_JOB_ID>.json, or check a plan sha passed to the element).
  - Make submit_wp09.sh refuse while `squeue -u $USER -n p14-wp09` is non-empty.

**2. major: refits can be built on inner results from an older freeze.** Files: wp09/jobs.py:101, wp09/train.py:301-336.
- The scheduler treats any existing result file as done without checking its freeze. `refit_epochs` and `calibration` read inner JSONs without checking `freeze_sha256` either.
- Scenario: inner fits finish, the code is re-frozen, and the old fits folder is not moved aside. The inner files count as done, and the refit (absent so far) trains with stale best epochs and stale OOF calibration. It is then stamped with the new freeze.
- collect_wp09.sh would list the stale inner files but exits 0 (finding 3).
- Fix: check `freeze_sha256 == check_freeze()` in refit_epochs and calibration, and in the jobs resume test (treat a mismatch as a failure, not as done).

**3. minor: the collection job can pass with integrity problems and silently drop the logs.** File: slurm/collect_wp09.sh:20, :22-23.
- Integrity problems are only printed, so the job exits 0.
- `tar` reads `artifacts/wp09/logs` while the collect job's own `%x-%j.out` in that folder is still being written. GNU tar then exits 1 ("file changed as we read it"). The `||` fallback rebuilds the archive without the logs and without pilot.json, and `2>/dev/null` hides why.
- Fix:
  - `raise SystemExit(1)` when `bad` is non-empty.
  - Exclude the running job's log, or use `--warning=no-file-changed` and accept exit 1.
  - Do not discard stderr.

**4. minor: submit_wp09.sh sources env.sh under `set -u`, and relies on the caller's working directory.** File: slurm/submit_wp09.sh:5, :11.
- Unlike wp09.sbatch and cpu.sbatch (which `set -e` only after sourcing) and the RUL-Model scripts (which require env.sh to be sourced beforehand), this script sources env.sh under `set -euo pipefail`. Lmod `module` and conda `source activate` hooks often reference unset variables, so submission can abort on the login node.
- The script never `cd`s to the repository, so running it from another directory creates logs and plans in the wrong place.
- Extra sbatch options only work when all three positional arguments are given. This is documented, but brittle.
- Fix: `set +u; source slurm/env.sh; set -u` (or `set -u` after sourcing), and `cd "$(dirname "$0")/.."`.

**5. minor: the freeze does not hash every config the trainer reads.** File: wp09/freeze.py:14-15.
- The audit-hook trace shows configs/wp02.json, wp04.json, wp05.json, wp06.json and real-force-training.json read at import. None of them is in `CONFIGS`, while baseline.yaml and wp07.json, which the trainer never reads, are.
- A change to wp05.json or wp04.json (both feed modules used in training) would not trip `check_freeze`. The archive packs all of configs/, so they are present on Ruche.
- Fix: hash `configs/*.json`, `configs/*.yaml` and FEATURE_SCHEMA.json wholesale.

**6. minor: the trace memo key differs from the template.** File: wp09/train.py:172, :241.
- The memo key drops `p.interaction`, which the reviewed template includes (wp07_repair/train.py:119-128). F1 cross-attention depends on `b["interaction"]`.
- Under the current event semantics (single-parent reports, images on separate events) interaction is always False, so this is harmless today. It is still an unregistered difference.
- Fix: restore the template's key.

**7. minor: score.py does not check completeness, and its aggregates are inconsistent.** File: wp09/score.py:131-142, :160, :186-195.
- It scores whatever refit files exist, without asserting 90 refits and every tool × 3 seeds.
- With a gap, `equal_tool_mae_s` (seed-averaged per tool, dropping tools missing a seed) and the other summary metrics (pooled over seed × tool) are computed on different sets.
- A validation tool with no positive label gives `np.mean([])`, which is NaN. NaN makes `inner_selection` depend on the order of the rows.
- Warning recall and FPR, which are registered metrics, are computed per tool but never summarized.
- Fix:
  - Assert completeness before scoring the test scope.
  - Compute every summary metric as an equal-tool mean of seed means.
  - Guard against empty tools.
  - Add warning recall and FPR to the summary.

**8. minor: the independent recomputation is narrow and cannot detect missing fits.** File: wp09/recompute.py:29-47.
- It checks only the MAE and raw coverage of A0, A1 and A2.
- It does not check the `selected` arm (the likely headline), calibrated coverage, interval score, NLL, controls or the inner selection.
- It does not check completeness either. Both programs iterate over the same existing files, so they would agree on a partial set.
- Fix: recompute the inner selection and the selected-arm MAE, calibrated coverage and interval score. Assert the expected tool set (all_units) and 3 seeds per tool.

**9. minor: G2 adds an undeclared shrinkage and drops ineligible tools silently.** File: wp09/score.py:102-115.
- The bias is `sum(log(y/m)) / (n+1)`. That is an undeclared shrinkage: the registered text says "one scalar log-bias".
- Tools without support or query are skipped silently. Section 19.2 requires recording that ineligibility per tool.
- Fix: register the estimator (or use `/n`), and emit an `ineligible` list with the reason.

**10. minor: the calibration is approximate under contract 9.8 but not labelled as such.** Files: configs/wp09.json "calibration" and "selection"; wp09/train.py:312.
- The same inner OOF labels select the architecture and calibrate the interval scale and thresholds of the `selected` arm.
- The scale is fitted on the inner models and applied to the refit model.
- Contract 9.8 requires this to be called approximate empirical calibration, with the overlap documented.
- Fix: state it in the config or the report namespace.

**11. minor (status and documentation; blocks the freeze): extraction is unfinished and several documents claim more than exists.**
- RUCHE_RUNBOOK.md says extraction is "Laptop (done)". But artifacts/wp09-extract.log ends with `OSError: The paging file is too small` in the multimodal stage (exit 1). artifacts/wp09-mantis and artifacts/wp09-features.json do not exist. So freeze.py and pack_for_ruche.ps1 cannot run yet.
- Runbook §4 says "the four tests that need raw data are skipped". No test in tests/unit has a skip guard: 57 ran and none were skipped.
- The wp09/paths.py:5 docstring cites tests/unit/test_wp09_paths.py, which does not exist. No test covers the rebinding.
- status/WP08.json cites a "WP09 trainer smoke on real fold-0 inner fits" with no artifact.
- Fix:
  - Finish the extraction.
  - Correct the runbook claims.
  - Add the paths test, for example: after `use_all_tool_caches()`, `ri.MM`, `ri.OUT`, `tmh.canonical`, `mf.CACHE` and `rd.CACHE` point to the wp09 folders, and `events_for` covers all tools.
  - Store the timing smoke output.

**12. minor: element time estimates are optimistic.** File: wp09/jobs.py:56-66, :128-139.
- `estimated_hours = load / workers` assumes perfect packing. It ignores the serial refit after each configuration's inner fits (the last refit of an element runs on one worker) and the contention of 8 concurrent fits.
- The pilot measures one uncontended fit on 4 CPUs.
- Resume makes a timeout recoverable, but it wastes an allocation.
- Fix: add the last configuration's refit to the makespan, and run the pilot with `workers` concurrent fits (or apply a measured contention factor).
