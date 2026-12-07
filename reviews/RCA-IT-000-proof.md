# RCA IT-000 (BASELINE): proof and reasoning

## Claim
The registered v6 protocol was measured exactly as registered. Run `IT-000-full-9f9e2a4-1206-002730` is the
confirmatory baseline and the full reference. Only infrastructure was changed, and no computation changed.

## Commits in the iteration (since 9e81c37)
- 99c5ae9: RCA bootstrap files only (ledger, CODEMAP).
- 3536002: `slurm/cpu.sbatch` changes `--mem-per-cpu=4G` to `--mem=16G`, so every default caller keeps 4 CPUs x 4G
  and the extract call keeps `--cpus-per-task=2 --mem=32G` as an override. This adds the regression test
  `tests/unit/test_slurm_scripts.py`. The test fails on the old directive, because both the run_all.sh and stage.py
  extract calls mix memory kinds, and passes after the change. It ran and passed in the run's tests job.
- c0d1dfe: notes/codemap_notes.md (documentation).
- 6b91722: WP01 release JSON restored to the sealed CRLF bytes, plus `.gitattributes` `-text`. The user asked for
  this (Q-001/Q-002). All 23 files match their registered sha256 in the work tree and in a `git archive` export.
  Extraction then passed the release check.
- 9f9e2a4: ledger only.
- 89887b6 (after staging): user patch of `tools/rca/monitor.py` (Q-003/Q-004). It is not part of the run snapshot.

`configs/wp09.json`, every model file, the scoring code and the outage suites are untouched.
`git diff 9e81c37 9f9e2a4 --stat` shows that only the files above changed.

## Evidence
- 115/115 fits: 80 inner, 20 refit and 15 curve fits; 0 real fit failures (training logs, elements 0-3).
- Integrity: leakage_ok, causality probe ok (8 checks, max abs diff 0.0009 s), crosscheck ok (max rel diff 7e-16
  over 160 occurrences), recompute agrees (0.0).
- The tests job FAILED with 3 failures in tests/unit:
  - RucheEncoders x2: the tests patch HF_HOME only, but `paths.hub_snapshot` prefers HF_HUB_CACHE, which env.sh
    exports. The tests therefore read the real cache against fake digests. The real Mantis config.json matches
    its audited sha256.
  - ReviewFixes lock test: a same-SLURM-task reclaim at wp09/train.py:751. This cannot cause a double run in
    production (jobs.py:162-176, run_fits.py:46).
  - These are test-environment artifacts and do not affect any fit. The fix is IT-001. The tests/ suite did not
    run (&& chain).
- Inner and outer metrics are in RCA_LOG.md (IT-000 notes). Outer test was read in milestone M-001 (peek 1),
  post hoc, and nothing was selected on it.

## Decision
Accepted as BASELINE (measurement). There is no performance claim and no hypothesis status change from this
iteration alone.

## Addendum (after review reviews/RCA-IT-000-review.md, NEEDS_MORE)

1. **guard_tests.** `python3 tools/rca/guard_tests.py --base 9e81c37 --head 9f9e2a4` returns rc=1:
   "INTEGRITY VIOLATIONS: locked release changed", listing the 23 release JSON files. This is the authorised
   line-ending restore. The user chose option A in Q-001 (asked 00:24:28, answered 00:25:11, 2026-12-06) and asked
   the agent to run it in Q-002 (answered 00:27:22). The bytes now equal the sealed release: every file matches its
   registered sha256, and release.json matches configs/wp02.json `wp01_manifest_sha256` = c410805a...
2. **`fits_failed: 2` in metrics.json.** Both counted lines come from the tests-job log, not from training:
   - `FAILED nonastreda/fold1/A2/seed2/inner2`, printed by the injected failure in
     tests/unit/test_wp09.py:83-95;
   - the unittest summary `FAILED (failures=1, errors=2, skipped=4)`.

   The training logs (elements 0-3) contain 115 `ok` lines and 0 `FAILED` lines.
3. **GPU model.** All fits ran on partition gpua100 (NVIDIA A100), 8 fits per GPU, deterministic CUDA. metrics.json
   `gpu_names` is null, so this is recorded here and in the ledger. Proxies must run on the same GPU model.
4. **Tests.** Acceptance waits for a green tests job (tests/unit and tests/) on a commit whose non-test files equal
   9f9e2a4. See the user decision recorded in the ledger (Q-005).
