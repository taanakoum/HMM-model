# RCA IT-000 review (BASELINE)

Reviewer: fresh rca-reviewer. I did not do the work. Date: 2026-12-06.
Inputs: reviews/RCA-IT-000-proof.md, RCA_LOG.md (IT-000 notes), `git diff 9e81c37 9f9e2a4`,
.rca/runs/IT-000-full-9f9e2a4-1206-002730/{meta.json,metrics.json,timeline.jsonl}, the run's job logs under
p14-rca/runs/IT-000-full-9f9e2a4-1206-002730/artifacts/wp09/logs/, tests/unit/test_slurm_scripts.py,
tests/unit/test_wp09.py, wp09/paths.py, wp09/train.py, wp09/jobs.py, tools/rca/run_fits.py, tools/rca/stage.py,
slurm/env.sh, slurm/run_all.sh. I did not read any outer-test file (test_metrics.json, score/test.json,
diagnostics.*, refit.json). Unit tests could not be executed by me: the RCA hook blocks test execution on the login
node. Test behaviour below therefore comes from static tracing plus the run's tests-job log.

## Verdict

**REQUEST_CHANGES**

The measurement is sound. Pipeline code and protocol are unchanged, all 115 fits completed, the integrity probes
pass, the infrastructure change does not change any computation, and the release change only restores line endings
and matches the registered hashes. The inner numbers can serve as the full reference.

The iteration still cannot be closed as **accepted** for two reasons:
- The tests job FAILED, and the `tests/` suite (test_wp01..wp06, which includes the WP01/WP02 release checks)
  never ran, even though this iteration changed the bytes of the locked release.
- `guard_tests.py` exits 1 on the iteration range, and the proof does not mention this.

The integrity rule makes both points blocking. The three unit failures are, as claimed, environment artifacts and do
not affect any fit. "Diagnosed but not yet shown green" is still not "tests COMPLETED". IT-001 must deliver a green
tests job on code identical to 9f9e2a4, or the user must explicitly sign off an exception.

## Findings

1. **Scope of the change: PASS.** `git diff 9e81c37 9f9e2a4 --name-only`, minus the release folder, gives only
   .gitattributes, .rca/*, CODEMAP.md, RCA_LOG.md, notes/codemap_notes.md, slurm/cpu.sbatch and
   tests/unit/test_slurm_scripts.py. No file under wp09/, no configs/wp09.json, no scoring
   (wp09/score.py, recompute.py), no outage suite and no evaluation key changed. 89887b6 (monitor.py, user patch)
   comes after the run snapshot 9f9e2a4 (meta.json `commit`).

2. **cpu.sbatch is behaviourally neutral: PASS.** In slurm/cpu.sbatch:11, `--mem-per-cpu=4G` x 4 CPUs is replaced
   by `--mem=16G`, which is the same memory for every default caller. No caller of cpu.sbatch overrides
   `--cpus-per-task` without `--mem` (grep over slurm/*.sh and tools/rca/stage.py). The only override is the extract
   call (run_all.sh:56-57, stage.py:252-254, `--cpus-per-task=2 --mem=32G`), and that call could not be submitted at
   all before the fix (RCA_LOG note 00:19:57).

3. **Release change is line endings only and matches the registered hashes: PASS.** I checked all 23 changed
   release files. In each one, the 9f9e2a4 blob with CRLF converted to LF equals the 9e81c37 blob byte for byte, every
   newline in the new blob is CRLF, and the old blob has no CRLF. All 22 data files hash to `release.json["files"]`,
   both in the work tree and as git blobs at 9f9e2a4. release.json hashes to c410805a...d8a3, which equals
   configs/wp02.json `wp01_manifest_sha256` (also in artifacts/wp01/CURRENT.json and status/WP01.json), again in
   both the work tree and the blob. `.gitattributes` adds only `/artifacts/wp01/releases/** -text`. The extract job
   then COMPLETED (meta `_states`).

4. **guard_tests.py on the iteration range: FAIL (disclosure / authorisation record).**
   `python3 tools/rca/guard_tests.py --base 9e81c37 --head 9f9e2a4` gives rc=1, "INTEGRITY VIOLATIONS: locked
   release changed: [...]". Sub-ranges are clean: 9e81c37..c0d1dfe gives INTEGRITY OK, and 6b91722..9f9e2a4 gives
   rc 0. The cause is the user-authorised restore. Q-001 answered option A, and the Q-002 answer records that the
   user asked the agent to run the commands. RCA_LOG is the only record of that consent that I can check. The proof
   says only "The user asked for this" and claims nothing failed. A guard violation must be stated in the proof, with
   the authorisation cited (question ids and answer timestamps), and recorded in DECISIONS.md. The DECISIONS.md
   entry mentions the restore, but it is uncommitted in the work tree (`git diff HEAD -- DECISIONS.md`).

5. **Tests job: FAIL (blocking for "accepted").** meta.json `_states.tests = FAILED`. The tests log
   (rca-it-000-tests-3000190.out:692-727) shows "Ran 113 tests", then "FAILED (failures=1, errors=2, skipped=4)".
   `tests/` never ran because of the `&&` chain in stage.py:267. My assessment of the three failures:
   - **RucheEncoders x2 (errors): diagnosis confirmed.** wp09/paths.py:38 uses `HF_HUB_CACHE` before
     `HF_HOME/hub`, and slurm/env.sh:24 exports `HF_HUB_CACHE`. The tests (test_wp09.py:233-258) patch only
     `HF_HOME`, so they verify the real cache against fake digests. I hashed the real cache: every non-weight file of
     force, image and text, plus force model.safetensors, matches configs/encoders.json. The two large weights exist
     and I did not hash them (the extract job's hub_snapshot check passed). This is test isolation, not a product
     defect. Side effect: under Ruche, the corrupt-file and missing-file branches of that test are never exercised,
     so the protection is untested where it matters.
   - **ReviewFixes lock (failure): diagnosis confirmed, with a caveat.** Inside any SLURM job, `slurm_task()`
     (train.py:726-730) is non-"-". A second `acquire` from the same task sees `holder[3] == slurm_task()`
     (train.py:751) and reclaims the lock, so the test's "second process" assertion (test_wp09.py:183) fails. In
     production, jobs.run_element queues each (config, role) once per element (jobs.py:162-176), and elements get
     disjoint configs. stage.py full mode uses rca-plan.json via wp09_gpu.sbatch, and run_fits.py:46 uses
     `tasks[element::elements]`. No double run can therefore happen, and the train logs show 29+28+29+29 = 115 `ok`
     lines and 0 `FAILED`. Caveat: the lock is genuinely not exclusive between two processes of the same SLURM task.
     This is a design limitation, not just a test artifact. IT-001 should state it and test both the cross-task
     exclusion and the same-task requeue reclaim, as the RCA_LOG plan says.
   - **Can a BASELINE be accepted with this deferred? Not as "accepted" under the integrity rule.** The failures do
     not touch the measured code path. But "tests job COMPLETED" is a hard integrity criterion, and the `tests/`
     suite holds the WP01/WP02 release tests, which have never run against the restored CRLF release. Extraction
     passing and my hash check are strong evidence, but they do not replace the suite.

6. **Run integrity: PASS.** metrics.json `integrity`: `leakage_violations: []`, `leakage_ok: true`,
   `causality_probe {status: ok, checked: 8, max_abs_diff_s: 0.00087}`. `crosscheck {status: ok, max_rel_diff: 7.3e-16,
   occurrences: 160}`. harvest steps collect, score_inner, recompute, leakage_probe and metrics all exited 0. The
   scope is inner roles only (inner0-3), dataset nonastreda, folds 0-4, seed 0, archs A0/A1/A1r/A2. This is
   consistent with the registered "nonastreda-first" protocol. No fit was written into the run's fits/ tree while
   the tests job ran: no fits/*.json has an mtime between 00:39 and 00:47:30. The test fits went to tmp dirs.

7. **Fit count discrepancy in the record: CONCERN.** metrics.json `fits_failed: 2`, meta `harvest.fits_failed: 2`,
   `fits_ok_lines: 138`, and progress "128/115" all contradict the proof's "0 real fit failures" unless explained.
   The two "failures" are tests-log lines: rca-it-000-tests-3000190.out:6, the deliberate inner2 failure from
   test_failed_fit_propagates_and_blocks_its_refit, and :727, the unittest summary. The train logs show 115 ok and
   0 FAILED, so the proof's claim is correct. The proof should still say why the stored metrics show 2. Harvest
   counting is a protected tool, so a fix needs the user.

8. **Reference comparability: CONCERN.** metrics.json `gpu_names: null`. The train logs place every element on
   ruche-gpu12/gpu18 (gpua100 partition). Later "same GPU model" checks against this reference cannot be automated
   from metrics.json. The GPU model (A100) should be recorded in the ledger reference entry.

9. **tests/unit/test_slurm_scripts.py, line-by-line audit: PASS (genuine strengthening), with minor CONCERNS.**
   - New file only. It does not modify or relax any existing test.
   - **Fails on the old directive (static trace):** with old cpu.sbatch, `directive_kinds("slurm/cpu.sbatch")` is
     `{"mem-per-cpu"}`. In run_all.sh the backslash-newline continuation is joined (line 29), so the line contains
     `sbatch`, `--mem=32G` and `slurm/cpu.sbatch`, and `given={"mem"}` differs from `declared` (assertion fails). The
     stage.py extract call is captured by `sbatch\(\[(.*?)\]\s*[,)]`. Inside it, `rc['extract_time']` closes with
     `]}`, not `],`/`])`, so the match does not stop early. It contains `--mem=32G` and fails the same way.
   - **Passes on the new directive:** `declared={"mem"}` equals `given`. In the run snapshot it was discovered and
     it is not among the 3 failures (113 ran).
   - **Guard against a silent miss:** the test asserts that an extract call is found in both run_all.sh and
     stage.py (lines 47-49). This blocks the main false-pass path, a regex that matches nothing.
   - Remaining false-pass paths, none live today:
     - (a) `MEM` matches only `--mem...=`, not the space form `--mem 32G`.
     - (b) Options passed through a list variable are invisible, for example stage.py:277-278 `*res` with
       `--mem-per-cpu=4G` for tools/rca/rca_fits.sbatch. Harmless now, because rca_fits.sbatch declares no memory.
     - (c) Same for `"$@"` passthrough in run_all.sh and submit_wp09.sh.
     - (d) `test_each_script_declares_one_memory_kind` globs slurm/*.sbatch only, not tools/rca/*.sbatch.
     - (e) Calls whose script path is not literal are skipped silently. The `exists()` skip only covers missing
       files.

     These are worth hardening later. They do not make the test weaker than the state before it, when no test
     existed.

10. **Statistics, modality robustness, mechanism (review items 2, 4, 6): N/A for a BASELINE.** There is no
    performance claim and no hypothesis status change from this iteration (proof, "Decision"). For the record,
    metrics.json carries view_mae for all subsets and both policies per arch, and objective_J. These become the
    guardrail reference.

11. **Confounds: PASS.** One logical behavioural change (the cpu.sbatch memory directive) plus an authorised
    line-ending restore that the run needed to work at all. Seeds, ceilings, scope and configs/wp09.json are
    unchanged. The first run (3536002) failed at extraction and produced no metrics, so nothing was selected
    between runs.

12. **Records: CONCERN.** The DECISIONS.md entry exists but is uncommitted. CODEMAP and notes were updated (c0d1dfe).
    The RCA_LOG IT-000 header still shows "status running; commits -; Files changed: -" and should list the
    commits at close. The outer-test peek is recorded under milestone M-001 as post hoc, and no selection used it.

## Required fixes

1. Get a green tests job (`tests/unit` and `tests/`, both COMPLETED) on a commit whose non-test files are identical
   to 9f9e2a4. The intended route is IT-001, a test-only isolation fix. It should:
   - patch `HF_HUB_CACHE` as well as `HF_HOME` in RucheEncoders;
   - in ReviewFixes, give the second acquirer a different SLURM task, and add an explicit same-task reclaim case;
   - document that the lock does not exclude two processes of the same SLURM task.

   Close IT-000 as accepted only after that, citing the green tests job id. The alternative is an explicit,
   recorded user sign-off of an integrity exception for IT-000. Until then IT-000 may serve as the measurement
   reference, but it must not be marked accepted or published.
2. Amend the proof (as a new section or a new note; the proof file itself is the author's):
   - disclose `guard_tests.py --base 9e81c37 --head 9f9e2a4` rc=1 (locked release changed), and cite the Q-001/Q-002
     user authorisation with answer timestamps;
   - explain metrics.json `fits_failed: 2` (two tests-log lines; the train logs show 115 ok, 0 FAILED).
3. Commit the DECISIONS.md entry, and make sure it records the user-authorised edit of the locked release.
4. Record the GPU model (A100, gpua100) with the full reference, because metrics.json `gpu_names` is null.
5. Optional follow-up, non-blocking: harden test_slurm_scripts.py against the false-pass paths in finding 9 (a)-(e).
   Ask the user to make harvest/monitor fit counting ignore tests-job logs.
