# RCA IT-001 (PIPELINE_BUG, test-only): proof

## Change
- Commit 0ee0ea0 changes `tests/unit/test_wp09.py` only.
  - RucheEncoders: new `_env(home)` sets HF_HOME and HF_HUB_CACHE to the fake cache. Two new assertions: the
    snapshot resolves inside the fake cache, and every prefetch download targets `cache_dir == home/hub`.
  - The per-fit lock test runs its original assertions under explicit task ids: laptop "-"/"-", another array
    task, another job. New test: a requeued task reclaims its own lock. The docstring explains the lock is not
    exclusive within a single SLURM task.
- Commit 9a470fe corrects `.rca/cache_source.json` (data record) to the run whose extraction completed.
- `guard_tests.py --base 8d048dd --head 0ee0ea0`: INTEGRITY OK.
- No assertion was removed, and the test count goes from 113 to 114 in tests/unit.

## Evidence
- Smoke run IT-001-smoke-9a470fe-1206-102436, tests job **3000925 COMPLETED**:
  - tests/unit: 114 tests OK (skipped=4: the CUDA-only e2e tests, test_wp09_e2e.py:305, which IT-000 also
    skipped);
  - tests/: 41 tests OK, the first Ruche run of the suite, including the WP01/WP02 release tests on the restored
    release.
- Integrity: leakage ok; causality probe ok (4 checks, max diff 0.0024 s).
- The fits are **bit-identical** to the baseline's same fits. For fold0/A1 inner0 and inner1 the weights_sha256 are
  equal, the freeze_sha256 are equal, and the max |mean forecast diff| is 0.0 s. The smoke ran 2 fits per GPU and
  the baseline 8, so the harness is deterministic across GPU sharing.
- Non-test files of 9a470fe vs 9f9e2a4: only `tools/rca/monitor.py` (user patch, not part of the computation) and
  records.

## IT-000 condition (Q-005)
It is satisfied: green tests job 3000925 on a commit whose non-test pipeline files equal 9f9e2a4.

## Close label
`ledger.py evaluate` is INVALID: the smoke scope is not comparable to the full reference, and no proxy reference
exists yet. A behavioural class therefore cannot close as accepted. The fix is kept (`inconclusive --keep`): it is
needed by every later tests job.
