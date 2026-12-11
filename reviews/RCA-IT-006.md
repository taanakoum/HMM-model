# RCA IT-006 review: A1rwWF vs A1rw under protocol v8 (inner OOF)

Reviewer: fresh rca-reviewer (Opus), 2026-12-11. Scope: `283452d6e0..1588da6`, the runs in `rca_analysis/v8_env.sh`
(f92d7df), `docs/v8/V8_A1RWWF_REPORT.md` (including the coordinator's corrected §2), `.rca/ledger.json`, DECISIONS.md.

## Verdict

**NEEDS_MORE.**

The performance claim holds. I recomputed it from the raw fit files and it is not fragile:

- A1rwWF is 127 s better than A1rw, 9/10 tools improved.
- Dropping any single tool leaves a gain between −107 and −151 s.

Two integrity items still fail under the checklist's letter, and both block APPROVE:

- the causality probe reports LEAK on 6/7 paired runs (H-007 is still open);
- the tests job is FAILED in every run.

On top of that:

- The pre-registered mechanism prediction (weaker bias~life correlation) was refuted.
- The learned filter does not beat a post-hoc M3 filter.
- The outer peek is not recorded in the ledger.

## Findings

1. **Claim vs numbers: PASS.**
   - I re-ran `v8_compare.per_tool/stats` with `P14_FOLDS=0..6` (`/tmp/claude-3969/s/631964635386/scratchpad/chk.py`). It gives A1rw 614.9, A1rwW 523.6, A1rwWF 488.3. The per-tool table in §3.1 matches to the second.
   - Per-tool deltas WF−A1rw: T1 −151, T2 −300, T3 −67, T4 −278, T5 +90, T6 −134, T7 −106, T8 −143, T9 −85, T10 −90. Mean −126.7.
   - The §3.2 fold means match `.rca/runs/*/metrics.json`: MAE 621.1 / 515.3 / 481.5; J 1061 / 912 / 880; worst view 1069 / 980 / 940; cov90 0.825 / 0.940 / 0.947.
   - The pairing is real. All three arms come from the same run per fold, so they share commit, folds, seed 0, cuda and A100-SXM4-40GB. Each arm has the same tool-fold counts (28).
   - The refit-capable runs replay the inner A1rwWF MAE exactly (e.g. fold 0 484.9 = 484.9), so they are deterministic.
   - Minor: the ledger note says "23/28 pairs better, 1 tie". I count 24 better, of which 1 is within 0.5 s.

2. **Statistics: PASS, with CONCERN.**
   - What supports it:
     - −127 s is 5× the MDE of 25 s.
     - The bootstrap CI is [−191, −61].
     - The one-sided sign test gives p = 0.011 (9/10 tools).
     - Drop-one-tool range is −107 to −151, so no single tool flips the result.
   - Concern 1: one seed only, and the proxy is uncalibrated (`cal_status null`). Seed noise is therefore unknown, but it is unlikely to be anywhere near 127 s.
   - Concern 2: with folds 0-6 only, tool weights are uneven. T9 and T10 were validation tools in 1 fold each; T1, T4, T6 and T7 in 4 folds each.

3. **Integrity: FAIL. These items block acceptance.**
   - (a) Causality probe status is LEAK on 69ad3ee, cb49292, cd273a7, 1c97069, 24aef00 and 9265f68 (`metrics.json integrity.causality_probe`).
     - All flags are on the A1rw arm (6.6e-5 to 3.0e-3 s). The 10 A1rwWF runs are ok, with a max of 0.0023 s.
     - Any leak in the reference arm could only flatter A1rw, so it cannot inflate this claim.
     - Still, the rule is "probe must pass on every run", and H-007 is open with no discriminating test. The original report §2 said "ok on every run", which was wrong; it is now corrected.
   - (b) The tests job is `FAILED` in every run (meta `tests`). `ledger.py evaluate` returned **INVALID** (ledger IT-006 `evaluation`).
     - The 3 failures predate this iteration: the same `Mantis-8M ... differs from the audited checkpoint bytes` appears in IT-000 to IT-005 meta. They are not caused by IT-006.
     - Note that one of them is a pinned-encoder checksum check, which touches an invariant.
     - Only 2 of the 17 runs actually ran the suite. The other tests jobs were cancelled (ledger 06:02 and 10:29).
   - (c) The claim that the new test "fails before the fix" is not evidenced in any log. Only "passes" is recorded.
   - Items that pass:
     - `guard_tests.py --base 283452d6e0 --head HEAD` reports INTEGRITY OK.
     - `leakage_ok` is true on all 17 runs.
     - IT-006 does not touch scoring, the release, outage suites or evaluation keys. The `outer_folds` change belongs to v8 and has owner approval (DECISIONS 2026-12-09).
     - No tool is dropped (10/10 in every arm).

4. **Outer data and selection: PASS on selection, CONCERN on records.**
   - The inner decision note is timestamped 08:20:25. `docs/v8/A1rwWF/posthoc.json` (which holds the outer numbers) is from 08:20:36 and `metrics.json` from 08:20:39. So the note came first, but only by seconds.
   - The A1rw and A1rwW posthoc files contain no outer keys.
   - M3 was chosen by nested inner LOTO.
   - The owner picked A1rwWF on 2026-12-10 from inner standings (folds 0-6).
   - However, `test_peeks` in `.rca/ledger.json` is still **2** and no milestone was opened. Peek 4 exists only in DECISIONS.md and the report.
   - The read was done on proxy runs. The rule allows outer reads only inside a milestone on a full run. Peek 3 set the same owner-authorised precedent.

5. **Modality robustness: PASS.**
   - A1rwWF is better than A1rw in every feed subset (F 810→696, I 769→701, T 687→647, FI 725→652, FT 612→545, IT 658→609) and in every physical subset (physical T 990→832).
   - Worst view 1069→940, J 1061→880 (fold means over 0-6).
   - Guardrails also hold: NLL, coverage, generalization ratio (1.70→1.47), first passage and near end.

6. **Confounds: CONCERN.**
   - (a) A1rwWF bundles the whole IT-004/IT-005 wear-rate pathway (increments, online level/rate, wear stages, text fix, photo age weighting) with the learned filter. That code (ab1bbb2, 8daf846) sits in iterations closed as `superseded` that were never reviewed. Accepting IT-006 implicitly accepts that code.
   - (b) The "padding fix" (`wp09/life_filter.py`) also changes behaviour on valid events:
     - gain features use a detached mean and variance, so no gradient flows through cv;
     - the variance clamp moved from 0 to 1.
     - This is acceptable because A1rwWF never trained before the fix, but it is more than padding.
   - (c) Reference runs for folds 7-9 were cancelled *after* the folds 0-6 standings were seen (ledger 17:25). That is a mild optional-stopping risk. To reverse the result, A1rw would need to beat A1rwWF by about 300 s per fold on folds 7-9, which is implausible: A1rwWF skill vs elapsed there is 0.14-0.30.
   - (d) The automated evaluation used the v7 reference IT-000, so it is not like-for-like and cannot replace the paired analysis.

7. **Post-hoc M3: CONCERN. The claim must be narrowed.**
   - Verified in the `docs/v8/*/posthoc.json` inner LOTO values: A1rw+M3 505.1, A1rwW+M3 455.8, A1rwWF M0 488.3 (folds 0-6).
   - Against filtered references, A1rwWF beats A1rw+M3 by only 17 s, below the 20 s rule. A1rwW+M3 beats A1rwWF by 32 s.
   - A1rwWF−A1rwW raw is −35 s (9/10). Its only demonstrated value is matching what a constant-gain post-hoc filter already delivers.
   - What is established: the wear-rate pathway beats A1rw. What is not: the learned life filter beating the post-hoc filter.

8. **Mechanism: CONCERN.**
   - The prediction stated a *lower* bias~life correlation. It became stronger instead: A1rw −0.83, A1rwWF −0.93 (§3.1).
   - Supporting signals do move the right way: HMM stage_time_corr 0.60→0.90 and generalization ratio 1.70→1.47.
   - H-006 must therefore not be marked `confirmed_root_cause`. The gain is real, but the stated mechanism is refuted.

9. **T5 regression: CONCERN, acceptable.**
   - Inner T5 is 688→778 (+90 s), worse in 3/3 folds. A1rwW is worse still (812).
   - This is consistent with the pathway pulling long-lived tools toward fleet life. It does not overturn 9/10 improved, but it should be tracked.

10. **Records: CONCERN.**
    - Present and correct: the DECISIONS.md entries for v8 and peek 4; CODEMAP is current (`codemap.py --check`); `notes/codemap_notes.md` records the padding pitfall.
    - Missing: a DECISIONS.md entry adopting the wear-rate and life-filter behaviour.
    - The IT-006 ledger has `commits: []` and `files_changed: []`, although 69ad3ee changed `wp09/life_filter.py` and the test.
    - The ledger's inner decision note quotes "probe max 0.0023 s" without naming the 6 LEAK runs. They are disclosed only in the later evaluate note at 08:23:44.

## Required fixes

1. Resolve H-007 with the pending float64 discriminating probe on at least one flagged A1rw fit, or record an explicit owner waiver for the A1rw-arm flags.
2. Get a COMPLETED tests job on the IT-006 code, or record an owner waiver naming the 3 environment failures. The Mantis-8M checksum mismatch needs a root cause because it bears on the pinned-encoder invariant. Provide a log showing `test_padded_batch_has_finite_gradients` failing at 8daf846 and passing at 69ad3ee.
3. Record outer peek 4 in the ledger (`test_peeks`/milestone) so the counter matches DECISIONS.md.
4. Narrow the accepted claim:
   - What is accepted: "wear-rate pathway (A1rwW/A1rwWF) beats A1rw on inner v8 folds 0-6".
   - The learned filter is not shown to beat post-hoc M3.
   - H-006 stays open/supported, not confirmed, because the bias~life prediction was refuted.
5. Register the commits and files in the IT-006 ledger entry and add a DECISIONS.md entry for the behavioural adoption of A1rwW/A1rwWF. That entry should state that the IT-004/IT-005 code enters through this acceptance.
6. Before the next acceptance, either complete A1rw on folds 7-9 or state the 7-fold limitation in the acceptance record. Run a second seed on at least 2 folds to bound seed noise.

VERDICT: NEEDS_MORE
