---
name: rca-loop
description: The iteration protocol of the Project 14 RCA loop - read the ledger, form a falsifiable hypothesis, make one change, run, measure, review, decide, record, publish, prune. Use at the start of every iteration and whenever deciding what to do next.
---

# RCA loop protocol

One iteration = one hypothesis, one logical change, one decision. Everything goes through `tools/rca/ledger.py`.

## The cycle

1. **Brief.** `python3 tools/rca/ledger.py brief` (the hooks refuse `open` until the latest ledger was read). Read the
   root-cause board, backlog, open questions, scoreboard and the last iterations. Check `monitor.py --summary`.
2. **Choose** the next step with the highest information value per GPU-hour, by this order:
   1. a fault (failed fits, invalid numbers, integrity problem): fix first (class PIPELINE_BUG / INFRASTRUCTURE);
   2. a *discriminating* experiment that splits two or more open hypotheses (prefer diagnostics on saved fits with
      `wp09.reforecast` / metrics over new training);
   3. the best backlog item (priority = p_success x gain / cost).
3. **Locate** the code with the code-cartographer subagent (CODEMAP.md first). No patch without knowing every place
   the quantity is computed, consumed and tested.
4. **Open.** `ledger.py open --title --class <TAXONOMY> --hypothesis --evidence --prediction --plan [--hypo H-x]
   [--suggestion S-y]`. The prediction states what you expect if the hypothesis is true AND if it is false.
5. **Patch** (only now are pipeline edits allowed): smallest change that tests the hypothesis. Add or strengthen
   tests for it; never weaken one. Update notes/codemap_notes.md and `codemap.py --write`. Commit with message
   `IT-xxx: <what>` (no AI attribution). If the protocol changes, append a dated `RCA IT-xxx` entry to DECISIONS.md
   and bump `configs/wp09.json` `version`.
6. **Run.** smoke first if the change could crash (`stage.py --mode smoke`), then `stage.py --mode proxy`.
   Delegate polling to the run-monitor subagent. On a new error (exit 4): stop, diagnose yourself (you are Opus),
   record it with `ledger.py note`, then fix in the same iteration or close as reverted.
7. **Measure.** `ledger.py evaluate --cand <run>` (reference defaults to the current proxy reference). Read
   `.rca/runs/<run>/metrics.json` health: convergence, gradients, generalization ratio, HMM stage progression,
   fusion shares/gates, view_mae, warnings. Check the mechanism, not only the MAE.
8. **Review.** Ask the rca-reviewer subagent; record `ledger.py review --verdict ... --file reviews/RCA-IT-xxx-review.md`.
9. **Decide.** `ledger.py close --decision accepted|rejected|inconclusive|reverted --reasoning @file --proof @file`.
   Rejected/inconclusive changes are undone with `git revert --no-edit <sha>` (never reset). Update hypotheses
   (`hypo set --status supported|refuted|confirmed_root_cause --evidence ...`) and the backlog with reasoning.
10. **Publish** accepted changes (`publish.py`), **prune** what no longer matters (`prune.py --apply`), write a
    **lesson skill** for every confirmed root cause or recurrent issue (skill-forge).

## Proof standard for `confirmed_root_cause`

All four: (1) the fix improves the primary metric beyond the calibrated MDE on the proxy with no guardrail broken;
(2) a targeted diagnostic shows the predicted mechanism changed (for example HMM `stage_time_corr` up, ceiling hits
down, generalization ratio down, gate weight shifts); (3) the mechanism explains the original symptom; (4) where
affordable, reverting the fix brings the symptom back (or a dose-response: a half-strength fix gives a partial
effect). Without (2) a hypothesis is at most `supported`.

## Five whys, fishbone

Keep asking why a supported cause happens until the answer is a design or code decision you can change. Group
candidate causes by stage (data/release, descriptors+encoders, adapters, fusion, observation map, HMM, heads,
training phases, split/early stopping/refit, calibration, evaluation, infrastructure) and by modality. Record each
branch as a hypothesis so nothing is checked twice or forgotten.

## Rules that never bend

Inner out-of-fold metrics decide; outer test is read only at milestones. Never edit scoring, release, outage suites
or evaluation keys. Never weaken tests. Never pool datasets. Keep the invariants in rca.config.json; changing one
needs the user (ask-the-user skill).
