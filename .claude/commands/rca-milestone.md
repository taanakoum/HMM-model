---
description: Run a milestone - full run of the current best committed state, then a counted outer-test read and proxy-to-full fidelity check.
---
Milestone procedure (rul-metrics, proxy-calibration skills). Justify it first: accepted changes since the last full run (rca.config.json budget.full_run_after_n_accepted) or a decision that needs the full protocol. $ARGUMENTS
1. Open an iteration of class BASELINE titled "Milestone after IT-..." on the current HEAD (no code change).
2. `stage.py --mode full --justify "..."`; monitor to completion.
3. Inner first: compare its inner metrics with the previous full reference (same scope) and compute the cumulative proxy delta since that reference; `ledger.py fidelity ...`.
4. `ledger.py milestone open --run <run> --reason ...`; read test_metrics.json; record outer-test results (post-hoc, exposed) in the ledger and append the exposure to DECISIONS.md; `milestone close`.
5. `set-reference --scope full`, close the iteration, `publish.py --record`.
