---
description: Run one full RCA iteration (brief, hypothesis, code location, patch, smoke/proxy, monitor, evaluate, review, decide, publish, prune, lessons).
---
Run one iteration of the RCA loop exactly as the rca-loop skill describes. $ARGUMENTS
Start with `python3 tools/rca/ledger.py brief`. State the hypothesis you will test and why it has the best information value per GPU-hour before opening the iteration. Delegate polling to run-monitor, bookkeeping to ledger-scribe, staging to run-stager, code search to code-cartographer; diagnose errors and decide yourself; get the rca-reviewer verdict before accepting. Finish by publishing (if accepted), pruning, updating the code map notes, and writing a lesson skill if a root cause was confirmed.
