---
description: Show the loop status - ledger brief, active runs with progress/ETA/errors, budget, open questions.
---
Run `python3 tools/rca/ledger.py status`, `python3 tools/rca/monitor.py` (one poll; skip if not on Ruche), and summarise for the user in a short table: loop status, open iteration, active runs (progress, ETA, errors), last 3 decisions with their MAE deltas, best proxy vs baseline (inner MAE, skill vs elapsed, worst view), GPU-hours used in 24 h, open questions. Do not start new work.
