---
name: run-monitoring
description: Monitor RCA runs to completion - job states, queue wait, elapsed time vs limit, fit progress and ETA, errors as they appear, completion, GPU-hours - and react correctly to each outcome. Use whenever a run is in flight.
---

# Monitoring runs

Tool: `python3 tools/rca/monitor.py [--run RUN] [--watch] [--minutes 9]` (Bash timeout 600000 ms).
It polls squeue/sacct and the run's logs, writes `.rca/runs/<run>/timeline.jsonl` and `meta.json`, and when the
harvest job ends copies `rca_metrics.json` to `.rca/runs/<run>/metrics.json` (integrity, tests, GPU names added).

What it tracks per run: each job's state (extract, prepare, tests, gpucheck, train array tasks, harvest); queue wait
(train start - submit); elapsed vs time limit (ALERT above 80%); fits done/total/failed from `ok/FAILED` lines and
result files; median and max fit wall time; ETA = remaining fits x median / running lanes; stalls (no file
activity for monitor.stall_minutes while RUNNING); pending-forever dependencies; and errors: python tracebacks,
CUDA/host OOM, time limit, bad GPU node, freeze mismatch, checksum mismatch, invalid numbers, collect integrity
problems, disk quota, failed fits (with the tail of the fit's own log), cancellations, import errors, failed unit tests.

Exit codes: 0 finished, 3 still running, 4 new error/stall, 2 not on Ruche.

## Division of labour
- Delegate polling to the **run-monitor** subagent (Sonnet). It loops on exit 3 and returns on 0 or 4.
- You (Opus) handle every exit 4: read the error context, classify it (infrastructure vs code vs data), record it
  with `ledger.py note`, decide (fix in this iteration, restage, or close as reverted). Same error kind in two runs =
  recurrent: write a lesson skill (skill-forge).
- On exit 0: read `.rca/runs/<run>/metrics.json` (never outer-test files), then evaluate.
- While waiting, do useful zero-GPU work: zero-training diagnostics on saved fits, literature scouting, code map
  notes, backlog grooming. Do not go idle: the stop gate refuses while runs are in flight.
- Report timings in the ledger (they feed calibration): queue minutes, wall minutes, GPU-hours, median fit seconds.
