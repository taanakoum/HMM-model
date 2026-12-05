---
name: ruche-runs
description: How the RCA loop runs the Project 14 model on the Ruche cluster (Paris-Saclay mesocentre) - stage.py modes, run snapshots, cache reuse, SLURM chain, partitions and limits, cluster rules and troubleshooting. Use before staging any run and when a job fails.
---

# Running on Ruche

Claude Code runs on a Ruche login node (tmux) in the clone `$WORKDIR/p14-rca/repo`. The login node is for editing,
git, submitting and reading small JSON; every computation runs in a job (the hooks block training, freeze, tests,
scoring and srun/salloc on the login node). Base playbook: RUCHE_RUNBOOK.md (environment `p14`, data, encoders).

## One-time (with the user)
`$WORKDIR/p14-rca/repo` cloned from GitHub; `source slurm/env.sh` works (module anaconda3/2023.09-0/none-none, env p14
cloned from rulfuse, torch 2.14.1+cu126); encoders prefetched (`python -B -m wp09.prefetch`, the only internet step);
raw data at `$P14_DATA`; git identity and a GitHub SSH key or token for publish.py.

## Staging
`python3 tools/rca/stage.py --mode <smoke|proxy|full|replay|calib-seeds> [--archs A1,A1r] [--folds 0,2,4]
[--seeds 0] [--overlay JSON] [--no-tests] [--justify TEXT] [--dry-run]`
- Snapshot: `git archive <HEAD>` into `$WORKDIR/p14-rca/runs/<run_id>`; runs never share fit folders. Snapshots are
  immutable (hooks) and deleted only by prune.py.
- Caches (artifacts/wp09-descriptors, -multimodal, -mantis, wp09-features.json) are symlinked from the cache-source
  run (the baseline's extraction) unless extraction-sensitive files changed, in which case the run re-extracts
  (cpu_med, 2 h).
- Chain: [extract] -> prepare (freeze; full: + jobs plan) -> tests (unit + code tests, parallel) and train (GPU array)
  -> harvest (diagnose, score inner, leakage probe, rca metrics; full: collect integrity + score test + recompute).
- Proxy overlay: only `seeds` and `run_datasets` in the snapshot's configs/wp09.json (recorded in meta). Full runs
  use the protocol exactly as committed.
- One device per comparison: proxies run on `gpua100` with 8 fits per A100 (as the runbook); never compare CPU and
  GPU fits, or different GPU models.

## Partitions (Ruche docs)
gpu_test V100 max 1 h, 1 running job; gpu V100 24 h, max 8 GPUs/user; gpua100 A100 24 h, max 4 GPUs/user;
cpu_short 1 h, 1 running job/user; cpu_med 4 h; cpu_long 168 h. Login nodes ruche01/02 are not for computation.

## Budget
stage.py refuses beyond `budget.gpu_hours_per_proxy` / `gpu_hours_per_day` (rca.config.json) and full runs without
`--justify`. Ask the user to change budgets; never work around them.

## Troubleshooting (see RUCHE_RUNBOOK.md §12 for the original table)
| monitor error kind | first action |
|---|---|
| bad GPU node | restage with the same scope; tell the user the node name (an exclude option needs a tools change by the user) |
| time limit reached | finished fits are kept; check median fit time; calibrate the proxy time limit again |
| freeze mismatch | something wrote into a snapshot or cache: investigate, never edit snapshots |
| cache/encoder checksum | stop; cache source corrupted or extraction code changed: ask the user |
| CUDA out of memory | fewer workers per GPU (rca.config.json ruche.workers_per_gpu is agent-editable inside an iteration) |
| import error / python traceback | read the fit log tail in the error context; it is a code problem of the committed change |
| unit tests failed | the change broke something or a test caught a real regression: never weaken the test |
| QOSMaxGRESPerUser pending | GPUs busy (maybe the user's other jobs): wait |
