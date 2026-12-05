---
description: One-time setup of the RCA loop on Ruche - environment checks, code map, ledger, external skill review, baseline full run of the current model.
---
Bootstrap the Project 14 RCA loop. Follow CLAUDE.md. Use the ruche-runs, codebase-map, skill-forge and rca-loop skills.

1. Environment (read-only checks, report each): on a Ruche login node? `echo $WORKDIR`; `git status`; `git config user.name/user.email`; `ls -ld ~/.conda`; `source slurm/env.sh && python -c "import torch; print(torch.__version__)"` (prints 2.14.1+cu126; quick import only); encoder snapshots present (as slurm/run_all.sh checks); `$P14_DATA/raw/nonastreda` exists; GitHub push access (`git ls-remote origin`). Anything missing: tell the user exactly what to do (RUCHE_RUNBOOK.md Part A) and stop.
2. `python3 tools/rca/ledger.py init` (if no ledger).
3. Code map: `python3 tools/rca/codemap.py --write`; ask the code-cartographer subagent to write the first full notes/codemap_notes.md (every module of wp01..wp09, wp07_repair, slurm, tests: role, inputs/outputs, invariants, pitfalls) and `## _overview`; review it against PIPELINE.md; `codemap.py --write` again.
4. If external skills were imported (tools/install_external_skills.sh), review them into notes/external_skills_review.md (skill-forge).
5. Commit everything (`IT-000: bootstrap RCA loop`), then `ledger.py brief`.
6. Open IT-000: `ledger.py open --class BASELINE --title "Baseline: registered v6 protocol, unchanged" --hypothesis "The current model's behaviour is unknown; measure it exactly as registered" --evidence "No WP09 fit exists (RESULTS.md, status/WP09.json)" --prediction "Full run completes 115 fits; inner and outer metrics recorded; this is the confirmatory result" --plan "stage.py --mode full; monitor; milestone open; record; set references"`.
7. `python3 tools/rca/stage.py --mode full --justify "baseline: registered confirmatory run"` (it extracts features once; the run becomes the cache source). Monitor with the run-monitor subagent until it finishes; diagnose any error.
8. Read `.rca/runs/<run>/metrics.json` (inner). Then `ledger.py milestone open --run <run> --reason "confirmatory baseline"`, read test_metrics.json and the run's diagnostics.md, write the baseline summary (inner and outer: MAE vs elapsed and constant, first-passage, coverage, generalization ratio, worst views, per-tool) with `ledger.py note`, `milestone close`, `ledger.py set-reference --scope full --run <run>`, close IT-000 (decision accepted, class BASELINE), `publish.py --record`.
9. Triage (hmm-rca-triage): fill the root-cause board with every supported hypothesis and the backlog with first experiments, each with reasoning.
10. Calibrate the proxy (proxy-calibration skill), then continue with /rca-iterate.
