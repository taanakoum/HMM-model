# RCA loop kit for taanakoum/HMM-model (Project 14) on Ruche

This kit turns Claude Code into an evidence-driven root-cause loop for the WP09 model. The loop:

1. Runs the current registered model on Ruche (the baseline).
2. Calibrates a cheap proxy run.
3. Triages failures into root-cause classes, locates the code, and patches one hypothesis at a time.
4. Re-runs at calibrated scale and decides on inner out-of-fold metrics with a fixed statistical rule.
5. Logs everything in `RCA_LOG.md`, publishes validated changes to GitHub, prunes dead data, and writes lesson skills.

The hooks enforce the rules: no easier tests, no leakage, no outer-test peeking, no login-node compute, no history
rewriting, and no AI attribution in commits.

## What is in it
| Path | Role |
|---|---|
| `PROMPT.md` | the kickoff prompt to paste into Claude Code |
| `CLAUDE.md` | binding rules, loaded every session |
| `rca.config.json` | runs root, partitions, budgets, decision thresholds, guarded/protected paths, invariants, git publish branch |
| `rca_search_space.json` | the AutoML search space you approve |
| `tools/rca/` | ledger, stage, monitor, metrics, compare, calibrate, search, guard_tests, leakage_probe, codemap, publish, prune, run_fits, rca_fits.sbatch, harvest_job.sh |
| `.claude/settings.json` | Opus as the main model, attribution off, permissions, hooks |
| `.claude/hooks/` | `pre_tool` (guards), `post_tool` (edit tracking, instant test-weakening warning), `session_start` (state injection), `stop_gate` (no idling with open obligations) |
| `.claude/agents/` | Sonnet: run-monitor, ledger-scribe, run-stager, code-cartographer, paper-scout. Opus: rca-reviewer |
| `.claude/skills/` | rca-loop, hmm-rca-triage, ruche-runs, run-monitoring, proxy-calibration, rul-metrics, integrity-guard, modality-robustness, automl-search, publish-and-prune, codebase-map, skill-forge, literature-scout, ask-the-user |
| `.claude/commands/` | /rca-bootstrap, /rca-iterate, /rca-status, /rca-pause, /rca-milestone, /rca-lesson |
| `notes/codemap_notes.md` | curated code-map notes (pipeline overview, key modules), merged into CODEMAP.md |
| `tools/install_external_skills.sh` | optional: imports obra/superpowers debugging/verification skills (reviewed by the agent before use) |

## Install (once)
Claude Code should run **on a Ruche login node**, inside tmux, in a full git clone of your repository. The kit calls
`sbatch`/`squeue`/`sacct` directly, and Ruche nodes are Linux. Your laptop is Windows, and Windows OpenSSH has no
connection multiplexing, so running remotely from the laptop is not supported.

```bash
ssh <login>@ruche.mesocentre.universite-paris-saclay.fr
tmux new -s rca
mkdir -p $WORKDIR/p14-rca && cd $WORKDIR/p14-rca
git clone git@github.com:taanakoum/HMM-model.git repo     # full clone (not shallow); SSH key with push rights
cd repo
# unpack this kit here (scp the zip first), then:
bash install_rca_kit.sh .                                   # copies nothing if already here; appends .gitignore, chmod
git config user.name "Your Name"; git config user.email "you@example.com"
curl -fsSL https://claude.ai/install.sh | bash              # Claude Code (native installer), if not installed yet
```

Prerequisites from RUCHE_RUNBOOK.md Part A must already hold on Ruche:
- the `~/.conda` link into `$WORKDIR`;
- the `p14` env (cloned from `rulfuse`, torch 2.14.1+cu126);
- raw Nonastreda data under `$P14_DATA`;
- encoders fetched with `python -B -m wp09.prefetch` on the login node.

The kit never installs packages (the hooks block it).

Then commit the kit on a branch of your choice, start Claude Code with `claude --model opus` and paste `PROMPT.md`.

## Publishing
`publish.py` pushes one clean commit per accepted iteration to `origin/rca-loop`. That branch is created from `main`
the first time; set `git.publish_branch` to `main` if you want the loop to write `main` directly.

Commits are authored by your git identity:
- `.claude/settings.json` turns Claude attribution off;
- the hooks refuse commits carrying AI trailers;
- `publish.py` checks the message again before pushing.

Rejected attempts and their reverts never leave Ruche.

## Things only you decide
- **Budgets:** `rca.config.json` `budget` (GPU-hours per proxy and per day, full runs).
- **Search space:** `rca_search_space.json`.
- **Invariants:** `rca.config.json` `project.invariants`.
- **Protected files:** scoring, release, hooks, tools, core skills. Edit them yourself outside Claude Code if needed.
- **Open questions:** the agent records them with `ledger.py ask add`, asks you interactively when you are present,
  and pauses blocked lines of work when you are not.

## Optional extras
- `bash tools/install_external_skills.sh` imports obra/superpowers `systematic-debugging` and
  `verification-before-completion` as `ext-*` skills; then ask the agent to review them (skill-forge).
  `--list-kdense` lists K-Dense scientific skills.
- graphify (semantic code graph): install it in a separate venv, never in p14
  (`python3 -m venv ~/graphify-venv && ~/graphify-venv/bin/pip install graphifyy`). Its installer edits
  `CLAUDE.md`/settings, which are protected here, so merge by hand. `CODEMAP.md` stays the reference map.

## Honest limits
- The hooks are guardrails, not a sandbox: a determined agent could still find a way around a regex. The reviewer
  subagent, the integrity checks inside the tools and the ledger audit trail are the second line.
- Tested here on synthetic fit files with the real repository layout and fake SLURM commands. Two things could not
  be executed in this environment because torch and Ruche are absent: `leakage_probe.py` (it reuses
  `wp09.reforecast.rebuild/forecast`) and the `--crosscheck` against `wp09.score`. The first harvest on Ruche will
  show whether both pass; the monitor reports a failing step.
- Ten tools is very little data. Many adaptive iterations on the same tools inflate inner out-of-fold results too.
  The ledger counts iterations and test peeks so the final report can state the exposure honestly.
