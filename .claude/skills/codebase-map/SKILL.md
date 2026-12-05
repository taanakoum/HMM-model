---
name: codebase-map
description: Build and maintain the Project 14 code map (CODEMAP.md, notes/codemap_notes.md, optional graphify graph) so every RCA step starts from an accurate picture of which folder, module and function does what. Use at bootstrap, before locating code for a hypothesis, and after every code change.
---

# Code map

- Generate: `python3 tools/rca/codemap.py --write` -> CODEMAP.md (stages/folders table, package dependency graph in
  mermaid, job scripts with what they call and on which partitions, config readers, every module with doc line,
  imports, importers, covering tests, configs, artifacts, env vars, classes and functions with line numbers) and
  `.rca/codemap.json`.
- Query: `codemap.py --who wp05.replay`, `codemap.py --find "best_epoch|refit_epochs"`.
- Annotate: notes/codemap_notes.md, one `## <module.dotted.name>` section per module (role in the pipeline, inputs
  and outputs, invariants, pitfalls, links to lesson skills, which RCA classes it relates to) plus `## _overview`.
  Annotations are merged into CODEMAP.md on the next --write.
- Freshness is enforced: stage.py and `ledger.py close --decision accepted` refuse a stale map
  (`codemap.py --check`). After a change: --write, update the notes of touched modules (code-cartographer),
  commit both with the change.
- Bootstrap: the code-cartographer reads every module once and writes the first full set of notes; you (Opus) review
  the overview and the pipeline-stage notes for correctness against PIPELINE.md.

Optional semantic graph (graphify): the user may install it in a separate venv (never in the p14 env:
`python3 -m venv ~/graphify-venv && ~/graphify-venv/bin/pip install graphifyy`) and build `graphify-out/` for
semantic queries. Its installer edits CLAUDE.md and .claude/settings.json (protected): the user merges that by hand.
The deterministic CODEMAP.md stays the reference for RCA.
