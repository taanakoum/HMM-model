# VLT-HMM program package for Claude Code

Your VLT-HMM master prompt, restructured for Claude Code. Nothing is dropped: the full text sits verbatim in
`docs/vlt-hmm/spec/` (16 files, split by topic). A check confirmed all 2,504 content lines appear in their
original order.

| Path | Purpose |
|---|---|
| `PROMPT.md` | short kickoff prompt to paste; it points Claude at the spec files |
| `docs/vlt-hmm/INDEX.md` | which spec file covers which sections and when to read it, plus clarifications of ambiguous spec text |
| `docs/vlt-hmm/spec/00–15` | the complete master specification, verbatim |
| `docs/vlt-hmm/spec/16-addendum-synthetic-maintenance-logs.md` | §46: synthetic maintenance logs replace the force-derived report text (leakage rules, generation, replay, controls, tests) |
| `docs/vlt-hmm/spec/17-addendum-harmonization.md` | §47: resolves every spec-vs-repo conflict by building VLT-HMM on WP09's machinery, plus improvements |
| `reference/maintenance_logs.py`, `test_maintenance_logs.py` | tested reference generator for §46 (stdlib; 8 tests) |
| `docs/vlt-hmm/REPO_RECONCILIATION.md` | spec assumptions checked against the repository (commit f399397), and the decisions needed from you |
| `docs/vlt-hmm/MILESTONES.md` | milestone checklist: spec files to read, deliverables, tests, experiments and research questions per milestone; status vocabulary |
| `.claude/skills/vlt-hmm/SKILL.md` | working rules Claude loads for any VLT-HMM task |
| `.claude/commands/vlt-audit.md`, `vlt-milestone.md` | slash commands `/vlt-audit` and `/vlt-milestone [M#]` |

## Install (in the Ruche clone that already has the RCA loop kit)
1. Unzip at the repository root and commit (`git add docs/vlt-hmm .claude/skills/vlt-hmm .claude/commands/vlt-*`).
2. Edit the protected settings yourself, outside Claude Code (the hooks block the agent from changing them):
   - `rca.config.json` → `paths.guarded_globs`: add `"wp10/**"` (or whatever package name you choose for VLT-HMM)
     so that edits there are allowed only inside iterations;
   - `paths.extraction_sensitive_globs`: add the new extraction modules once they exist;
   - `project.invariants`: if you approve them, allow a trainable temporal encoder (PatchTST) alongside Mantis, and
     selective fine-tuning/LoRA as Milestone 8 ablations only;
   - `paths.protected_globs`: add `".claude/skills/vlt-hmm/**"` so the agent cannot weaken these rules.
3. Optionally add a line to `CLAUDE.md`: "Active program: VLT-HMM (docs/vlt-hmm/INDEX.md, skill vlt-hmm)".
4. Run `claude --model opus` and paste `PROMPT.md`.

## Your remaining actions (everything else is resolved in §47)
1. In `rca.config.json`, replace the frozen-encoder invariant with the §47.9 text and add the synthetic-log line.
2. Add `"wp10/**"` to `paths.guarded_globs`, and later the wp10 extraction modules to `extraction_sensitive_globs`.
3. Allow a `wp10` mode in `tools/rca/stage.py` (protected), either by adding it yourself or by temporarily allowing
   the agent to.
4. Confirm a GPU budget for nested multi-stage training.
