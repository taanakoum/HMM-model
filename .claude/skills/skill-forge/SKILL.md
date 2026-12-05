---
name: skill-forge
description: Turn every confirmed root cause, significant fix or recurrent issue in Project 14 into a project skill (lesson) so the agent never repeats it; also review imported external skills against the loop's rules. Use after a hypothesis reaches confirmed_root_cause, when the same error kind appears in two runs, or after a hard-won procedure.
---

# Writing a lesson skill

When: a hypothesis is `confirmed_root_cause` (the stop gate insists), the same monitor error kind occurs in two runs,
a fix took more than one iteration, or the user corrected the agent's approach.

1. Create `.claude/skills/lesson-<short-slug>/SKILL.md` from `template.md` in this folder.
2. `description`: when it must trigger, in concrete words the future agent will see (error strings, metric patterns,
   module names). One sentence, specific.
3. Body: symptom (exact messages/metrics), root cause (mechanism, with evidence ids: IT-xxx, H-xxx, run ids),
   the fix (files/functions, commit), how to detect it early (which metric/test/monitor line), the regression test
   that now guards it, and what NOT to do (approaches that failed, with ids).
4. Verify: re-read it cold; could it have prevented the original problem? Does it contradict CLAUDE.md or another
   skill? Keep it under about 60 lines.
5. Link: `ledger.py hypo set --id H-xxx --lesson-skill .claude/skills/lesson-<slug>/SKILL.md`; mention it in
   notes/codemap_notes.md under the affected modules; commit (it is published with the next accepted change).

# Reviewing external skills (bootstrap)

For each imported skill (tools/install_external_skills.sh), read its SKILL.md and write
`notes/external_skills_review.md`: what it adds, every instruction that conflicts with this loop (for example
committing/pushing on its own, skipping verification, editing tests freely, installing packages), and the rule that
wins (CLAUDE.md and project skills always win). Delete an imported skill whose core conflicts (ask the user first).
