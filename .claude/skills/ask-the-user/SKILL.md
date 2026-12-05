---
name: ask-the-user
description: When and how the Project 14 agent asks the user to decide direction or resolve vague/undecided matters, and how it keeps working meanwhile. Use whenever a decision is the user's, the evidence is ambiguous with expensive consequences, or an invariant would have to change.
---

# Asking the user

Ask when: an invariant would change (HMM structure, frozen encoders, datasets in scope, registered protocol keys,
environment); a budget/limit blocks progress; evaluation code looks wrong; two directions are equally supported and
expensive; the project goal is ambiguous (for example "optimise first-passage or neural mean?"); legal/ethical/data
access questions; repeated failure (stop gate after max iterations without progress).
Do not ask about what the evidence or the rules already decide.

How
1. Record: `python3 tools/rca/ledger.py ask add --question "..." --options "A: ... (consequence)" --options "B: ..."
   --why "..." [--blocking]`. Two to four options, each with its consequence and cost; your recommendation first.
2. If the user is present: ask with the AskUserQuestion tool using the same options, then
   `ledger.py ask answer --id Q-x --answer "..."` and act on it.
3. If not: continue with work the question does not block (zero-GPU diagnostics, literature, code map, other
   hypotheses). If everything is blocked: `ledger.py halt --reason escalated --text "waiting for Q-x"` and stop.
4. Never treat silence as approval for an invariant change.
