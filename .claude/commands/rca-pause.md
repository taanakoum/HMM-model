---
description: Pause the RCA loop cleanly (the user's instruction).
---
Pause the loop: let in-flight runs finish or note them, record the current state with `ledger.py note` if an iteration is open, then `python3 tools/rca/ledger.py halt --reason paused --text "paused by user: $ARGUMENTS"`. Report what is open and how to resume (`ledger.py resume`, then /rca-iterate).
