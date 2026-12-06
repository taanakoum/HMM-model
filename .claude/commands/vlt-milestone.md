---
description: Work on the next (or a named) VLT-HMM milestone through RCA iterations until its gate passes.
---
Continue the VLT-HMM program with the vlt-hmm and rca-loop skills. Target: $ARGUMENTS (default: the first milestone in docs/vlt-hmm/MILESTONES.md whose gate has not passed).
1. `python3 tools/rca/ledger.py brief`; re-read the spec files listed for the milestone and the §39 tests it requires; check REPO_RECONCILIATION.md for blockers.
2. Plan the milestone as a short ordered list of iterations (component or experiment each, with expected GPU-hours) and show it to me before the first expensive run.
3. Execute iteration by iteration: implement, test, smoke, proxy, evaluate on inner validation, review, decide, record status in MILESTONES.md.
4. Stop at the gate: report what is implemented/tested/trained/evaluated/supported, what failed, and the evidence for the gate. Do not start the next milestone without passing the gate.
