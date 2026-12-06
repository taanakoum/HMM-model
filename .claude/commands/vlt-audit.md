---
description: VLT-HMM Milestone 1 - repository and data audit, dataset manifest, baseline verification.
---
Run VLT-HMM Milestone 1 using the vlt-hmm skill. Read docs/vlt-hmm/INDEX.md, every file in docs/vlt-hmm/spec/ (00 to 15), docs/vlt-hmm/REPO_RECONCILIATION.md and docs/vlt-hmm/MILESTONES.md first.
Then produce docs/vlt-hmm/AUDIT.md covering every item of spec §2 with evidence (file:line, data paths, counts computed in jobs on Ruche, never invented), the dataset manifest, the text-leakage audit of §7.5, and the origin of the current report text (REPO_RECONCILIATION conflict 1). Append findings to REPO_RECONCILIATION.md, record each open conflict with `ledger.py ask add`, and ask me the blocking ones. Confirm that the WP09 baseline (the RCA loop's IT-000) has been reproduced, or schedule it. Do not modify model code in this milestone except tests and read-only audit scripts.
