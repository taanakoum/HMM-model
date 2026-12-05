# WP03 independent boundary review 02

**Recommendation — FAIL.** The numerical and result-schema findings from review 01 are resolved for the reviewed cases. The informative synthetic endpoint-density forecast missed the registered scientific gate. Keep WP04, GPU work and machine-tool score release gated.

## Findings

- **High, unresolved.** Equal-tool mean endpoint NLL was 6.14400834 nats for the HMM and 6.11336148 nats for the training-only gamma usage prior. The paired difference was +0.03064686 nats. The HMM reduced first-passage MAE from 168.47259 to 93.54293 seconds, and its fitting objective improved by 1.59640 against initialization. The protocol requires all three improvements.
- **High, resolved.** For four transient Erlang stages at unit rate per 100 seconds and a gap of 1e−8 seconds, the repaired kernel returned log interval mass −95.28145755019 and log exact density −75.47448244514. A separate 90-decimal-digit calculation verified those values and their derivatives with respect to the shared log rate. Scalar and mixed-batch evaluations agreed with the reference at 1e−100, 1e−8, 0.7, 100 and 10,000 seconds. Zero duration retained the structural zero.
- **Minor, resolved.** Each of the 960 synthetic metric rows identifies the holdout, tool, seed, prediction arm, metric, units, scopes, source policy, masks and checkpoint. The usage rows also carry the fitted gamma parameters. All four metrics for all 240 tools matched a new in-memory SciPy replay, including row metadata.

The six original scenario/seed pairs and validation-selected epochs were preserved. Each subsequent replay used the same synthetic cohorts. The 24 fit executions represent six distinct configurations and provide the same three informative test cohorts. The noise and usage-matched shuffle controls are present. This review used CPU and accessed synthetic forecast scores only.

## Verification

All commands used `D:/Project14/.venv/Scripts/python.exe` from the project workspace.

| Command | Exit | Result |
|---|---:|---|
| `python -B -m unittest discover -s tests -v` | 0 | 29 passed, zero skipped, 4.490 s |
| `python -B -m unittest discover -s tests/acceptance -v` | 0 | 10 passed, zero skipped, 0.320 s |
| Read-only analytic Python probe piped to `python -B -` | 0 | Evaluated scalar/batch log mass and density plus autograd derivatives at five positive exposures and checked zero duration. Maximum absolute error across all finite values and derivatives was 5.69e−13. |
| Read-only audit Python probe piped to `python -B -` | 0 | Verified 53 ledger hashes, matched scenario/seed/epoch against the original run, called `scripts.audit_wp03.audit` on validation and test for all six checkpoints, compared every regenerated test row with the CSV, and recomputed equal-tool gate deltas. |

For the analytic probe the dimensionless exposure was (x=t/100). The independent interval reference was the regularized lower incomplete gamma function (P(4,x)), and the exact density was (f=x^3 e^{-x}/600) per second at the reference rate. The log-rate derivatives used (100xf/P(4,x)) for log mass and (4-x) for log density.

| Reviewed file | SHA-256 |
|---|---|
| Pre-review status | `81d6af3a48bd595d90fc1b9c426275956e22e4d0d2095a85037a58835d47d0d7` |
| Frozen protocol | `8e147c08a06d451ec82cf697780ab4ef19a56a0182cc55f3646f607271012bfa` |
| Repaired numerical core | `8ef43f75962115dfe30ec41066f720522098d258b299f0b21bd4cd9591cfb259` |
| Latest pilot | `11a448d44423612c165fa2177234477dc5dad4d68623260282f9323ff5aab392` |
| Per-tool metric rows | `2d4bb577d1b2661e7a245319761475c5a96fd6b4d3a5127f07336db8d631cc08` |
