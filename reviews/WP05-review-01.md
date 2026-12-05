# Independent WP05 review 01

**Recommendation — FAIL pending two causal-replay repairs.** The registered synthetic single-branch gate passes and the stored scores reproduce. Two supported event arrangements violate the outage protocol. The first can alter training masks on later measurements, and the second can disclose a delayed image through its report.

## Findings

1. **High · A query-only event changes future packet masks.** Under §9.1 an event-independent training mask is drawn at each new source packet. The implementation calls the mask sampler for every event. I used force objects at operations 1 and 2, `View("feed","packet")`, and `Sampler([0])`. The requested masks were I then FI, so the second force arrived. Inserting an empty query at operation 1 with the same cutting time produced I, FI, then empty. The second force disappeared. The synthetic cohort itself can have empty operations at 7 and 14. Fix the sampler consumption, add a future-mask invariance regression, and regenerate affected fit, selection and replay evidence under the frozen settings.
2. **High · A separately delivered report can precede its artificially delayed image.** I scheduled an image at operation 1, a report derived solely from that image at operation 2, and queries at operations 3 and 4. With a two-operation inspection delay the model received the report at operation 2 and its image at operation 3. The delay code only matches an image in the raw objects of the report’s own event. For §§9.1 and 16.5, account for delayed parent identities across events and preserve the policy-specific report timing. Include a regression for asynchronous delivery, together with a case in which a previously assimilated parent makes the delayed report redundant. The synthetic training fixture uses force-derived reports, so the image-dependent case requires a targeted check.

## Checks performed

I read the relevant contract sections, frozen configuration, indexed status, package implementation, report, and tests. Both commands ran in the project CPU environment.

| Command | Exit | Outcome |
|---|---:|---|
| `D:/Project14/.venv/Scripts/python.exe -B -m unittest discover -s tests -v` | 0 | 41 passed in 6.026 s |
| `D:/Project14/.venv/Scripts/python.exe -B -m unittest discover -s tests/acceptance -v` | 0 | 15 passed in 6.280 s |
| Read-only Python replay probes piped to `D:/Project14/.venv/Scripts/python.exe -B -` | 0 | Demonstrated both protocol violations above |
| Read-only Python metric and provenance probe piped to the same interpreter | 0 | Verified 27/27 indexed digests, 14,080 synthetic metric rows, and both source PCA artifacts |

I independently computed means, log densities, central 90% widths and coverage from the saved lognormal parameters using NumPy and the standard normal quantile. The largest discrepancies were 0.00005455 s for MAE, 0.00007744 s for width and 0.00000163 nats for NLL. F0 single-branch MAEs for force, image and delivered text were 30.636, 31.398 and 33.223 s. Its empty condition gave 164.658 s. Both maps listed the 32 training tools. Their sixteenth eigenvalues were 0.003191 and 0.004683, above their respective cutoffs. The largest orthogonality discrepancy was 3.34e-15.

The pre-review status SHA-256 was `7f8710d3d21d4498ab72741455d07b4a80d22fe3bea0c8206cc92d235c609dd1`. The reviewed replay source SHA-256 was `06d85e7f72e737765421b583df94e9569beefbee4a6900f5b3d9c3bc3d271f0b`. The score table SHA-256 was `03cee8e6d3673d32b64b7d239eabb45c8ae7926dd26e3537450f7e847567d950`. This review used synthetic scores only. Keep WP06 gated until fresh independent review of the repaired implementation and affected evidence.
