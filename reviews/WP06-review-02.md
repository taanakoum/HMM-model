# Independent WP06 post-repair review

**PASS for the WP06 CPU integration boundary.** All four findings in review 01 have been resolved for the registered pilot. No blocking finding remains.

| Prior finding | Independent check and outcome |
| --- | --- |
| Native end-to-end execution | Rebuilt both native-format fixtures with the documented runner redirected to a temporary directory. The rebuilt JSON matched the published report exactly, including selection and all 18 scenarios per dataset. The code reads native files, runs the appropriate lifecycle converters, round-trips stand-in embeddings, fits three training tools per dataset and selects an epoch using two other tools. The all-missing block and restoration assertions ran on each test tool. |
| Incremental inference | Inspected the saved posterior, event clock, prior settings, force reference and per-modality fusion state. A forward hook on fusion saw exactly 38 one-event calls across two independent synthetic streams with delayed evidence and changing conditions. Compared each step with a separate batched forward for the neural mean, variance, passage mean and full joint posterior. Maximum absolute difference divided by one plus the absolute reference was 2.10e-7. |
| Endpoint likelihoods and mixture moments | For four uneven trajectories, computed exact density, right-censor survival, interval mass and bin mass independently using SciPy matrix exponentials in seconds. The mean endpoint-plus-observation loss matched within 4.48e-13. The unit tests independently compared neural mixture moments and CDF values with SciPy and exercised future-perturbation gradients, closure and tool reordering. |
| Restart | Read the training and restart implementations. Each clean subprocess rebuilds its training view and next batch, restores model, optimizer, scheduler and RNG, then completes selection and evaluation. Independently checked the published restart audit against all three checkpoint files and the selected model by SHA-256. All selected parameters, histories, scenario rows and parity summaries matched the uninterrupted run. Substituting an incompatible observation map identity triggered rejection. |

## Commands and evidence

Ran the following checks with D:/Project14/.venv/Scripts/python.exe on CPU.

- `-B -m unittest discover -s tests -p test_wp06.py -v` passed four tests.
- `-B -m unittest discover -s tests/acceptance -p test_wp06.py -v` passed the saved scope and artifact test.
- Via Python stdin, invoked `wp06.native.run()` inside a temporary output directory and compared the complete deserialized report. Separate stdin probes loaded the selected checkpoint for delayed-stream parity, audited the mixed endpoint loss using SciPy, recomputed natural-view MAEs from the saved CSV, and checked the restart hashes. The primary agent ran the clean-process restart command.

| Reviewed file | SHA-256 |
| --- | --- |
| configs/wp06.json | a2db80537b895e8121b109ee344c50de557f1f7e0da44769cafe135e1d1b7337 |
| wp06/model.py | 3f0363fb0d5811669e0a5e0a8b3e8a477451b6897aee0b33327504ff654c8ca0 |
| artifacts/wp06/selected.pt | 8c62cf2b9d67c90239f4d7316899bd002dfce61d1904a2cceb689446b694fcd1 |
| artifacts/wp06/metrics.csv | 94ac61e1434cad722c3bc371486e2375823ee3e142fba305df8649c70cdef9a7 |
| artifacts/wp06/native-e2e.json | 724dd61079f79f3dccb9d7a0b0df9fa63f7d3b0f8be5ad31c51fba5825551531 |
| artifacts/wp06/restart-audit.json | 9e0e0f41414f6b6d95e31772249f51b3f332cb7157dda2935f5b5cc041c3bedc |

## Scope and limitations

Natural-view MAE averaged 28.01 seconds for the primary neural mean and 155.29 seconds for the first-passage mean across the same 12 synthetic test tools. Native fixtures had one held-out synthetic tool per dataset. Both recorded zero empirical coverage on the three block-view queries. Calibrated physical-tool performance remains open. The 24 physical source-fixture records exercise prediction with frozen encodings. Strict real outer scores and target-exposed results stayed sealed throughout this review.
