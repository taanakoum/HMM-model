# Independent WP05 post-repair review

**Recommendation — PASS for the WP05 CPU boundary.** The two high-severity findings from review 01 are resolved. The regenerated checkpoints meet the registered single-branch acceptance criterion. I found no blocking issue within the reviewed package.

## Replay and scoring checks

- Across 50 sampler keys under each of the feed and physical policies, I inserted empty queries immediately before and after every force measurement. In all 100 comparisons both the realized source packets and the final random-generator state matched the original trajectory.
- I exercised inspection delays of one, three and five operations with report delivery lags of zero, one and three operations. A separately delivered report in a text-only feed arrived at its original delivery operation plus the inspection delay. Physical removal of the image suppressed the dependent report. With the image feed available, later redundant reports supplied no fresh evidence. Co-generated image and text arrived in one packet.
- I verified all 27 current file hashes and all 27 archived pre-repair hashes. The replay logs contained disjoint cohorts of 32 training, eight validation and 12 test tools. I recalculated all 14,080 metric rows from saved query distributions and remaining times using NumPy and the standard normal quantile. Maximum absolute differences were 0.00005974 s for MAE, 0.00009048 s for interval width, 0.000001400 nats for NLL and 0.000000027 for coverage.
- F0 test MAEs were 27.55 s with force only, 34.65 s with images only, 32.13 s with separately delivered text only, and 165.12 s with no observations. Physically removing the report source reproduced the empty value. Both float64 observation bases had orthonormal columns, named the correct frozen checkpoint, contained only the 32 source-training tools and cleared the 16-coordinate rank criterion. The sixteenth eigenvalues were 0.003376 and 0.004524.

## Commands and identities

| Command run from the workspace | Exit | Result |
|---|---:|---|
| `D:/Project14/.venv/Scripts/python.exe -B -m unittest discover -s tests -v` | 0 | 43 passed |
| `D:/Project14/.venv/Scripts/python.exe -B -m unittest discover -s tests/acceptance -v` | 0 | 15 passed |
| Read-only Python probes piped to `D:/Project14/.venv/Scripts/python.exe -B -` | 0 | Replay comparisons, current and archived hashes, per-tool score recomputation, split disjointness and observation-map checks |

The pre-review status SHA-256 was `33d24994aed8d8a8e579d1a491a53380a9df6964350f5fab4b0db14d147fbc6d`, replay source SHA-256 was `1e8f72df7ce61c2a75306fbcb64b6003a275b41382db9da6a92f51f0711a8471`, and metric-table SHA-256 was `556c07e7eed4b12c726b0ea7097048add5c1bd31b57f1210e9dcc2be00d30452`.

The learning result is limited to one synthetic seed and twelve test tools. Nonastreda T1 and MATWI Set01 were source-only forward fixtures. The review used zero GPU time and opened no machine-tool outer scores. WP06 can begin on CPU.
