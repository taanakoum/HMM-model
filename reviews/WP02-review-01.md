# WP02 independent boundary review

**PASS for WP02.** On 2026-11-20 reviewer `wp02_boundary` examined the implementation, schema, release, tests and source-development reports. The evidence satisfies the CPU physical-feature and generalization pilot gate. WP03 can begin. Outer-test scoring remains locked and the GPU budget remains zero.

`fit_scope=[] support_scope=[] query_scope=[]` for the reviewer. The review independently recomputed previously released source-development metrics. No outer-test scores were accessed.

| Severity | Finding |
|---|---|
| Blocking | None found for the WP02 gate. |
| Scientific limitation | Eight Nonastreda tools and thirteen MATWI sets supplied source-development evidence. The source-trained models share training tools across rotations. The reported paired bootstrap intervals are descriptive. |
| Measurement limitation | The image probe uses handcrafted ROI features. Compatible frozen force and image encoder comparisons await WP04 CPU extraction. MATWI's target measures remaining recorded operation and assumes image availability at capture. |
| Exposure limitation | G2 uses retrospective support labels and G3 recovers the endpoint from one such label. Their results remain in a dedicated diagnostic namespace. Their gains provide no basis for tuning the main architecture. |

Reviewed run `34d8375706957756ad179b011b318d9787aef55b649f3b940b68e40272d14d22`. Its manifest SHA-256 is `99cb0ecf54d2485fb72709d9702dbca4a674ddfe78b418ea978f19b805567981`. The configuration SHA-256 is `b48b5af062f03f2ff89a26e4eb32bf9f32d520422c47985295ec4f99759c7e15`. All 15 incoming ledger hashes and all 442 published file hashes matched.

| CPU verification command | Exit | Evidence |
|---|---:|---|
| `D:/Project14/.venv/Scripts/python.exe -B -m unittest discover -s tests -v` | 0 | 19 tests passed in 2.955 s |
| `D:/Project14/.venv/Scripts/python.exe -B -m unittest discover -s tests/acceptance -v` | 0 | 8 tests passed in 0.298 s |
| Independent Python check piped to `D:/Project14/.venv/Scripts/python.exe -B -` | 0 | Verified file identities, all per-tool fit partitions and matched query IDs. Recomputed every arm's equal-tool MAE from saved predictions. Recomputed T1R2B2 physical statistics directly from the original MAT. |

The independent raw check used the trailing 8,192 samples of the released active span. Direct means and RMS values reproduced all three corresponding transformed coordinates. A NumPy real FFT over mean-centered, periodic-Hann 256-sample segments with 128-sample stride reproduced the high-band fractions 0.04884243, 0.02312403 and 0.03211552 for Fx, Fy and Fz. The oracle residual remained below 10⁻⁸ s throughout the matched queries.

All-landmark usage/context MAE was 916.264 s on Nonastreda and 2,171.265 s on MATWI. Adding absolute force produced 883.936 s and 3,093.416 s respectively. The matched G0-REL evaluations covered 173 and 1,056 queries, with equal-tool MAE of 776.796 s and 3,399.026 s. Every G2 and G3 query ID matched its corresponding source-trained comparison. G2 shrinkage selection stayed inside each rotation's training partition, and its downstream adjustment consumed only the permitted support labels. No package finding warrants expanded compute.
