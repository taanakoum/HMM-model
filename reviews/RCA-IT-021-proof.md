# RCA IT-021 (DATA_LIMITED, H-006): capacity and learning curve. Capacity is not the limit; more tools of this kind (2→5) do not help

**Run:** IT-021-proxy-673dda1-1207-005439: A1, 5 folds, seed 0, roles cap0 and curve{0..3}n{2,3,4}, gpua100,
65/65 fits, tests COMPLETED (tests/unit 166 OK including tests/unit/test_diagnostic_roles.py), 2.066 GPU-h.
- No outer-test tool is used: capacity fits train on the 8 outer-training tools; curve fits are inner splits.
- The leakage probe reported status ok but checked 0 fits: the sampled fits were capacity fits, which have no query
  tools. The forecast and causality path is unchanged from IT-020 (probe ok on 8 fits); only the fit-tool selection
  differs. Curve fits pass the unchanged overlap guard.
- n = 5 reference: IT-002-replay-5539e71-1206-104101 inner fits (same device, GPU model and harness).

**Capacity.** Trained on a tool, the model fits it to 300 s equal-tool in-sample (elapsed life in-sample: 917 s), against
1005 s when the same tool is unseen. Per tool, in-sample vs unseen (n = 5): T1 235/790, T2 370/1142, T3 139/1012,
T4 294/827, T5 138/1572, T6 443/1315, T7 464/1037, T8 206/688, T9 287/565, T10 418/1100. So the architecture and
optimisation can represent each tool's RUL trajectory; they are not the limit.

**Learning curve** (equal-tool OOF MAE on the same inner validation tools, all 20 inner splits):

| fit tools n | 2 | 3 | 4 | 5 (reference) |
|---|---|---|---|---|
| MAE (s) | 1001 | 1111 | 997 | 1005 |
| mean per-tool sd across folds (s) | 311 | 344 | 245 | 252 |

**The curve is flat.** From 2 to 5 training lives the unseen-tool error does not fall (n = 3 is noise). The model does
not extract more transferable structure from more tools of this kind at this scale. With sd of about 250–340 s per
tool, a slow improvement at 20+ tools cannot be excluded, but nothing supports extrapolating "8+ tools would beat
elapsed life".

**Conclusion (with notes/rca_error_decomposition.md D1–D7):**
- The unseen-tool error is a missing-information problem, not a capacity or training problem.
- What separates a 1500 s tool from a 5000 s tool is not observable in the inputs: not in force descriptors or early
  wear rates (D5, D6), image wear features (D7) or frozen and trained encoders (IT-008, IT-018, IT-019).
- Nonastreda records no operating conditions (speed, feed, depth, workpiece batch), the usual determinants of tool
  life.
- The model memorises the life of tools it has seen (300 s) and regresses to the mean life on unseen ones (D1).
- With labelled pass ends of the new tool the offset shrinks: few-shot fine-tune with 3 labels gives 846 s against
  1009 s (target-exposed diagnostic).

**H-006 status:** supported in its first part (data/information limited, no architecture change beat elapsed beyond
the MDE). Its learning-curve corollary is refined: more tools of the same kind do not help within the 2–5 range.
New hypothesis H-017: between-tool lifetime variation is driven by unobserved factors (operating conditions,
insert/batch).

**Decision:** inconclusive as a model change (diagnostic, no model change). The diagnostic roles stay (CLI only,
outside the registered plan).
