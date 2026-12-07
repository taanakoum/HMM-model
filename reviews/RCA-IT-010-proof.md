# RCA IT-010 (INSTRUMENTATION): VLT-HMM Milestone 1 audit. Instrumentation kept, no model change

**Run:** IT-010-smoke-d765cbd-1206-170512 (CPU smoke, 0 GPU-h, wall 13.9 min). Tests COMPLETED, including the 3 new
tests in tests/unit/test_vlt_audit.py. The only "failed" fit is the known injected test (fold1/A2/seed2/inner2).
The audit job (`wp10/audit.py`, called at the end of wp09.diagnose) wrote artifacts/wp10/audit/manifest.json.
Its labels section failed by design of the data root: compute jobs read $WORKDIR/p14_data, which has no CSVs. The
label vocabularies were taken from the full download with `ls`/`cut`; no label value is used.

**Prediction check:**
- 10 tools: confirmed. "About 512 observations" means 512 raw records; there are 313 pass-end events and 303
  inspections.
- 3 force axes: confirmed. 1000 Hz is assumed in code; the data has no time vector.
- Report text force-derived: confirmed, with exact recomputation.
- No critical integrity issue: confirmed. Folds are disjoint, every tool is tested once, events are chronological,
  there are 0 negative intervals, all 10 endpoints are exact, and 0 texts exist without force.
- TRUE branch held.

**Deliverables:** docs/vlt-hmm/AUDIT.md, REPO_RECONCILIATION findings (2026-12-06), MILESTONES status (M1 gate
passed), docs/papers/VLT_2607.14510v1.pdf.

**Decision:** inconclusive as a model change; the instrumentation is kept. It has no effect on any model or forecast,
and it writes no label or target values.
