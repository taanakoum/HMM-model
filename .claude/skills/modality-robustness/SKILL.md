---
name: modality-robustness
description: Keep the Project 14 model robust when force, photos or reports are missing or late - read per-view metrics, diagnose modality dependence, and design changes that do not buy natural-view accuracy with fragility. Use when evaluating any run and before any fusion/encoding/reference change.
---

# Modality robustness

Inner fits are scored on 16 views: feed|physical x natural + permanent outages of subsets F, I, T, FI, FT, IT, FIT
(wp05.replay.SUBSETS; F = force/Mantis + descriptors, I = DINOv2 photos, T = Qwen report text). Full refits use 88
views (blocks of 1/3/5/10 operations from op 5 or 15, delays 1/3/5) and are milestone-only.

Read in `.rca/runs/<run>/metrics.json`: `summary[arch].view_mae[view]`, `view_mae_mean_s`, `worst_view_mae_s`,
`per_tool[arch][tool].view_mae`, `health[arch].fresh_*`, `gate_*`, `f1_interaction_rate`.

Interpretation
- worst view far above natural: the model leans on one modality. Which subsets hurt? If only views without F fail,
  force dominates (expected: text restates force, photos are sparse per pass). Compare with the elapsed-life control:
  an outage view should degrade toward elapsed life, never far beyond it.
- photo-only views better than natural: fusion is hurting (gate or history mis-weighting).
- text-only close to force-only: confirms redundancy; text gives no independent evidence.
- feed vs physical policy gap: delivery-timing handling (age, staleness) issue.

Rules
- J penalises mean and worst view degradation; compare.py guardrails stop a +5% mean-view or +10% worst-view
  regression even when natural MAE improves.
- Outage curriculum, replay and suites are training/evaluation-defining: suites and SUBSETS are read-only; the
  curriculum strength (training_view) may be changed only as a registered TRAINING_SETUP change with a DECISIONS
  entry.
- Any new fusion/reference idea must be tested on all subset views and keep causality (integrity-guard).
