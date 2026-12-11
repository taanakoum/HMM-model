# RCA task list (owner instructions, 2026-12-08) — keep until every item is done

1. [done] IT-001 zero modality dropout: dropout kept (docs/baseline/IT001_DROPOUT_ABLATION.md).
2. [planned] IT-002 fusion (H-005, S-006, S-007), behind a config switch whose default is unchanged:
   a. F1 gate: >= 2 distinct modalities fire interaction (force + maintenance-log text count as distinct sources;
      no independent-root requirement).
   b. Photo of a pass present on every reading of that pass (same tau, dt 0) and carried forward with its age
      (learned age decay) to later readings; still hidden when the image modality is out in an outage view.
   c. Implement in wp05/fusion.py (+ batch/packet plumbing), not in the evaluation outage views; causality probe.
   d. Proxy A0, A1, A1rw paired vs baseline; F1 interaction rate > 0; A1 vs A0; outage views.
3. [planned] IT-003 physics-tied HMM stages (H-003, H-004): stages supervised by fit-tool wear bands, last band at
   110 um, so first passage = time to threshold (rescaling fix S-004 rejected: no stage information).
4. [backlog] test isolation under SLURM (HF_HUB_CACHE, SLURM task lock) without weakening asserts;
   wear-sensor bias (S-002); isotonic label sensitivity (S-003); neural/elapsed blend (S-005, small).
5. [owner] tools fixes noted: monitor cache-source rule for failed extractions; stage.py ARCH_FACTOR for A1rw.
   - fused run: staging A1rwT folds 2,3 (inner0-3 + refit, single element) 18:07
   - fused run: staging A1rwT folds 4 (inner0-3 + refit, single element) 18:09
   - fused run: staging A1rwTC folds 0,1 (inner0-3 + refit, single element) 18:12
   - fused run: staging A1rwTC folds 2,3 (inner0-3 + refit, single element) 18:14
   - fused run: staging A1rwTC folds 4 (inner0-3 + refit, single element) 18:16
   - IT-003: staging A1rwC folds 2,3 18:55
   - IT-003: staging A1rwC folds 2,3 19:08
   - IT-003: staging A1rwC folds 4 19:09
   - IT-003: staging A1rwCL folds 0,1 19:10
   - IT-003: staging A1rwCL folds 2,3 19:12
   - IT-003: staging A1rwCL folds 4 19:13
   - IT-003: staging A1rwC folds 4 19:17
   - IT-003: staging A1rwCL folds 0,1 19:19
   - IT-003: staging A1rwCL folds 2,3 19:21
   - IT-003: staging A1rwCL folds 4 19:23
- IT-005 stage v8 fold 0: A1rw, A1rwW, A1rwWF (inner0-3 + refit) 23:19
- IT-005 stage v8 fold 1: A1rw, A1rwW, A1rwWF (inner0-3 + refit) 23:19
- IT-005 stage v8 fold 2: A1rw, A1rwW, A1rwWF (inner0-3 + refit) 23:19
- IT-005 stage v8 fold 3: A1rw, A1rwW, A1rwWF (inner0-3 + refit) 23:19
- IT-005 stage v8 fold 4: A1rw, A1rwW, A1rwWF (inner0-3 + refit) 23:19
- IT-005 stage v8 fold 5: A1rw, A1rwW, A1rwWF (inner0-3 + refit) 23:19
- IT-005 stage v8 fold 6: A1rw, A1rwW, A1rwWF (inner0-3 + refit) 23:19
- IT-005 stage v8 fold 7: A1rw, A1rwW, A1rwWF (inner0-3 + refit) 23:20
- IT-005 stage v8 fold 8: A1rw, A1rwW, A1rwWF (inner0-3 + refit) 23:20
- IT-005 stage v8 fold 9: A1rw, A1rwW, A1rwWF (inner0-3 + refit) 23:20
- IT-006 stage v8 fold 0 refit: A1rw, A1rwW, A1rwWF 03:57
- IT-006 stage v8 fold 1 inner: A1rw, A1rwW, A1rwWF 03:57
- IT-006 stage v8 fold 1 refit: A1rw, A1rwW, A1rwWF 03:58
- IT-006 stage v8 fold 2 inner: A1rw, A1rwW, A1rwWF 03:58
- IT-006 stage v8 fold 2 refit: A1rw, A1rwW, A1rwWF 03:58
- IT-006 stage v8 fold 3 inner: A1rw, A1rwW, A1rwWF 03:58
- IT-006 stage v8 fold 3 refit: A1rw, A1rwW, A1rwWF 03:58
- IT-006 stage v8 fold 4 inner: A1rw, A1rwW, A1rwWF 03:58
- IT-006 stage v8 fold 4 refit: A1rw, A1rwW, A1rwWF 03:58
- IT-006 stage v8 fold 5 inner: A1rw, A1rwW, A1rwWF 03:59
- IT-006 stage v8 fold 5 refit: A1rw, A1rwW, A1rwWF 03:59
- IT-006 stage v8 fold 6 inner: A1rw, A1rwW, A1rwWF 03:59
- IT-006 stage v8 fold 6 refit: A1rw, A1rwW, A1rwWF 03:59
- IT-006 stage v8 fold 7 inner: A1rw, A1rwW, A1rwWF 03:59
- IT-006 stage v8 fold 7 refit: A1rw, A1rwW, A1rwWF 03:59
- IT-006 stage v8 fold 8 inner: A1rw, A1rwW, A1rwWF 04:00
- IT-006 stage v8 fold 8 refit: A1rw, A1rwW, A1rwWF 04:00
- IT-006 stage v8 fold 9 inner: A1rw, A1rwW, A1rwWF 04:00
- IT-006 stage v8 fold 9 refit: A1rw, A1rwW, A1rwWF 04:00
- IT-006 stage v8 fold 0 refit-capable run A (A1rw,A1rwW, inner0-3 + refit) 09:52
- IT-006 stage v8 fold 0 refit-capable run A (A1rw,A1rwW, inner0-3 + refit) 09:53
- IT-006 stage v8 fold 0 refit-capable run A (A1rw,A1rwW, inner0-3 + refit) 09:58
- IT-006 stage v8 fold 0 refit-capable run B (A1rwWF, inner0-3 + refit) 10:00
- IT-006 stage v8 fold 1 refit-capable run A (A1rw,A1rwW, inner0-3 + refit) 10:02
- IT-006 stage v8 fold 1 refit-capable run B (A1rwWF, inner0-3 + refit) 10:04
- IT-006 stage v8 fold 2 refit-capable run A (A1rw,A1rwW, inner0-3 + refit) 10:05
- IT-006 stage v8 fold 2 refit-capable run B (A1rwWF, inner0-3 + refit) 10:06
- IT-006 stage v8 fold 3 refit-capable run A (A1rw,A1rwW, inner0-3 + refit) 10:08
- IT-006 stage v8 fold 3 refit-capable run B (A1rwWF, inner0-3 + refit) 10:09
- IT-006 stage v8 fold 4 refit-capable run A (A1rw,A1rwW, inner0-3 + refit) 10:10
- IT-006 stage v8 fold 4 refit-capable run B (A1rwWF, inner0-3 + refit) 10:11
- IT-006 stage v8 fold 5 refit-capable run A (A1rw,A1rwW, inner0-3 + refit) 10:12
- IT-006 stage v8 fold 5 refit-capable run B (A1rwWF, inner0-3 + refit) 10:14
- IT-006 stage v8 fold 6 refit-capable run A (A1rw,A1rwW, inner0-3 + refit) 10:15
- IT-006 stage v8 fold 6 refit-capable run B (A1rwWF, inner0-3 + refit) 10:16
- IT-006 stage v8 fold 7 refit-capable run A (A1rw,A1rwW, inner0-3 + refit) 10:17
- IT-006 stage v8 fold 7 refit-capable run B (A1rwWF, inner0-3 + refit) 10:19
- IT-006 stage v8 fold 8 refit-capable run A (A1rw,A1rwW, inner0-3 + refit) 10:20
- IT-006 stage v8 fold 8 refit-capable run B (A1rwWF, inner0-3 + refit) 10:21
- IT-006 stage v8 fold 9 refit-capable run A (A1rw,A1rwW, inner0-3 + refit) 10:23
- IT-006 stage v8 fold 9 refit-capable run B (A1rwWF, inner0-3 + refit) 10:25
