# RCA IT-002 (CALIBRATION_RUN): proof

Runs, all on gpua100 (A100), commit 5539e71, no code change in the iteration:
- calib-seeds IT-002-calib-seeds-5539e71-1206-104058: A1, seeds 1 and 2, 5 folds, inner fits, 40 fits.
  - Its tests job failed as expected under the seed overlay. The two failing tests guard the registered seed 0;
    see the ledger note.
- replay IT-002-replay-5539e71-1206-104101: A1, seed 0, 5 folds, inner fits, 20 fits. Tests COMPLETED. 0.821 GPU-h,
  60.8 min wall.
- smoke IT-002-smoke-5539e71-1206-114301: CPU, 2 fits, timing only. 157-161 s per fit against 16.4 min on a shared
  A100. CPU and GPU trajectories differ (fold0/A1 inner1 MAE 795 vs 551), so devices are never mixed.

calibrate.py (.rca/calibration.json):
- **Harness:** replay vs IT-000 inner fits, 40 compared, max diff 0.0 s.
- **Seed noise** (A1 equal-tool inner MAE): seed0 1004.9, seed1 1014.1, seed2 945.4; sd 37.3 s. An MDE of 25 s
  would need 18 seeds.
- **Fold fidelity** (only 2 qualifying architecture pairs):

  | folds m | sign agreement | sd of subset delta error |
  |---|---|---|
  | 2 | 0.9 | 68 s |
  | 3 | 0.9 | 44 s |
  | 4 | 1.0 | 27 s |

**User decision** (2026-12-06): a GPU proxy of A1 inner fits, all 5 folds x seed 0 (20 fits, about 0.82 GPU-h, about
61 min). This was chosen over CPU 5 folds x 3 seeds and over GPU folds [2,3] x 3 seeds (1.42 GPU-h, above the cap).
- Effective MDE: **105.6 s** (2 x sd x sqrt(2)). Only large effects are detectable on the primary metric. Mechanism
  diagnostics carry the rest.
- stage.py estimates 1.42 GPU-h for this scope against 0.82 measured, so proxies are staged with --justify citing
  this decision.

**Proxy reference:** IT-002-replay-5539e71-1206-104101. Its scope equals the proxy scope, and it is bit-identical to
IT-000's A1 seed 0 inner fits.
