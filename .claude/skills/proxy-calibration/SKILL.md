---
name: proxy-calibration
description: Calibrate the cheapest proxy run that still detects real improvements of the Project 14 model (fold subset, seeds, MDE, time limit, GPU cost) and keep it honest with proxy-to-full fidelity checks. Use right after the baseline and whenever calibration is STALE.
---

# Proxy calibration (CALIBRATION_RUN iteration)

Goal: a proxy small enough to run in about 15 to 30 min on 1 to 4 A100s, large enough that a candidate-minus-
reference delta beyond the MDE is real.

1. Baseline full run harvested (IT-000; its inner fits of A0/A1/A1r/A2 x 5 folds are free calibration data).
2. Open `ledger.py open --class CALIBRATION_RUN ...`.
3. `stage.py --mode calib-seeds` (A1, seeds 1,2, all folds, inner only): the seed noise floor. Seeds beyond the
   protocol's [0] exist only in the snapshot overlay; they never change the registered protocol.
4. `stage.py --mode replay` on the baseline commit: harness check, must reproduce the baseline's inner fits
   (deterministic CUDA, same GPU model). A difference means the proxy cannot see small effects: investigate first.
5. `python3 tools/rca/calibrate.py --full <baseline> --seed-runs <r1> --replay <r2>` and read it:
   - `seed_sd_s`: noise of the equal-tool MAE; `mde_s`: effective MDE (raised if noise needs > 3 seeds);
   - `fold_fidelity[m].sign_agreement`: how often m folds reproduce the 5-fold sign of real architecture differences;
     the chosen subset is the smallest m with >= 90% agreement (all 5 folds if no pair differs by >= MDE);
   - `gpu_hours_per_proxy`, `wall_minutes`, `proxy_time_limit`.
6. `calibrate.py ... --write`, close the iteration with the numbers as proof, `ledger.py set-reference --scope proxy
   --run <replay or a baseline-commit proxy>`.
7. Fidelity: at every milestone full run, record `ledger.py fidelity --milestone M-x --proxy-delta <cum proxy delta>
   --full-delta <inner delta full vs previous full>`. Two sign disagreements in three milestones mark calibration
   STALE: recalibrate (bigger fold subset or more seeds) before trusting proxies again.

Rules: compare runs only with identical scope (dataset, folds, seeds, roles), device and GPU model. The reference
must be re-run on the same commit if the proxy scope changes.
