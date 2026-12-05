# HMM learning rate: evidence for the registered deviation (2026-11-28)

**Question.** Does the HMM part of the model actually learn under the contract's settings?

**Set-up.** Synthetic tools only; no real label was read.
- **Tools.** 10 tools with lifetimes drawn uniformly from 1,200 to 3,600 s and 15–45 passes each. Force, report text and photos encode the fraction of life used, with noise (`tests/unit/synthetic_wp09.py`).
- **Folds.** 5 folds × 2 held-out tools. Each fit uses 7 fit tools and 1 monitor tool.
- **Training.** The real `wp09.train.fit_and_forecast`, architecture A1, contract ceilings 50/100/50/30, patience 10.
- **Only change.** The HMM learning rate (`learning_rates.hmm`, also used by the joint phase).
- **Scripts.** `learn_check.py` and `hmm_diag.py` in the session scratchpad.

## Results

| HMM learning rate | HMM phase: best epoch / epochs run | Held-out monitor objective (start → end) | Correlation of the posterior mean stage with life fraction | First-passage MAE | Neural mixture MAE | Elapsed-life MAE |
|---|---|---|---:|---:|---:|---:|
| 1e-4 (contract §9.1) | 100/100 in 5/5 folds (never stopped) | about 36 → 23.6, still falling | 0.37 | 1,008 s | 349 s | 619 s |
| 3e-4 | 100/100 in 5/5 folds | about 36 → 18–20 | 0.68 | 1,081 s | 356 s | 619 s |
| **1e-3 (adopted)** | 27–89 (early stopping works) | about 36 → 15.0 | **0.92** | **636 s** | 365 s | 619 s |

The constant predictor scored 719 s. With the contract settings, the neural forecast beat elapsed life on 9/10 held-out tools.

**Reading.**
- At 1e-4, a Nonastreda fit gets about 300–400 HMM optimizer steps. That is not enough for the rate networks and emissions to leave their initialization. The neural heads compensate, so the neural MAE looks good while the HMM's own forecast is poor.
- At 1e-3, the HMM converges inside the ceiling, and its hidden stages track wear (correlation 0.92). Its first-passage forecast becomes competitive with elapsed life on these synthetic tools.
- The neural MAE differences (349–365 s on 10 tools) are within noise.
- Every HMM step is clipped at norm 1 (pre-clip norms 13–28). With Adam this acts as gradient normalization, not a smaller step, and it is recorded per epoch in each fit's `history`.

**Decision.** Set `learning_rates.hmm = 1e-3` (configs/wp09.json `hmm_lr_deviation`). Everything else in the protocol is unchanged. The real-data effect is read from the WP09 results: first-passage MAE, HMM early-stopping epochs and per-module gradient norms.
