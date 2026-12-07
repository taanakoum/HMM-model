# WP09 run diagnostics

Fits 2 (+0 study), other freeze 0, devices ['cpu'], median wall 99 s, max 102 s

## Warnings: 2 in 2 fits

- hmm: tool * posterior stage moves backwards in time: 1
- fusion: monitor rose # above its best after epoch #: 1

## Convergence (inner fits)

|  | hit_ceiling | best_epoch_median | epochs_run_median | inner_best_epoch_spread_median |
|---|---|---|---|---|
| A1 fusion | 0 | 8 | 18 | 4 |
| A1 hmm | 0 | 40 | 50 | 4 |
| A1 expert | 0 | 20 | 30 | 2 |
| A1 joint | 0 | 5.5 | 15.5 | 5 |

## Gradients

|  | median_norm | max_norm | clipped_share |
|---|---|---|---|
| A1 fusion | 5.58 | 9.52 | 1 |
| A1 hmm | 21 | 66.6 | 1 |
| A1 expert | 5.61 | 10.1 | 1 |
| A1 joint | 32.2 | 61.9 | 1 |

## Overfitting / generalization

|  | fits | train_tool_mae_s | predict_tool_mae_s | generalization_ratio_median | generalization_ratio_max |
|---|---|---|---|---|---|
| A1 inner | 2 | 635 | 922 | 1.49 | 1.98 |

## Fusion

|  | fresh_force | fresh_image | fresh_text | gate_force | gate_image | gate_text | interaction | multi |
|---|---|---|---|---|---|---|---|---|
| A1 | 0.436 | 0.564 | 0.436 | 0.547 | – | 0.453 | 0 | 0.436 |
