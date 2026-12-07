# WP09 run diagnostics

Fits 2 (+0 study), other freeze 0, devices ['cpu'], median wall 95 s, max 101 s

## Warnings: 2 in 2 fits

- joint: monitor rose # above its best after epoch #: 1
- fusion: monitor rose # above its best after epoch #: 1

## Convergence (inner fits)

|  | hit_ceiling | best_epoch_median | epochs_run_median | inner_best_epoch_spread_median |
|---|---|---|---|---|
| A1 fusion | 0 | 8 | 18 | 4 |
| A1 hmm | 0 | 39.5 | 49.5 | 17 |
| A1 expert | 0 | 19 | 29 | 14 |
| A1 joint | 0 | 6.5 | 16.5 | 9 |

## Gradients

|  | median_norm | max_norm | clipped_share |
|---|---|---|---|
| A1 fusion | 5.58 | 9.52 | 1 |
| A1 hmm | 21.1 | 113 | 1 |
| A1 expert | 3.92 | 6.68 | 1 |
| A1 joint | 32.9 | 86.1 | 1 |

## Overfitting / generalization

|  | fits | train_tool_mae_s | predict_tool_mae_s | generalization_ratio_median | generalization_ratio_max |
|---|---|---|---|---|---|
| A1 inner | 2 | 707 | 961 | 1.39 | 1.66 |

## Fusion

|  | fresh_force | fresh_image | fresh_text | gate_force | gate_image | gate_text | interaction | multi |
|---|---|---|---|---|---|---|---|---|
| A1 | 0.436 | 0.564 | 0.436 | 0.547 | – | 0.453 | 0 | 0.436 |
