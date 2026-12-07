# WP09 run diagnostics

Fits 2 (+0 study), other freeze 0, devices ['cuda'], median wall 248 s, max 249 s

## Warnings: 2 in 1 fits

- joint: monitor rose # above its best after epoch #: 1
- hmm: tool * posterior stage moves backwards in time: 1

## Convergence (inner fits)

|  | hit_ceiling | best_epoch_median | epochs_run_median | inner_best_epoch_spread_median |
|---|---|---|---|---|
| A1 fusion | 0 | 6 | 16 | 0 |
| A1 hmm | 0 | 32.5 | 42.5 | 3 |
| A1 expert | 0 | 13.5 | 23.5 | 5 |
| A1 joint | 0 | 4 | 14 | 4 |

## Gradients

|  | median_norm | max_norm | clipped_share |
|---|---|---|---|
| A1 fusion | 5.61 | 9.89 | 1 |
| A1 hmm | 19.8 | 63.6 | 1 |
| A1 expert | 3.67 | 5.99 | 0.993 |
| A1 joint | 32.2 | 57.8 | 1 |

## Overfitting / generalization

|  | fits | train_tool_mae_s | predict_tool_mae_s | generalization_ratio_median | generalization_ratio_max |
|---|---|---|---|---|---|
| A1 inner | 2 | 728 | 784 | 1.12 | 1.54 |

## Fusion

|  | fresh_force | fresh_image | fresh_text | gate_force | gate_image | gate_text | interaction | multi |
|---|---|---|---|---|---|---|---|---|
| A1 | 0.436 | 0.564 | 0.436 | 0.557 | – | 0.443 | 0 | 0.436 |
