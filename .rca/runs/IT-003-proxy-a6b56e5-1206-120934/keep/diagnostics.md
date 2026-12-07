# WP09 run diagnostics

Fits 20 (+0 study), other freeze 0, devices ['cuda'], median wall 1063 s, max 1308 s

## Warnings: 34 in 16 fits

- joint: monitor rose # above its best after epoch #: 10
- hmm: tool * posterior stage moves backwards in time: 7
- generalization: prediction-tool * # s is #x the training-tool * # s: 7
- fusion: monitor rose # above its best after epoch #: 6
- expert: monitor rose # above its best after epoch #: 2
- hmm: best epoch is the #-epoch ceiling: 1
- expert: best epoch is the #-epoch ceiling: 1

## Convergence (inner fits)

|  | hit_ceiling | best_epoch_median | epochs_run_median | inner_best_epoch_spread_median |
|---|---|---|---|---|
| A1 fusion | 0 | 11.5 | 21.5 | 14 |
| A1 hmm | 0.05 | 58.5 | 68.5 | 55 |
| A1 expert | 0.05 | 13 | 23 | 31 |
| A1 joint | 0 | 4 | 14 | 13 |

## Gradients

|  | median_norm | max_norm | clipped_share |
|---|---|---|---|
| A1 fusion | 5.64 | 12.5 | 0.999 |
| A1 hmm | 24.4 | 478 | 0.999 |
| A1 expert | 3.88 | 8.21 | 1 |
| A1 joint | 36.1 | 990 | 1 |

## Overfitting / generalization

|  | fits | train_tool_mae_s | predict_tool_mae_s | generalization_ratio_median | generalization_ratio_max |
|---|---|---|---|---|---|
| A1 inner | 20 | 546 | 1.01e+03 | 1.83 | 3.19 |

## Fusion

|  | fresh_force | fresh_image | fresh_text | gate_force | gate_image | gate_text | interaction | multi |
|---|---|---|---|---|---|---|---|---|
| A1 | 0.436 | 0.564 | 0.436 | 0.615 | – | 0.385 | 0 | 0.436 |
