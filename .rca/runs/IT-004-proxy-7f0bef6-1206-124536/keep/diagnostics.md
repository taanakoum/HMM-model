# WP09 run diagnostics

Fits 20 (+0 study), other freeze 0, devices ['cuda'], median wall 885 s, max 1297 s

## Warnings: 32 in 19 fits

- generalization: prediction-tool * # s is #x the training-tool * # s: 11
- joint: monitor rose # above its best after epoch #: 8
- fusion: monitor rose # above its best after epoch #: 6
- hmm: tool * posterior stage moves backwards in time: 4
- expert: best epoch is the #-epoch ceiling: 2
- expert: monitor rose # above its best after epoch #: 1

## Convergence (inner fits)

|  | hit_ceiling | best_epoch_median | epochs_run_median | inner_best_epoch_spread_median |
|---|---|---|---|---|
| A1 fusion | 0 | 11.5 | 21.5 | 14 |
| A1 hmm | 0 | 57.5 | 67.5 | 59 |
| A1 expert | 0.1 | 16.5 | 26.5 | 31 |
| A1 joint | 0 | 6.5 | 16.5 | 13 |

## Gradients

|  | median_norm | max_norm | clipped_share |
|---|---|---|---|
| A1 fusion | 5.64 | 12.5 | 0.999 |
| A1 hmm | 20 | 122 | 0.997 |
| A1 expert | 25.9 | 65.9 | 1 |
| A1 joint | 73.3 | 672 | 1 |

## Overfitting / generalization

|  | fits | train_tool_mae_s | predict_tool_mae_s | generalization_ratio_median | generalization_ratio_max |
|---|---|---|---|---|---|
| A1 inner | 20 | 538 | 880 | 2.1 | 3.09 |

## Fusion

|  | fresh_force | fresh_image | fresh_text | gate_force | gate_image | gate_text | interaction | multi |
|---|---|---|---|---|---|---|---|---|
| A1 | 0.436 | 0.564 | 0.436 | 0.615 | – | 0.385 | 0 | 0.436 |
