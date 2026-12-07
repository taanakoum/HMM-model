# WP09 run diagnostics

Fits 20 (+0 study), other freeze 0, devices ['cuda'], median wall 861 s, max 1297 s

## Warnings: 30 in 18 fits

- generalization: prediction-tool * # s is #x the training-tool * # s: 7
- joint: monitor rose # above its best after epoch #: 6
- hmm: tool * posterior stage moves backwards in time: 6
- fusion: monitor rose # above its best after epoch #: 6
- expert: best epoch is the #-epoch ceiling: 3
- expert: monitor rose # above its best after epoch #: 2

## Convergence (inner fits)

|  | hit_ceiling | best_epoch_median | epochs_run_median | inner_best_epoch_spread_median |
|---|---|---|---|---|
| A1 fusion | 0 | 11.5 | 21.5 | 14 |
| A1 hmm | 0 | 57.5 | 67.5 | 59 |
| A1 expert | 0.15 | 15.5 | 25.5 | 31 |
| A1 joint | 0 | 5.5 | 15.5 | 11 |

## Gradients

|  | median_norm | max_norm | clipped_share |
|---|---|---|---|
| A1 fusion | 5.64 | 12.5 | 0.999 |
| A1 hmm | 20 | 122 | 0.997 |
| A1 expert | 5.34 | 11.9 | 0.999 |
| A1 joint | 30.8 | 290 | 1 |

## Overfitting / generalization

|  | fits | train_tool_mae_s | predict_tool_mae_s | generalization_ratio_median | generalization_ratio_max |
|---|---|---|---|---|---|
| A1 inner | 20 | 523 | 868 | 1.82 | 4.32 |

## Fusion

|  | fresh_force | fresh_image | fresh_text | gate_force | gate_image | gate_text | interaction | multi |
|---|---|---|---|---|---|---|---|---|
| A1 | 0.436 | 0.564 | 0.436 | 0.615 | – | 0.385 | 0 | 0.436 |
