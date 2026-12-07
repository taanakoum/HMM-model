# WP09 run diagnostics

Fits 10 (+0 study), other freeze 0, devices ['cuda'], median wall 824 s, max 1008 s

## Warnings: 12 in 7 fits

- fusion: monitor rose # above its best after epoch #: 5
- joint: monitor rose # above its best after epoch #: 2
- hmm: tool * posterior stage moves backwards in time: 2
- generalization: prediction-tool * # s is #x the training-tool * # s: 2
- hmm: monitor rose # above its best after epoch #: 1

## Convergence (inner fits)

|  | hit_ceiling | best_epoch_median | epochs_run_median | inner_best_epoch_spread_median |
|---|---|---|---|---|
| A1 fusion | 0 | 4.5 | 14.5 | 12 |
| A1 hmm | 0 | 59 | 69 | 28 |
| A1 expert | 0 | 18 | 28 | 24 |
| A1 joint | 0 | 9 | 19 | 8 |

## Gradients

|  | median_norm | max_norm | clipped_share |
|---|---|---|---|
| A1 fusion | 5.56 | 10.9 | 1 |
| A1 hmm | 25.4 | 178 | 0.998 |
| A1 expert | 3.63 | 8.02 | 0.998 |
| A1 joint | 40.5 | 169 | 1 |

## Overfitting / generalization

|  | fits | train_tool_mae_s | predict_tool_mae_s | generalization_ratio_median | generalization_ratio_max |
|---|---|---|---|---|---|
| A1 inner | 10 | 805 | 942 | 1.2 | 3.19 |

## Fusion

|  | fresh_force | fresh_image | fresh_text | gate_force | gate_image | gate_text | interaction | multi |
|---|---|---|---|---|---|---|---|---|
| A1 | 0.435 | 0.565 | 0.435 | 0.609 | – | 0.391 | 0 | 0.435 |
