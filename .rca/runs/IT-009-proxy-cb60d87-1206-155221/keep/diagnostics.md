# WP09 run diagnostics

Fits 10 (+0 study), other freeze 0, devices ['cuda'], median wall 1011 s, max 1302 s

## Warnings: 14 in 9 fits

- hmm: tool * posterior stage moves backwards in time: 5
- joint: monitor rose # above its best after epoch #: 4
- generalization: prediction-tool * # s is #x the training-tool * # s: 3
- fusion: monitor rose # above its best after epoch #: 1
- expert: best epoch is the #-epoch ceiling: 1

## Convergence (inner fits)

|  | hit_ceiling | best_epoch_median | epochs_run_median | inner_best_epoch_spread_median |
|---|---|---|---|---|
| A1 fusion | 0 | 17.5 | 27.5 | 2 |
| A1 hmm | 0 | 60.5 | 70.5 | 45 |
| A1 expert | 0.1 | 21.5 | 31.5 | 26 |
| A1 joint | 0 | 9 | 19 | 14 |

## Gradients

|  | median_norm | max_norm | clipped_share |
|---|---|---|---|
| A1 fusion | 5.76 | 12.5 | 0.999 |
| A1 hmm | 20.3 | 135 | 0.997 |
| A1 expert | 3.66 | 11 | 1 |
| A1 joint | 26.5 | 159 | 1 |

## Overfitting / generalization

|  | fits | train_tool_mae_s | predict_tool_mae_s | generalization_ratio_median | generalization_ratio_max |
|---|---|---|---|---|---|
| A1 inner | 10 | 521 | 962 | 1.76 | 2.77 |

## Fusion

|  | fresh_force | fresh_image | fresh_text | gate_force | gate_image | gate_text | interaction | multi |
|---|---|---|---|---|---|---|---|---|
| A1 | 0.436 | 0.564 | 0.436 | 0.621 | – | 0.379 | 0 | 0.436 |
