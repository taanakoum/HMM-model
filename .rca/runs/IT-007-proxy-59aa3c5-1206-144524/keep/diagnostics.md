# WP09 run diagnostics

Fits 20 (+0 study), other freeze 0, devices ['cuda'], median wall 945 s, max 1362 s

## Warnings: 27 in 13 fits

- generalization: prediction-tool * # s is #x the training-tool * # s: 7
- joint: monitor rose # above its best after epoch #: 6
- fusion: monitor rose # above its best after epoch #: 6
- expert: best epoch is the #-epoch ceiling: 3
- hmm: tool * posterior stage moves backwards in time: 2
- hmm: best epoch is the #-epoch ceiling: 1
- expert: monitor rose # above its best after epoch #: 1
- hmm: monitor rose # above its best after epoch #: 1

## Convergence (inner fits)

|  | hit_ceiling | best_epoch_median | epochs_run_median | inner_best_epoch_spread_median |
|---|---|---|---|---|
| A1 fusion | 0 | 7 | 17 | 27 |
| A1 hmm | 0.05 | 59 | 69 | 52 |
| A1 expert | 0.15 | 21 | 31 | 38 |
| A1 joint | 0 | 3.5 | 13.5 | 8 |

## Gradients

|  | median_norm | max_norm | clipped_share |
|---|---|---|---|
| A1 fusion | 5.03 | 18.6 | 0.999 |
| A1 hmm | 18.7 | 207 | 0.998 |
| A1 expert | 4.87 | 13 | 0.998 |
| A1 joint | 27.9 | 108 | 1 |

## Overfitting / generalization

|  | fits | train_tool_mae_s | predict_tool_mae_s | generalization_ratio_median | generalization_ratio_max |
|---|---|---|---|---|---|
| A1 inner | 20 | 582 | 848 | 1.79 | 4.32 |

## Fusion

|  | fresh_force | fresh_image | fresh_text | gate_force | gate_image | gate_text | interaction | multi |
|---|---|---|---|---|---|---|---|---|
| A1 | 0.436 | 0.564 | 0.436 | 0.524 | – | 0.476 | 0 | 0.436 |
