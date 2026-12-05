# Independent WP07 boundary review

**PASS for the registered current-model source-development diagnostic. HOLD final outer-score unlock and GPU escalation.** The CPU experiment verifies a nested selection and calibration procedure on development tools. The measured procedure fails to improve point accuracy over the fixed elapsed-time baseline on either dataset.

## Independent checks

I inspected contract §9, the WP07 protocol, both replay views, the training driver, the lifetime readout and the scorer. I ran a separate Python implementation with the pinned CPU interpreter. It read the released split manifests and eligible positive targets, both saved prediction files and 40 checkpoint references (20 per dataset). Every forecast tool was absent from the fitting, PCA and physical-scaler scope. For each calibration prediction, both its own group and the final evaluation group were excluded. The selector, fixed-model interval calibration and equal-tool metrics were recomputed from those forecasts. All named query events and labels matched the development release. Recalculated summary metrics agreed to relative tolerance 1e-12 for 269 Nonastreda passes on eight tools and 1,212 MATWI passes on thirteen tools. A pass or seed was never counted as an independent physical tool.

An additional fresh refit added 100,000 seconds to all four excluded tools' labels and endpoints in the Nonastreda complementary-group 0–1 multimodal fit. All neural means, first-passage means and lower/upper forecast arrays remained bitwise identical. I ran the two real multimodal acceptance probes, which passed. The altered-label experiment and independent score probe used the CPU interpreter with bytecode disabled. No target support or real outer score was examined.

## Observed results

| Equal-tool diagnostic | Nonastreda | MATWI |
|---|---:|---:|
| Fixed elapsed MAE (s) | 929.07 | 1,467.98 |
| Force on matched event times MAE (s) | 964.53 | 1,485.87 |
| Fixed multimodal MAE (s) | 865.73 | 1,504.89 |
| Nested selector MAE (s) | 1,013.95 | 1,564.47 |
| Fixed multimodal raw → adjusted coverage | 94.5% → 93.4% | 87.9% → 86.8% |
| Fixed multimodal raw → adjusted width (s) | 5,237 → 4,407 | 6,914 → 8,028 |
| Fixed multimodal raw → adjusted interval score (s; lower is better) | 5,324 → 4,556 | 9,706 → 12,336 |

The selector chose elapsed, multimodal, elapsed, multimodal across the Nonastreda rotations. The MATWI choices were multimodal, elapsed, force, force. Fixed multimodal calibration changes only interval endpoints. Its MATWI interval score worsened even as mean width increased. The fixed-model scales do not calibrate the selector. The nonlinear response to adding empty inspection events mattered: matching inspection times lowered the Nonastreda force-only MAE by 48.16 seconds against the earlier force-only timeline.

## Readiness risks and remedies

- At the last positive landmark, median predicted/observed remaining seconds were 1,285/97 for Nonastreda and 2,321/53 for MATWI. Median first-to-last forecast decline captured only 47% and 33% of actual decline. Before operational use, preregister a near-endpoint scoring band, a false-negative/false-alarm tradeoff and a first-passage loss ablation. Confirm on newly collected tools with a recorded terminal inspection or removal reason.
- The real force/image/report paths pass unknown quality coordinates. The current real path also omits physical cutting conditions from the HMM even where metadata exists. Populate quality from measured inputs, preserve explicit unknown flags, and separately test source-normalized condition features and acquisition timing controls. Zero eligible cross-modal interactions limit what cross-attention could learn under current event semantics. Preserve the documented availability order.
- The force-only matched-clock arm is valid, but the training helper identifies supplied sequences as a natural multimodal PCA condition even when force is the only active modality. Use the actual mask/view when writing future PCA condition metadata.
- Four source rotations, few independent tools, one development seed and historical exploration cannot establish prospective transfer. The final lock needs prospective artifact verification, three paired shortlist seeds, evaluation on the registered outage suite, historical exposure accounting and calibration uncertainty for each released prediction algorithm. Preserve unsuccessful selection and calibration results when testing any revised method. No outer performance conclusion follows from this diagnostic.

Reviewed run result SHA-256: ff602c65ff5b5936b420b15d06d0df58ec8dc5224ecbf3257fcebbeac97b29c3. Protocol SHA-256: 4a20ce665cc05b294ce026221273547d3a8c3d83bd5496769035a93c8d4c603d.
